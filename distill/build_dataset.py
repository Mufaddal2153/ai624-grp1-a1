#!/usr/bin/env python3
"""Build LoRA distillation data from a teacher run (S9: Qwen3-8B -> Qwen3-1.7B).

One training example per teacher session. Each example is the session's full prompt chain exactly as the
*student* would see it at inference (llama-server chat template, append-only splicing, compacted tool outputs),
plus character spans of the teacher's outputs that get loss. Only outputs in turns the checker marks correct
are trained on (turn-level rejection sampling); every other token is context only.

Why the whole session is one sequence: with --append-prompt every prompt is the previous prompt + the previous
output + a new tail (harness/run.py splice_prompt), so the last prompt + last output contains every earlier step
byte for byte. Training on it teaches each output in its real context at once.

The template must be rendered by a llama-server running the *student* GGUF (its embedded chat template), so the
training text matches what the deployed model sees. Rendering does not run the model, so any idle server works:
  external/llama-win-vulkan/llama-server.exe -m models/Qwen3-1.7B-Q8_0.gguf -c 2048 --port 8090 --jinja -ngl 0
  py -3 -m distill.build_dataset --run results/runs/teacher-8b-q8-dev-host_<ts> --url http://127.0.0.1:8090 \
      --out distill/data/teacher-8b-dev.jsonl

Guard: refuses any task in the frozen test split (BFCL test ids + custom test tasks), so the test split stays
untouched by training.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from harness import bfcl
from harness.compact import compact
from harness.run import splice_prompt
from harness.server import LlamaServer

ROOT = Path(__file__).resolve().parent.parent
EOT = "<|im_end|>"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def test_ids():
    frozen = json.loads((ROOT / "tasks/bfcl_split.json").read_text(encoding="utf-8"))
    custom = [t["id"] for t in load_jsonl(ROOT / "tasks/custom_tasks.jsonl") if t.get("split") == "test"]
    return set(frozen["test"]) | set(custom)


def kept_steps(run_dir):
    """task -> its session row and the step rows of the attempt that produced that row."""
    sess = {r["task"]: r for r in load_jsonl(run_dir / "sessions.jsonl")}
    steps = defaultdict(list)
    for s in load_jsonl(run_dir / "steps.jsonl"):
        if s["task"] in sess and s["attempt"] == sess[s["task"]]["attempt"]:
            steps[s["task"]].append(s)
    return sess, steps


def rebuild(task, sess, steps, srv, tools, compact_on, compact_lists, all_turns):
    """Replay the session's messages through the student's template. Returns the example dict."""
    messages, prev_prompt, prev_out, turn_seen = [], None, None, -1
    spans, n_steps_trained, checks = [], 0, []
    ok_turns = {i for i, x in enumerate(sess["per_turn_correct"]) if x is True}
    for s in steps:
        while turn_seen < s["turn"]:                      # new user turn(s): add the user messages
            turn_seen += 1
            messages += task["question"][turn_seen]
        prompt = srv.render(messages, tools, {"enable_thinking": False})
        spliced = splice_prompt(prompt, prev_prompt, prev_out)
        if spliced is not None:
            prompt = spliced
        elif prev_prompt is not None:                     # same fallback the harness takes (full render)
            raise ValueError(f"{task['id']} turn {s['turn']} step {s['step']}: splice failed (harness logged "
                             f"prompt_mode={s['prompt_mode']}); not a prefix chain, skip this session")
        if prev_prompt is not None and not prompt.startswith(prev_prompt + prev_out):
            raise ValueError(f"{task['id']}: prompt is not an extension of the previous prompt + output")
        checks.append((s["prompt_tokens"], prompt))
        out = s["output"]
        if all_turns or s["turn"] in ok_turns:
            spans.append([len(prompt), len(prompt) + len(out) + len(EOT)])   # learn the end-of-turn token too
            n_steps_trained += 1
        messages.append({"role": "assistant", "content": out})
        for c, content in zip(s["calls"], s["tool_outputs"]):    # tool_outputs = raw outputs (incl. call errors)
            shown = compact(content, compact_lists) if compact_on else content
            messages.append({"role": "tool", "content": shown})
        prev_prompt, prev_out = prompt, out
    text = prev_prompt + prev_out + EOT
    return {"task": task["id"], "text": text, "spans": spans, "steps": len(steps), "steps_trained": n_steps_trained,
            "turns_correct": sorted(ok_turns), "turns": sess["turns"], "session_success": sess["session_success"],
            "error": sess["error"]}, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="teacher run directory (results/runs/...)")
    ap.add_argument("--url", required=True, help="llama-server running the student GGUF (used only to render)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-turns", action="store_true", help="ablation: train on every teacher output, not only "
                                                             "outputs of turns the checker marks correct")
    ap.add_argument("--verify-tokens", action="store_true",
                    help="tokenize every rebuilt prompt on the server and compare with the logged prompt_tokens")
    cfg = ap.parse_args()

    run = json.loads(sorted(cfg.run.glob("run_*.json"))[-1].read_text(encoding="utf-8"))["args"]
    compact_on = run.get("compact_outputs") == "True"
    compact_lists = int(run["compact_lists"]) if run.get("compact_lists") not in (None, "None") else None
    if run.get("append_prompt") != "True":
        raise SystemExit("teacher run must use --append-prompt (prompts must form a prefix chain)")

    bfcl.use_bfcl()
    sess, steps = kept_steps(cfg.run)
    banned = test_ids() & set(sess)
    if banned:
        raise SystemExit(f"refusing: teacher run contains test-split tasks {sorted(banned)}")
    tasks = {t["id"]: t for t in bfcl.load_tasks(",".join(sess))}
    tools = bfcl.to_openai_tools(bfcl.load_schemas())
    srv = LlamaServer(cfg.url)

    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    n_ex = n_sp = n_skip = mism = 0
    with open(cfg.out, "w", encoding="utf-8") as f:
        for tid in sess:
            try:
                ex, checks = rebuild(tasks[tid], sess[tid], steps[tid], srv, tools, compact_on, compact_lists,
                                     cfg.all_turns)
            except ValueError as e:
                print(f"skip: {e}")
                n_skip += 1
                continue
            if cfg.verify_tokens:
                for logged, prompt in checks:
                    n = len(srv.post("/tokenize", {"content": prompt, "add_special": False,
                                                   "parse_special": True})["tokens"])
                    if logged is not None and n != logged:
                        mism += 1
                        print(f"  token mismatch {tid}: rebuilt {n} vs logged {logged}")
            if not ex["spans"]:
                print(f"  {tid}: no correct turn, context only -> not written")
                continue
            f.write(json.dumps(ex) + "\n")
            n_ex += 1
            n_sp += len(ex["spans"])
            print(f"  {tid}: {ex['steps_trained']}/{ex['steps']} steps trained, turns ok {len(ex['turns_correct'])}/"
                  f"{ex['turns']}, {len(ex['text']):,} chars")
    print(f"wrote {n_ex} sessions, {n_sp} trained outputs -> {cfg.out} ({n_skip} skipped"
          f"{f', {mism} token-count mismatches' if cfg.verify_tokens else ''})")


if __name__ == "__main__":
    main()
