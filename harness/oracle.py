#!/usr/bin/env python3
"""Oracle-prefix experiment: why is per-turn accuracy so much higher than session success?

For every turn k of every task, the model gets the *correct* history (the answer key's calls for turns 0..k-1,
executed on BFCL's backends, with their real outputs), then handles turn k on its own. Turn k is scored with the
same state + response checks as harness.bfcl.score. This removes error cascades: each turn starts from the right
backend state and the right conversation. Run with a context large enough for every prefix to also remove
context overflow; each turn's largest prompt is logged, so we can still tell which turns would fit in 16k.

  python -m harness.oracle --split test --tag oracle-bf16-host \
      --server-bin external/llama-win/llama-server.exe --model models/Qwen3-1.7B-BF16.gguf --ctx 98304

  python -m harness.oracle --split test --url http://127.0.0.1:8080 --sizes-only   # prefix sizes, no generation

Differences from harness.run (all deliberate, all accuracy-neutral or noted):
  * prompt caching is ON (host-only accuracy experiment; turns of one task share their prefix). Turn 0 of each
    task has exactly the same prompt as the stateless baseline, which serves as a consistency check.
  * the answer key has no assistant text, so each oracle turn is: one assistant message with all of that turn's
    calls, their tool outputs, then the assistant text "Done.".
Output (results/runs/<tag>_<timestamp>/): oracle_steps.jsonl (one line per model request), oracle_turns.jsonl
(one line per task x turn).
"""
import argparse
import json
import re
import shlex
import time
from pathlib import Path

from . import bfcl
from .compact import compact
from .server import LlamaServer, ServerError
from .validity import parse_reply

ROOT = Path(__file__).resolve().parent.parent
DONE_TEXT = "Done."


def shown(output, cfg):
    """What the model sees for one tool output (same rule as harness.run, --compact-outputs / --compact-lists)."""
    return compact(output, getattr(cfg, "compact_lists", None)) if getattr(cfg, "compact_outputs", False) else output


def gt_messages(calls, outputs):
    block = "\n".join("<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>"
                      for n, a in (bfcl.parse_call(c) for c in calls))
    return ([{"role": "assistant", "content": block}] + [{"role": "tool", "content": o} for o in outputs]
            + [{"role": "assistant", "content": DONE_TEXT}])


def build_prefix(task, k, key, cfg=None):
    """Messages and live backend after the answer key's turns 0..k-1."""
    backend = bfcl.Backend(task, key)
    messages = []
    for t in range(k):
        messages += task["question"][t]
        calls = task["ground_truth"][t]
        if calls:
            messages += gt_messages(calls, [shown(o, cfg) for o in backend.run(calls)])
        else:                               # irrelevance turn in the answer key: just answer
            messages.append({"role": "assistant", "content": DONE_TEXT})
    return messages, backend


def score_turn(task, k, model_steps, key):
    """Turn k correct? model = answer key 0..k-1 then the model's turn k; reference = answer key 0..k."""
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as mtc
    gt = task["ground_truth"]
    if not gt[k]:
        return None
    if not model_steps or mtc.is_empty_execute_response(model_steps):
        return False
    model_results, model_inst = [], {}
    for steps in [[gt[t]] for t in range(k) if gt[t]] + [model_steps]:
        for step_calls in steps:
            res, model_inst = mtc.execute_multi_turn_func_call(step_calls, task["initial_config"],
                                                               task["involved_classes"], key + "_m", task["id"],
                                                               long_context=True, is_evaL_run=True)
            model_results += res
    gt_inst = {}
    for t in range(k + 1):
        if gt[t]:
            gt_res, gt_inst = mtc.execute_multi_turn_func_call(gt[t], task["initial_config"],
                                                               task["involved_classes"], key + "_g", task["id"],
                                                               long_context=True, is_evaL_run=True)
    return bool(mtc.state_checker(model_inst, gt_inst)["valid"]
                and mtc.response_checker(model_results, gt_res, k)["valid"])


def run_turn(task, k, srv, cfg, tools, schemas, mapping, steps_f, run_id):
    key = re.sub(r"\W", "_", f"o{run_id}_{task['id']}_{k}")
    messages, backend = build_prefix(task, k, key, cfg)
    messages += task["question"][k]
    model_steps, max_prompt, n_calls, n_valid, error = [], 0, 0, 0, None
    for step in range(cfg.max_steps):
        prompt = srv.render(messages, tools, {"enable_thinking": False})
        if cfg.sizes_only:
            max_prompt = len(srv.post("/tokenize", {"content": prompt})["tokens"])
            break
        try:
            resp = srv.complete(prompt, n_predict=cfg.n_predict, temperature=cfg.temperature, seed=cfg.seed,
                                cache_prompt=True, id_slot=0)
        except ServerError as e:
            error = "context_overflow" if e.context_overflow else f"server_error: {e}"
            m = re.search(r"request \((\d+) tokens\)", e.body)
            if m:
                max_prompt = max(max_prompt, int(m.group(1)))
            if e.context_overflow and step == 0:
                error = "prefix_too_long"     # the correct history alone does not fit: turn not attemptable
            break
        text, tm = resp.get("content", ""), resp.get("timings", {})
        max_prompt = max(max_prompt, (resp.get("tokens_evaluated") or 0) + (tm.get("predicted_n") or 0))
        calls, kind = parse_reply(text, schemas, mapping)
        valid = [bfcl.call_string(c["name"], c["args"]) for c in calls if c["valid"]]
        results = iter(backend.run(valid) if valid else [])
        messages.append({"role": "assistant", "content": text})
        outs = []
        for c in calls:
            outs.append(next(results) if c["valid"] else "Error: invalid tool call: " + "; ".join(c["errors"]))
            messages.append({"role": "tool", "content": shown(outs[-1], cfg)})
        if valid:
            model_steps.append(valid)
        n_calls += len(calls)
        n_valid += sum(c["valid"] for c in calls)
        steps_f.write(json.dumps({"task": task["id"], "turn": k, "step": step, "kind": kind,
                                  "prompt_tokens": resp.get("tokens_evaluated"), "prompt_processed": tm.get("prompt_n"),
                                  "generated": tm.get("predicted_n"), "prefill_ms": tm.get("prompt_ms"),
                                  "decode_ms": tm.get("predicted_ms"), "stop_type": resp.get("stop_type"),
                                  "calls": [{"name": c["name"], "args": c["args"], "valid": c["valid"],
                                             "errors": c["errors"]} for c in calls],
                                  "tool_outputs": [o[:2000] for o in outs], "output": text}) + "\n")
        steps_f.flush()
        if kind == "answer":
            break
    # Overflow mid-turn is scored on the calls made before it, as in harness.run (a turn whose calls were right
    # but whose final answer did not fit still passes the state check).
    correct = None if cfg.sizes_only or error == "prefix_too_long" else score_turn(task, k, model_steps, key)
    return {"task": task["id"], "turn": k, "custom": bool(task.get("check")), "gt_calls": task["ground_truth"][k],
            "model_calls": model_steps, "correct": correct, "graded": bool(task["ground_truth"][k]),
            "max_prompt_tokens": max_prompt, "fits_16k": max_prompt < 16384 if max_prompt else None,
            "calls": n_calls, "valid_calls": n_valid, "error": error}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="oracle")
    ap.add_argument("--out", type=Path, help="existing directory = resume (finished task x turn pairs are skipped)")
    ap.add_argument("--url")
    ap.add_argument("--server-bin")
    ap.add_argument("--model")
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--server-args", default="")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=624)
    ap.add_argument("--compact-outputs", action="store_true", help="S5a compaction (see harness/compact.py)")
    ap.add_argument("--compact-lists", type=int, metavar="N", help="S5b list cap (with --compact-outputs)")
    ap.add_argument("--sizes-only", action="store_true", help="only measure each turn's prompt size")
    cfg = ap.parse_args()
    if not cfg.url and not (cfg.server_bin and cfg.model):
        ap.error("give --url, or --server-bin and --model")

    bfcl.use_bfcl()
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    tasks = bfcl.load_tasks(cfg.split)
    raw = bfcl.load_schemas()
    schemas, tools = {s["name"]: s for s in raw}, bfcl.to_openai_tools(raw)

    out = cfg.out or ROOT / "results/runs" / f"{cfg.tag}{'-sizes' if cfg.sizes_only else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    turns_path = out / "oracle_turns.jsonl"
    done = set()
    if turns_path.exists():
        done = {(r["task"], r["turn"]) for r in map(json.loads, turns_path.read_text(encoding="utf-8").splitlines())}
    todo = [(t, k) for t in tasks for k in range(len(t["question"])) if (t["id"], k) not in done]
    print(f"== {out}\n   {len(todo)} task x turn pairs to run", flush=True)

    if cfg.url:
        srv = LlamaServer(cfg.url)
    else:
        srv = LlamaServer.launch(cfg.server_bin, cfg.model, cfg.ctx, cfg.threads, cfg.port,
                                 shlex.split(cfg.server_args), out / "server.log")
    (out / "oracle_run.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(cfg).items()},
                                                    "server_cmd": getattr(srv, "cmd", None)}, indent=2), encoding="utf-8")
    run_id = time.strftime("%H%M%S")
    try:
        with open(out / "oracle_steps.jsonl", "a", encoding="utf-8") as steps_f, \
             open(turns_path, "a", encoding="utf-8") as turns_f:
            for i, (task, k) in enumerate(todo):
                t0 = time.time()
                r = run_turn(task, k, srv, cfg, tools, schemas, GORILLA_TO_OPENAPI, steps_f, run_id)
                r["wall_s"] = round(time.time() - t0, 1)
                turns_f.write(json.dumps(r) + "\n")
                turns_f.flush()
                print(f"[{i + 1}/{len(todo)}] {task['id']} turn {k}: correct={r['correct']} "
                      f"max_prompt={r['max_prompt_tokens']} {r['error'] or ''} ({r['wall_s']}s)", flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
