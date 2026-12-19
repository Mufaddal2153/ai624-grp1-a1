#!/usr/bin/env python3
"""Build and verify the live-demo tasks -> tasks/demo_tasks.jsonl.

  py -3 tasks/build_demo_tasks.py --url http://127.0.0.1:8080   # any running llama-server with Qwen3

Spec (Task 8): demonstrate the final stack live on the Pi "on a task outside the trace set". These tasks were
written and frozen on 2026-12-19, after the final stack was chosen, and are in neither the dev nor the test split.
They were never used to tune anything: changing the harness because of how a demo task went is not allowed (a
rehearsal run only checks that the demo works). They use the same backends, initial state and long-context mode as
the custom tasks, but lean on tools the trace set rarely or never exercises (remove_stock_from_watchlist,
cancel_order on a just-placed order, filter_stocks_by_price, view_messages_sent, search_messages,
get_message_stats).

Same verification as build_custom_tasks.py: the answer key passes the functional check, the untouched initial state
fails it, and the answer-key conversation is rendered and tokenized with the real chat template (reported, not
bounded: a demo task should finish in a few minutes on the Pi).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import bfcl                                            # noqa: E402
from harness.server import LlamaServer                              # noqa: E402
from tasks.build_custom_tasks import BASE_TASK, answer_key_conversation  # noqa: E402

TASKS = [
    dict(n=1, early_detail=True, check="demo_01",
         description="Prune the watchlist, buy Tesla, cancel it, then tell Bob the cancelled order's ID.",
         turns=[
             ("What's on my watchlist?", ["get_watchlist()"]),
             ("Take OMEG off my watchlist.", ["remove_stock_from_watchlist(symbol='OMEG')"]),
             ("Show me all the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("Place a buy order for 15 shares of Tesla at $667.92.",
              ["get_symbol_by_name(name='Tesla')", "place_order(order_type='Buy', symbol='TSLA', price=667.92, amount=15)"]),
             ("Actually, cancel that order.", ["cancel_order(order_id=12446)"]),
             ("Send Bob a message saying I cancelled my Tesla order, and include the order ID.",
              ["get_user_id(user='Bob')",
               "send_message(receiver_id='USR004', message='I cancelled my Tesla order, order ID 12446.')"]),
         ]),
    dict(n=2, early_detail=True, check="demo_02",
         description="Read the balance, filter stocks by price, watch the matches, buy SYNX with 5% of that balance.",
         turns=[
             ("What's my account balance right now?", ["get_account_info()"]),
             ("List the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Among TSLA, NVDA, SYNX and NEPT, which trade between $100 and $500?",
              ["filter_stocks_by_price(stocks=['TSLA', 'NVDA', 'SYNX', 'NEPT'], min_price=100.0, max_price=500.0)"]),
             ("Add those to my watchlist.", ["add_to_watchlist(stock='NVDA')", "add_to_watchlist(stock='SYNX')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("Spend 5% of the balance you told me at the start on as many whole shares of SYNX at $345.67 as that covers.",
              ["place_order(order_type='Buy', symbol='SYNX', price=345.67, amount=14)"]),
         ]),
    dict(n=3, early_detail=False, check="demo_03",
         description="Messaging: review sent messages, search them, buy NEPT, tell Alice, count messages.",
         turns=[
             ("Show me the messages I've sent so far.", ["view_messages_sent()"]),
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("Search my messages for anything that mentions XTC.", ["search_messages(keyword='XTC')"]),
             ("Buy 30 shares of Neptune Systems at $88.34.",
              ["get_symbol_by_name(name='Neptune Systems')",
               "place_order(order_type='Buy', symbol='NEPT', price=88.34, amount=30)"]),
             ("Send Alice a message saying I bought 30 shares of Neptune Systems.",
              ["get_user_id(user='Alice')",
               "send_message(receiver_id='USR003', message='I bought 30 shares of Neptune Systems.')"]),
             ("How many messages have I sent in total now?", ["get_message_stats()"]),
         ]),
]


def build(spec, base_config):
    return {
        "id": f"demo_{spec['n']:02d}", "split": "demo", "early_detail": spec["early_detail"],
        "check": spec["check"], "description": spec["description"],
        "question": [[{"role": "user", "content": u}] for u, _ in spec["turns"]],
        "initial_config": copy.deepcopy(base_config), "involved_classes": ["MessageAPI", "TradingBot"],
        "ground_truth": [calls for _, calls in spec["turns"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    bfcl.use_bfcl()
    from tasks.custom_checks import CHECKS
    srv = LlamaServer(args.url)
    tools = bfcl.to_openai_tools(bfcl.load_schemas())
    base = bfcl.load_tasks(BASE_TASK)[0]["initial_config"]

    out, ok_all = [], True
    for spec in TASKS:
        task = build(spec, base)
        check = CHECKS[task["check"]]
        idle = bfcl.Backend(task, f"demo_idle_{spec['n']}")
        idle.run(["get_current_time()"])
        idle_ok, _ = check(idle.instances)
        backend = bfcl.Backend(task, f"demo_gt_{spec['n']}")
        msgs = answer_key_conversation(task, backend)
        gt_ok, gt_why = check(backend.instances)
        total = len(srv.post("/tokenize", {"content": srv.render(msgs, tools, {"enable_thinking": False})})["tokens"])
        good = gt_ok and not idle_ok
        ok_all &= good
        print(f"{task['id']} early={str(task['early_detail']):5} turns={len(task['question'])} "
              f"calls={sum(map(len, task['ground_truth']))} tokens={total:6d}  answer-key check={gt_ok} "
              f"initial-state check={idle_ok}  {'OK' if good else 'FAIL'}  ({gt_why})")
        task["answer_key_tokens"] = total
        out.append(task)
    if not ok_all:
        raise SystemExit("some tasks failed verification; nothing written")
    path = ROOT / "tasks/demo_tasks.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in out), encoding="utf-8", newline="\n")
    print(f"wrote {path} ({len(out)} tasks)")


if __name__ == "__main__":
    main()
