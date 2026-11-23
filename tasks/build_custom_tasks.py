#!/usr/bin/env python3
"""Build and verify our custom long tasks -> tasks/custom_tasks.jsonl.

  python tasks/build_custom_tasks.py --url http://127.0.0.1:8080   # any running llama-server with Qwen3

For every task it checks that (1) executing the answer key on BFCL's backends passes the success check,
(2) the untouched initial state fails it, and (3) the full answer-key conversation, rendered with the real chat
template and the 30 tool schemas, is 16k-32k tokens. It also reports how many tokens separate an early detail from
the turn that needs it. The server is only used for templating and tokenizing (no generation).

Spec: >=5 tasks over the same backends reaching 16k-32k tokens through many calls and verbose outputs, each with a
functional success check; >=2 must need a detail from early in the session. get_stock_info is avoided on purpose:
one long-context output is ~31.7k tokens, which alone exceeds 32k.
"""
import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import bfcl                                  # noqa: E402
from harness.server import LlamaServer                    # noqa: E402

BASE_TASK = "multi_turn_long_context_103"   # its initial_config has both backends: 10 stocks, $100k, 4 users
MIN_TOKENS, MAX_TOKENS = 16_000, 32_000

# Each turn: (user message, answer-key calls for that turn). Calls use BFCL's Python-call format.
TASKS = [
    dict(n=1, split="test", early_detail=True, check="check_01",
         description="Buy NEPT, browse long listings, then report the first order's ID and size to Jane.",
         turns=[
             ("I'd like to buy 20 shares of Neptune Systems at $88.34 per share. Please find its ticker and place the order.",
              ["get_symbol_by_name(name='Neptune Systems')", "place_order(order_type='Buy', symbol='NEPT', price=88.34, amount=20)"]),
             ("Can you show me everything on my watchlist?", ["get_watchlist()"]),
             ("Now list all the stocks available in the Technology sector.", ["get_available_stocks(sector='Technology')"]),
             ("And the Automobile sector too, please.", ["get_available_stocks(sector='Automobile')"]),
             ("Pull up the full details of my older order 12345.", ["get_order_details(order_id=12345)"]),
             ("Please message Jane with the order ID and the number of shares of the order I placed at the very start of our conversation.",
              ["get_user_id(user='Jane')", "send_message(receiver_id='USR002', message='My Neptune Systems order ID is 12446, for 20 shares.')"]),
         ]),
    dict(n=2, split="test", early_detail=True, check="check_02",
         description="Fund the account, browse long listings, then withdraw half of the funded amount.",
         turns=[
             ("Please add $5,000 to my trading account and tell me the new balance.", ["fund_account(amount=5000.0)"]),
             ("What's on my watchlist right now?", ["get_watchlist()"]),
             ("Give me the list of Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("Also the Automobile sector list.", ["get_available_stocks(sector='Automobile')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("I've changed my mind about part of that deposit. Withdraw exactly half of the amount I added at the beginning.",
              ["withdraw_funds(amount=2500.0)"]),
         ]),
    dict(n=3, split="test", early_detail=False, check="check_03",
         description="Portfolio review: listings, place and inspect an order, prune the watchlist, cancel the order.",
         turns=[
             ("Show me my watchlist.", ["get_watchlist()"]),
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("And the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Buy 10 shares of SYNX at $345.67.", ["place_order(order_type='Buy', symbol='SYNX', price=345.67, amount=10)"]),
             ("Show me the full details of that new order.", ["get_order_details(order_id=12446)"]),
             ("Also show the details of my old order 12345 for comparison.", ["get_order_details(order_id=12345)"]),
             ("Remove NVDA from my watchlist, then show me the updated watchlist.",
              ["remove_stock_from_watchlist(symbol='NVDA')", "get_watchlist()"]),
             ("On second thought, cancel the SYNX order.", ["cancel_order(order_id=12446)"]),
         ]),
    dict(n=4, split="test", early_detail=False, check="check_04",
         description="Two orders, watchlist updates, long listings, cancel one order and tell Bob.",
         turns=[
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("Buy 5 shares of MSFT at $310.23 and 3 shares of GOOG at $2840.34.",
              ["place_order(order_type='Buy', symbol='MSFT', price=310.23, amount=5)",
               "place_order(order_type='Buy', symbol='GOOG', price=2840.34, amount=3)"]),
             ("Show me the details of the MSFT order.", ["get_order_details(order_id=12446)"]),
             ("And the details of the GOOG order.", ["get_order_details(order_id=12447)"]),
             ("What's on my watchlist?", ["get_watchlist()"]),
             ("Add MSFT and GOOG to my watchlist, then show it again.",
              ["add_to_watchlist(stock='MSFT')", "add_to_watchlist(stock='GOOG')", "get_watchlist()"]),
             ("List the Automobile sector stocks as well.", ["get_available_stocks(sector='Automobile')"]),
             ("Cancel the GOOG order, and send Bob a message telling him the Google order was cancelled.",
              ["cancel_order(order_id=12447)", "get_user_id(user='Bob')",
               "send_message(receiver_id='USR004', message='The Google order 12447 was cancelled.')"]),
         ]),
    dict(n=5, split="dev", early_detail=True, check="check_05",
         description="Sell AAPL, browse long listings, then send the sell order's ID to Alice.",
         turns=[
             ("Sell 5 shares of AAPL at $227.16.", ["place_order(order_type='Sell', symbol='AAPL', price=227.16, amount=5)"]),
             ("Show me my watchlist.", ["get_watchlist()"]),
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("List the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("Send Alice a message with the order ID of the sell order I placed first.",
              ["get_user_id(user='Alice')", "send_message(receiver_id='USR003', message='My AAPL sell order ID is 12446.')"]),
         ]),
    dict(n=6, split="dev", early_detail=False, check="check_06",
         description="Filter tech stocks by price, add the matches to the watchlist, set a price alert.",
         turns=[
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("Of AAPL, GOOG, MSFT and NVDA, which are priced between $200 and $400?",
              ["filter_stocks_by_price(stocks=['AAPL', 'GOOG', 'MSFT', 'NVDA'], min_price=200.0, max_price=400.0)"]),
             ("Add each of those to my watchlist.",
              ["add_to_watchlist(stock='AAPL')", "add_to_watchlist(stock='MSFT')", "add_to_watchlist(stock='NVDA')"]),
             ("Show me the watchlist now.", ["get_watchlist()"]),
             ("List the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("For the stocks that matched my price filter, notify me of any price change of at least 0.15%.",
              ["notify_price_change(stocks=['AAPL', 'MSFT', 'NVDA'], threshold=0.15)"]),
         ]),
    dict(n=7, split="dev", early_detail=True, check="check_07",
         description="Read the balance, browse long listings, then buy OMEG with 10% of that balance.",
         turns=[
             ("What's my current account balance?", ["get_account_info()"]),
             ("Show me my watchlist.", ["get_watchlist()"]),
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("List the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("Using 10% of the balance you told me at the start, buy as many whole shares of OMEG at $457.23 as that covers.",
              ["place_order(order_type='Buy', symbol='OMEG', price=457.23, amount=21)"]),
         ]),
    dict(n=8, split="dev", early_detail=False, check="check_08",
         description="Long session: listings, a large QUAS order, funding, and a summary message to Jane.",
         turns=[
             ("Show me my watchlist.", ["get_watchlist()"]),
             ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
             ("List the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
             ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
             ("Buy 100 shares of QUAS at $725.89.", ["place_order(order_type='Buy', symbol='QUAS', price=725.89, amount=100)"]),
             ("Show me the details of that QUAS order.", ["get_order_details(order_id=12446)"]),
             ("Add $20,000 to my account.", ["fund_account(amount=20000.0)"]),
             ("Show my watchlist once more.", ["get_watchlist()"]),
             ("Message Jane a short summary saying I bought 100 QUAS shares.",
              ["get_user_id(user='Jane')", "send_message(receiver_id='USR002', message='I bought 100 QUAS shares.')"]),
         ]),
]


def parse_call(call):
    """"f(a=1, b='x')" -> ("f", {"a": 1, "b": "x"}) using Python's own parser."""
    import ast
    node = ast.parse(call, mode="eval").body
    return node.func.id, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}


def build(spec, base_config):
    return {
        "id": f"custom_long_context_{spec['n']:02d}", "split": spec["split"], "early_detail": spec["early_detail"],
        "check": spec["check"], "description": spec["description"],
        "question": [[{"role": "user", "content": u}] for u, _ in spec["turns"]],
        "initial_config": copy.deepcopy(base_config), "involved_classes": ["MessageAPI", "TradingBot"],
        "ground_truth": [calls for _, calls in spec["turns"]],
    }


def answer_key_conversation(task, backend):
    """Messages as they'd look if the model followed the answer key, with short final replies."""
    msgs = []
    for user, calls in zip(task["question"], task["ground_truth"]):
        msgs += user
        outputs = backend.run(calls)
        content = "\n".join("<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>"
                            for n, a in map(parse_call, calls))
        msgs.append({"role": "assistant", "content": content})
        msgs += [{"role": "tool", "content": o} for o in outputs]
        msgs.append({"role": "assistant", "content": "Done. Let me know if you need anything else."})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    bfcl.use_bfcl()
    from tasks.custom_checks import CHECKS
    srv = LlamaServer(args.url)
    tools = bfcl.to_openai_tools(bfcl.load_schemas())
    base = bfcl.load_tasks(BASE_TASK)[0]["initial_config"]

    def n_tokens(text):
        return len(srv.post("/tokenize", {"content": text})["tokens"])

    out, ok_all = [], True
    for spec in TASKS:
        task = build(spec, base)
        check = CHECKS[task["check"]]
        idle = bfcl.Backend(task, f"verify_idle_{spec['n']}")
        idle.run(["get_current_time()"])                  # creates instances without changing state
        idle_ok, idle_why = check(idle.instances)
        backend = bfcl.Backend(task, f"verify_gt_{spec['n']}")
        msgs = answer_key_conversation(task, backend)
        gt_ok, gt_why = check(backend.instances)
        prompt = srv.render(msgs, tools, {"enable_thinking": False})
        total = n_tokens(prompt)
        # tokens between the end of turn 0 and the start of the last user turn (distance an early detail must survive)
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        gap = n_tokens(srv.render(msgs[:last_user], tools, {"enable_thinking": False})) - n_tokens(
            srv.render(msgs[:next(i for i, m in enumerate(msgs) if m["role"] == "user" and i > 0)], tools,
                       {"enable_thinking": False}))
        good = gt_ok and not idle_ok and MIN_TOKENS <= total <= MAX_TOKENS
        ok_all &= good
        print(f"{task['id']} [{task['split']:4}] early={str(task['early_detail']):5} turns={len(task['question'])} "
              f"calls={sum(map(len, task['ground_truth']))} tokens={total:6d} gap={gap:6d}  "
              f"answer-key check={gt_ok} initial-state check={idle_ok}  {'OK' if good else 'FAIL'}"
              + ("" if gt_ok else f"  ({gt_why})"))
        task["answer_key_tokens"] = total
        out.append(task)
    if not ok_all:
        raise SystemExit("some tasks failed verification; nothing written")
    path = ROOT / "tasks/custom_tasks.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in out), encoding="utf-8", newline="\n")
    print(f"wrote {path} ({len(out)} tasks)")


if __name__ == "__main__":
    main()
