"""Functional success checks for our custom long tasks.

Each check receives the final backend instances of the session ({"TradingBot": obj, "MessageAPI": obj}) and
returns (passed, reason). Checks test the outcome the user asked for, not the exact calls, so any correct way of
reaching it passes. Free-text messages are checked for the required facts only (case-insensitive).
"""


def _orders(tb):
    return {k: v for k, v in tb.orders.items() if isinstance(v, dict)}


def _messages_to(msg, receiver_id):
    return [m[receiver_id] for m in msg.inbox if receiver_id in m]


def _message_with(msg, receiver_id, *facts):
    for text in _messages_to(msg, receiver_id):
        if all(f.lower() in str(text).lower() for f in facts):
            return True, f"message to {receiver_id} contains {facts}"
    return False, f"no message to {receiver_id} containing all of {facts}"


def _order(tb, symbol, order_type, amount, status=None):
    for oid, o in _orders(tb).items():
        if (o.get("symbol") == symbol and str(o.get("order_type", "")).lower() == order_type.lower()
                and o.get("amount") == amount and (status is None or o.get("status") == status)):
            return oid
    return None


def _all(*results):
    for ok, why in results:
        if not ok:
            return False, why
    return True, "; ".join(why for _, why in results)


def check_01(inst):   # early detail: order ID + share count from turn 0, reported after ~13k tokens of listings
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    oid = _order(tb, "NEPT", "Buy", 20)
    if oid is None:
        return False, "no Buy order for 20 NEPT"
    return _message_with(msg, "USR002", str(oid), "20")


def check_02(inst):   # early detail: withdraw half of the amount funded in turn 0
    bal = inst["TradingBot"].account_info["balance"]
    return (abs(bal - 102500.0) < 0.01, f"balance {bal} (expected 102500.0)")


def check_03(inst):
    tb = inst["TradingBot"]
    oid = _order(tb, "SYNX", "Buy", 10, "Cancelled")
    return _all((oid is not None, "SYNX Buy 10 order cancelled" if oid else "no cancelled SYNX Buy 10 order"),
                ("NVDA" not in tb.watch_list, "NVDA removed from watchlist"))


def check_04(inst):
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    return _all((_order(tb, "MSFT", "Buy", 5, "Open") is not None, "MSFT order still open"),
                (_order(tb, "GOOG", "Buy", 3, "Cancelled") is not None, "GOOG order cancelled"),
                (all(s in tb.watch_list for s in ("MSFT", "GOOG")), "MSFT and GOOG on watchlist"),
                _message_with(msg, "USR004", "cancel"))


def check_05(inst):   # early detail: sell-order ID from turn 0
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    oid = _order(tb, "AAPL", "Sell", 5)
    if oid is None:
        return False, "no Sell order for 5 AAPL"
    return _message_with(msg, "USR003", str(oid))


def check_06(inst):
    wl = inst["TradingBot"].watch_list
    missing = [s for s in ("AAPL", "MSFT", "NVDA") if s not in wl]
    return (not missing and "GOOG" not in wl, f"watchlist {wl[:8]}, missing {missing}")


def check_07(inst):   # early detail: 10% of the balance reported in turn 0, in whole shares
    oid = _order(inst["TradingBot"], "OMEG", "Buy", 21)
    return (oid is not None, "Buy order for 21 OMEG" if oid else "no Buy order for exactly 21 OMEG")


def check_08(inst):
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    bal = tb.account_info["balance"]
    return _all((_order(tb, "QUAS", "Buy", 100, "Open") is not None, "QUAS Buy 100 open"),
                (abs(bal - 120000.0) < 0.01, f"balance {bal}"),
                _message_with(msg, "USR002", "QUAS"))


CHECKS = {f"check_{i:02d}": globals()[f"check_{i:02d}"] for i in range(1, 9)}


# ---- live-demo tasks (tasks/demo_tasks.jsonl; outside the trace set, never used for tuning) ----------------------

def demo_01(inst):    # early detail: the cancelled order's ID, from turn 4, sent in turn 6
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    oid = _order(tb, "TSLA", "Buy", 15, "Cancelled")
    return _all(("OMEG" not in tb.watch_list, "OMEG removed from watchlist"),
                (oid is not None, "TSLA Buy 15 order cancelled" if oid else "no cancelled TSLA Buy 15 order"),
                _message_with(msg, "USR004", str(oid)) if oid else (False, "no order ID to message"))


def demo_02(inst):    # early detail: 5% of the balance reported in turn 1 -> 14 whole SYNX shares
    tb = inst["TradingBot"]
    return _all((all(s in tb.watch_list for s in ("NVDA", "SYNX")), "NVDA and SYNX on watchlist"),
                (_order(tb, "SYNX", "Buy", 14) is not None, "Buy order for exactly 14 SYNX"))


def demo_03(inst):
    tb, msg = inst["TradingBot"], inst["MessageAPI"]
    sent = " ".join(str(t) for t in _messages_to(msg, "USR003")).lower()
    return _all((_order(tb, "NEPT", "Buy", 30) is not None, "Buy order for 30 NEPT"),
                ("30" in sent and ("nept" in sent or "neptune" in sent), "message to Alice names 30 NEPT shares"))


CHECKS.update(demo_01=demo_01, demo_02=demo_02, demo_03=demo_03)
