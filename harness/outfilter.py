"""Per-task tool-output filters (harness category, see results/harness_improvements.md).

Applied after S5a/S5b compaction (harness/compact.py), to what the model sees only. The backend still runs every
call, scoring is untouched, and the raw outputs are logged in steps.jsonl. All rules are generic: none is keyed on
a tool name or a task. State is per task (one OutputFilter per session), so a task's prompts do not depend on
which task ran before it.

  H2  dedup_calls:  a valid call with the same name and arguments as an earlier call in this task that returns
                    exactly the same output -> a one-line note pointing at the earlier step.
  H1  dedup_text:   a string longer than TEXT_MIN characters that the model has already seen in this task
                    (compared after masking ticker-like upper-case words) -> a one-line reference.
  H3  cap_strings:  any string longer than N characters -> cut at a word boundary + how much was omitted.

Each filter only appends new text to the prompt (earlier messages never change), so prompt caching keeps working.
"""
import json
import re

from .compact import _parse

TEXT_MIN = 200
_TICKER = re.compile(r"\b[A-Z]{2,5}\b")


def _dump(obj):
    return json.dumps(obj, default=lambda o: "..." if o is Ellipsis else str(o))


class OutputFilter:
    def __init__(self, dedup_calls=False, dedup_text=False, cap_strings=None):
        self.dedup_calls, self.dedup_text, self.cap_strings = dedup_calls, dedup_text, cap_strings
        self.calls = {}      # (name, args json) -> (raw output, where it was first shown)
        self.texts = {}      # masked text -> (exact text, where it was first shown)

    @property
    def active(self):
        return bool(self.dedup_calls or self.dedup_text or self.cap_strings)

    def apply(self, name, args, raw, shown, where):
        """Return (text the model sees, list of filters that changed it). `where` labels this step for references."""
        tags = []
        if self.dedup_calls and name is not None:
            key = (name, json.dumps(args, sort_keys=True, default=str))
            prev = self.calls.get(key)
            if prev is not None and prev[0] == raw:
                return _dump({"note": f"Same result as your identical {name} call at {prev[1]}; "
                                      f"nothing has changed since."}), ["call"]
            if prev is None or prev[0] != raw:
                self.calls[key] = (raw, where)
        if not (self.dedup_text or self.cap_strings):
            return shown, tags
        obj = _parse(shown) if isinstance(shown, str) else None
        if not isinstance(obj, (list, dict)):
            return shown, tags
        new = self._walk(obj, where, tags)
        return (shown, tags) if not tags else (_dump(new), sorted(set(tags)))

    def _walk(self, v, where, tags):
        if isinstance(v, list):
            return [self._walk(x, where, tags) for x in v]
        if isinstance(v, dict):
            return {k: self._walk(x, where, tags) for k, x in v.items()}
        if not isinstance(v, str):
            return v
        if self.dedup_text and len(v) > TEXT_MIN:
            text = " ".join(v.split())
            masked = _TICKER.sub("#", text)
            prev = self.texts.get(masked)
            if prev is not None:
                tags.append("text")
                same = "same text" if prev[0] == text else "same text apart from the symbol"
                return f"[{same} as shown at {prev[1]}]"
            self.texts[masked] = (text, where)
        if self.cap_strings and len(v) > self.cap_strings:
            text = " ".join(v.split())
            if len(text) > self.cap_strings:
                cut = text[:self.cap_strings].rsplit(" ", 1)[0]
                tags.append("cap")
                return f"{cut} [... {len(text) - len(cut)} more characters omitted]"
        return v
