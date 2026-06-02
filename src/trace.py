"""Observability (Hard requirement #10): a readable JSONL trace, one record per
step, capturing reasoning -> action chosen -> inputs -> result -> next decision.

Also prints a compact human-readable line per step to stdout during a run so the
demo video shows the agent thinking live.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: Path, echo: bool = True):
        self.path = path
        self.echo = echo
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # truncate any previous run
        self.path.write_text("")

    def record(
        self,
        step: int,
        reasoning: str,
        action: str,
        inputs: dict[str, Any],
        expected_signal: str,
        result: Any,
        next_decision: str,
    ) -> None:
        rec = {
            "step": step,
            "reasoning": reasoning,
            "action": action,
            "inputs": inputs,
            "expected_signal": expected_signal,
            "result": _truncate(result),
            "next_decision": next_decision,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.echo:
            print(f"\n── step {step} ──────────────────────────────")
            print(f"  reason : {reasoning[:160]}")
            print(f"  action : {action}  inputs={_short(inputs)}")
            print(f"  expect : {expected_signal[:120]}")
            print(f"  result : {_short(_truncate(result))}")
            print(f"  next   : {next_decision[:140]}")

    def note(self, step: int, kind: str, detail: str) -> None:
        """Record a non-action event (e.g. verification gate, stall, cap hit)."""
        with self.path.open("a") as f:
            f.write(json.dumps({"step": step, "event": kind, "detail": detail}) + "\n")
        if self.echo:
            print(f"  [{kind}] {detail}")


def _truncate(obj: Any, limit: int = 1200) -> Any:
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    if len(s) > limit:
        return s[:limit] + f"... <+{len(s) - limit} chars>"
    return obj


def _short(obj: Any, limit: int = 200) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return s if len(s) <= limit else s[:limit] + "…"
