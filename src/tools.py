"""Mock external tools + a robustness wrapper (Hard requirements #7 and #8).

The agent decides *when* to call these — nothing here is invoked by a hardcoded
pipeline. Every tool returns a ``ToolResult`` and never raises uncaught: the
wrapper retries on failure, distinguishes a *failed* call from an *empty* result,
and reports exhausted failures rather than pretending success.

Fault injection (``config.TOOL_FAILURE_RATE`` or per-call ``force_fail``) lets us
prove the recovery paths in the demo and in tests.
"""

from __future__ import annotations

import itertools
import random
import re
import time
from typing import Any, Callable, Optional

from . import config, ingestion
from .schema import ToolResult


class _DeterministicChaos:
    """Seeded RNG so 'random' failures are reproducible for the demo/tests."""

    def __init__(self, seed: int = 7):
        self._rng = random.Random(seed)

    def should_fail(self, rate: float) -> bool:
        return self._rng.random() < rate


_chaos = _DeterministicChaos()


def with_robustness(
    fn: Callable[..., Any],
    *,
    tool_name: str,
    failure_rate: Optional[float] = None,
    force_fail: bool = False,
    empty_is_ok: bool = True,
) -> Callable[..., ToolResult]:
    """Wrap a raw tool fn so it retries, times out, and always returns ToolResult.

    - Transient failures (raised exceptions or injected faults) are retried up
      to ``config.TOOL_MAX_RETRIES`` times.
    - A call that exhausts retries returns ``ToolResult.failure`` — NEVER a
      success with empty data. This is the "never behave as if a failed call
      succeeded" guarantee.
    - An empty-but-successful result (e.g. no drug interactions) is a fact and
      returns ``ToolResult.success([])`` when ``empty_is_ok`` is True.
    """
    rate = config.TOOL_FAILURE_RATE if failure_rate is None else failure_rate

    def wrapped(*args, **kwargs) -> ToolResult:
        last_error = "exception"
        for attempt in range(1, config.TOOL_MAX_RETRIES + 2):
            try:
                if force_fail or _chaos.should_fail(rate):
                    raise RuntimeError(f"injected fault in {tool_name}")
                start = time.monotonic()
                data = fn(*args, **kwargs)
                if time.monotonic() - start > config.TOOL_TIMEOUT_S:
                    last_error = "timeout"
                    raise TimeoutError(tool_name)
                # Distinguish empty from failed.
                is_empty = data is None or (hasattr(data, "__len__") and len(data) == 0)
                if is_empty and not empty_is_ok:
                    last_error = "empty"
                    raise ValueError(f"{tool_name} returned empty")
                return ToolResult.success(data, attempts=attempt)
            except (TimeoutError,):
                last_error = "timeout"
            except (ValueError,) as e:
                last_error = "empty" if "empty" in str(e) else "exception"
            except Exception:
                last_error = "exception"
            # brief backoff between attempts (kept tiny for demo speed)
            time.sleep(0.01)
        return ToolResult.failure(last_error, attempts=config.TOOL_MAX_RETRIES + 1)

    wrapped.__name__ = f"{tool_name}_robust"
    return wrapped


# --- Raw tool implementations ---------------------------------------------

def _raw_extract_page(page_no: int, patient_id: str) -> dict[str, Any]:
    """Deep-read one page. Raises on read/parse failure (wrapper converts it)."""
    return ingestion.extract_page(page_no, patient_id)


# A tiny mock interaction database. Keys are normalized generic/brand tokens.
# Realistic enough to surface one genuine interaction in patient 2's med list.
_INTERACTION_DB: dict[frozenset[str], dict[str, str]] = {
    frozenset({"ofloxacin", "ondansetron"}): {
        "severity": "moderate",
        "note": "Both can prolong the QT interval; concurrent use may increase arrhythmia risk.",
    },
    frozenset({"pantoprazole", "rabeprazole"}): {
        "severity": "minor",
        "note": "Duplicate proton-pump inhibitor therapy; review for redundancy.",
    },
    frozenset({"esomeprazole", "pantoprazole"}): {
        "severity": "minor",
        "note": "Duplicate proton-pump inhibitor therapy; review for redundancy.",
    },
}

# Map common brand names in the data to generic tokens the DB understands.
_BRAND_TO_GENERIC = {
    "raciper": "esomeprazole",
    "emeset": "ondansetron",
    "oflox": "ofloxacin",
    "ofloxtz": "ofloxacin",
    "pan": "pantoprazole",
    "pantop": "pantoprazole",
    "pantocid": "pantoprazole",
    "pantodac": "pantoprazole",
}
# Generic names map to themselves, so "PANTOPRAZOLE SODIUM" is still pantoprazole.
_KNOWN_DRUGS = {g: g for pair in _INTERACTION_DB for g in pair} | _BRAND_TO_GENERIC


_FORM_PREFIXES = ("tab", "cap", "inj", "syp", "tablet", "capsule")
_SCHEDULE_WORDS = ("od", "bd", "bid", "tds", "tid", "qid", "hs", "sos", "stat", "prn")


def _normalize_drug(name: str) -> str:
    """Reduce a prescription line to the drug it names, so that
    "1. TAB. OFLOX TZ 1-0-1 5 DAYS" and "Oflox-TZ" both give "ofloxacin"."""
    name = re.sub(r"^\s*\d+\s*[.)]\s*", "", name.lower())  # list number
    words = [w for w in re.findall(r"[^\W_]+", name) if w not in _FORM_PREFIXES]
    # The name stops where the dose or the schedule starts.
    drug = list(itertools.takewhile(
        lambda w: not w[0].isdigit() and w not in _SCHEDULE_WORDS, words
    ))
    letters = ["".join(ch for ch in w if ch.isalpha()) for w in drug or words]
    letters = [w for w in letters if w]
    if letters and letters[0] in _KNOWN_DRUGS:
        return _KNOWN_DRUGS[letters[0]]
    return "".join(letters)


def _raw_drug_interaction_lookup(meds: list[str]) -> list[dict[str, Any]]:
    """Mock interaction check. Empty list = no known interactions (a real fact)."""
    generics = [_normalize_drug(m) for m in meds if m]
    found: list[dict[str, Any]] = []
    for combo, info in _INTERACTION_DB.items():
        if combo.issubset(set(generics)):
            found.append({"drugs": sorted(combo), **info})
    return found


def _raw_reconcile_meds(
    admission_meds: list[str], discharge_meds: list[str]
) -> dict[str, list[str]]:
    """Diff two med lists by normalized drug name. Returns added/stopped/continued.
    'changed' (dose differences) is handled by the agent comparing the raw
    strings; here we surface set-level membership changes."""
    a = {_normalize_drug(m): m for m in admission_meds if m}
    d = {_normalize_drug(m): m for m in discharge_meds if m}
    added = [d[k] for k in d if k not in a]
    stopped = [a[k] for k in a if k not in d]
    continued = [d[k] for k in d if k in a]
    return {"added": added, "stopped": stopped, "continued": continued}


# --- Public, robustness-wrapped tools --------------------------------------

def make_tools(patient_id: str, *, failure_rate: Optional[float] = None) -> dict[str, Callable[..., ToolResult]]:
    """Build the tool registry the agent is offered. ``failure_rate`` lets the
    chaos/robustness demo crank up injected faults."""
    return {
        "extract_page": with_robustness(
            lambda page_no: _raw_extract_page(page_no, patient_id),
            tool_name="extract_page",
            failure_rate=failure_rate,
        ),
        "drug_interaction_lookup": with_robustness(
            _raw_drug_interaction_lookup,
            tool_name="drug_interaction_lookup",
            failure_rate=failure_rate,
            empty_is_ok=True,  # [] means 'no interactions', a valid fact
        ),
        "reconcile_meds": with_robustness(
            _raw_reconcile_meds,
            tool_name="reconcile_meds",
            failure_rate=failure_rate,
        ),
    }
