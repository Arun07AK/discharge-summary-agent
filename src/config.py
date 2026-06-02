"""Central configuration: budgets, thresholds, model, paths.

No secrets live here. The API key is read from the environment *only when a live
LLM call is about to happen* (see ``require_api_key``), so offline work — tests,
cache replays, rendering the page index — never demands a key.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = REPO_ROOT / "outputs"


def patient_dir(patient_id: str) -> Path:
    return OUTPUTS_DIR / patient_id


def cache_dir(patient_id: str) -> Path:
    """Per-page OCR/extraction cache. Keyed by image hash + extractor version."""
    return patient_dir(patient_id) / "cache"


def pages_dir(patient_id: str) -> Path:
    """Rendered page PNGs (gitignored — regenerated from the source PDF)."""
    return patient_dir(patient_id) / "pages"


# --- LLM -------------------------------------------------------------------
MODEL = os.environ.get("DISCHARGE_AGENT_MODEL", "gpt-4o")
TEMPERATURE = 0.0  # deterministic enough for a reproducible demo
LLM_TIMEOUT_S = 90
LLM_MAX_RETRIES = 2  # SDK-level transport retries
LLM_BACKOFF_RETRIES = 3  # our explicit 429/timeout backoff (5s,15s,35s) for TPM caps

# Bump this string whenever the extraction prompt/format changes. It is mixed
# into the cache key so a stale cache is never silently reused.
EXTRACTOR_VERSION = "v1"

# --- Agent control (Hard requirement #9) -----------------------------------
MAX_STEPS = int(os.environ.get("DISCHARGE_AGENT_MAX_STEPS", "60"))
# If the (sections, open_questions) state hash does not change for this many
# consecutive steps, we force-terminate to a draft with a `stalled` flag.
STALL_PATIENCE = 5
# Per-tool-type call budget, so the agent cannot livelock on one tool.
MAX_CALLS_PER_TOOL = 12
# extract_page deserves a larger budget than the generic per-tool cap: a 71-page
# record has many relevant pages. Recording (update_section) is unlimited.
MAX_EXTRACT_CALLS = 20

# --- Tool robustness (Hard requirement #8) ---------------------------------
TOOL_MAX_RETRIES = 2
TOOL_TIMEOUT_S = 30
# Optional fault injection for the robustness demo. Probability a wrapped tool
# call fails on a given attempt. 0.0 in normal runs; the test + a --chaos flag
# raise it to prove retry/fallback/report behavior.
TOOL_FAILURE_RATE = float(os.environ.get("DISCHARGE_AGENT_TOOL_FAILURE_RATE", "0.0"))

# --- Provenance / safety thresholds (Hard requirement #3) ------------------
# A `sourced` field's quote must fuzzily appear in the cited page's OCR text at
# or above this score (rapidfuzz partial_ratio, 0-100) or it is downgraded.
QUOTE_MATCH_THRESHOLD = 80
# Numeric values within this relative tolerance are treated as equal when
# deciding whether two extractions conflict (e.g. 1.65 vs 1.66 mg/dl).
NUMERIC_CONFLICT_TOLERANCE = 0.02


def _load_dotenv() -> None:
    """Minimal .env loader (no dependency). Only sets keys not already in env."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def require_api_key() -> str:
    """Return the OpenAI API key or fail fast with a clear message.

    Called immediately before any live LLM request — never at import time — so
    that offline paths (tests, cached runs) work without a key. Reads a
    gitignored .env if present (real key stays out of the repo).
    """
    _load_dotenv()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your "
            "key, or export OPENAI_API_KEY in the shell before a live run. "
            "(Cached runs and tests do not need a key.)"
        )
    return key
