"""Command-line entry point.

  python -m src.cli index   --input "<pdf|folder>" --patient <id>
  python -m src.cli run     --input "<pdf|folder>" --patient <id> [--chaos R] [--max-steps N]

`index` runs only the cheap ingestion pass and prints the page-index table
(useful early demo + proves the vision OCR works). `run` executes the full agent
loop and writes draft.json, draft.md, trace.jsonl under outputs/<patient>/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config, ingestion, summary
from .agent import DischargeAgent
from .policy import make_llm_policy
from .schema import AgentState
from .tools import make_tools
from .trace import Tracer


def _resolve_pdf(input_path: str) -> Path:
    p = Path(input_path)
    if p.is_dir():
        pdfs = sorted(p.glob("*.pdf"))
        if not pdfs:
            raise SystemExit(f"No PDFs found in folder {p}")
        # Multi-PDF folders: the largest is treated as the source record here;
        # extend to merge all pages if a future patient ships several files.
        return max(pdfs, key=lambda f: f.stat().st_size)
    if not p.exists():
        raise SystemExit(f"Input not found: {p}")
    return p


def cmd_index(args) -> None:
    pdf = _resolve_pdf(args.input)
    print(f"Rendering + triaging {pdf.name} for patient '{args.patient}' …")
    index = ingestion.build_page_index(pdf, args.patient)
    print(f"\n{'pg':>3}  {'type':<18} {'leg':<7} summary")
    print("-" * 80)
    for e in index:
        print(f"{e.page_no:>3}  {e.doc_type_guess:<18} {e.legibility.value:<7} {e.summary[:50]}")
    # persist the index so `run` can reuse it without re-triaging
    out = config.patient_dir(args.patient)
    out.mkdir(parents=True, exist_ok=True)
    (out / "page_index.json").write_text(json.dumps([e.to_dict() for e in index], indent=2))
    print(f"\nSaved page index -> {out / 'page_index.json'}")


def cmd_run(args) -> None:
    pdf = _resolve_pdf(args.input)
    patient = args.patient
    out_dir = config.patient_dir(patient)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse a saved page index if present, else build it.
    idx_path = out_dir / "page_index.json"
    if idx_path.exists():
        from .schema import Legibility, PageEntry
        raw = json.loads(idx_path.read_text())
        index = [
            PageEntry(page_no=e["page_no"], doc_type_guess=e["doc_type_guess"],
                      summary=e["summary"], legibility=Legibility(e["legibility"]),
                      extracted=False, cache_key=e.get("cache_key"))
            for e in raw
        ]
        print(f"Loaded cached page index ({len(index)} pages).")
    else:
        print("Building page index …")
        index = ingestion.build_page_index(pdf, patient)

    tracer = Tracer(out_dir / "trace.jsonl", echo=not args.quiet)
    tools = make_tools(patient, failure_rate=args.chaos)
    policy = make_llm_policy()
    agent = DischargeAgent(patient, policy, tools, tracer, max_steps=args.max_steps)

    print(f"\nRunning discharge agent on '{patient}' (max_steps={args.max_steps}, chaos={args.chaos}) …")
    state: AgentState = agent.run(index)

    (out_dir / "draft.json").write_text(json.dumps(state.to_dict(), indent=2, default=str))
    (out_dir / "draft.md").write_text(summary.render_markdown(state))
    print("\n" + "=" * 60)
    print("Coverage:", summary.coverage_stats(state))
    print(f"Wrote:\n  {out_dir/'draft.md'}\n  {out_dir/'draft.json'}\n  {out_dir/'trace.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="discharge-agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="render + triage pages, print the page index")
    pi.add_argument("--input", required=True)
    pi.add_argument("--patient", required=True)
    pi.set_defaults(func=cmd_index)

    pr = sub.add_parser("run", help="run the full agent loop and write the draft")
    pr.add_argument("--input", required=True)
    pr.add_argument("--patient", required=True)
    pr.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    pr.add_argument("--chaos", type=float, default=0.0, help="tool failure injection rate 0..1")
    pr.add_argument("--quiet", action="store_true")
    pr.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
