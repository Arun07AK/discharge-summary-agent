# Discharge Summary Agent

An **agentic AI** that reads a patient's messy, image-only source-note PDFs and produces a
**structured, clinically-safe discharge-summary _draft_ for clinician review** — never an
auto-finalized document. Built from scratch (no agent framework) for the Dscribe / Unriddle
take-home.

> The single most important property: **the no-fabrication check is code, not a prompt wish.**
> Every value the draft prints is compared, deterministically, with the text of the page it cites. If
> its quote is not on that page, the value is dropped and flagged. If the quote is real but does
> not state every number and word of the value, the value is marked `pending` and flagged, never
> asserted. The check compares text, not meaning (limits below).

---

## Quick start

```bash
# 1. System dependency (PDF rendering)
brew install poppler            # macOS  (Debian: apt-get install poppler-utils)

# 2. Python deps
pip install -r requirements.txt

# 3. API key (never commit it)
cp .env.example .env            # then edit, OR:
export OPENAI_API_KEY=sk-...

# 4. Cheap pass first — render + triage every page, print the page index
python -m src.cli index --input "../Task Assets/patient 2 (1).pdf" --patient patient2

# 5. Full agent run -> draft.json, draft.md, trace.jsonl in outputs/patient2/
python -m src.cli run   --input "../Task Assets/patient 2 (1).pdf" --patient patient2

# Robustness demo: inject tool failures and watch the agent retry / fall back / flag
python -m src.cli run   --input "../Task Assets/patient 2 (1).pdf" --patient patient2 --chaos 0.3

# Part 2: learning-from-edits before/after curve (no API key needed)
python -m learning.eval_harness        # writes outputs/part2/curve.png + scores.jsonl

# Tests (no API key needed)
pytest tests/ -q
```

The OCR cache (`outputs/<patient>/cache/`) is hash-keyed and shipped, so re-runs and the demo
are fast, cheap, and deterministic without re-hitting GPT-4o vision.

---

## Part 1 — Agent design

### The loop (`src/agent.py`)
A genuine `plan → act → observe → re-plan` loop. **There is no fixed pipeline.** Each step the
*policy* (GPT-4o, `src/policy.py`) is handed the full `AgentState` and a tool menu and chooses
**exactly one** action. The only hardcoded control flow is the scaffold itself: the step budget,
stall detection, and the verification gate. Every clinical decision — which page to read, when to
reconcile meds, when to flag — is the model's, driven by the **open-questions it generates**, not
by `if doc_type == ...` branches.

Actions: `extract_page`, `update_section`, `reconcile_meds`, `drug_interaction_lookup`,
`ask_open_question`, `flag_for_review`, `emit_draft`. Each action carries an `expected_signal`
(what the agent expects to learn *before* seeing the result), which makes the trace genuinely
readable and exposes dead reasoning.

Ingestion (`src/ingestion.py`) deliberately builds only a **cheap page index** up front
(doc-type guess + one-line summary + legibility). The agent decides which of the 71 pages are
worth a deep, structured extraction — this is what keeps it an agent rather than a batch job.

### How the no-fabrication guardrail is *enforced* (`src/provenance.py`)
Every fact is a typed `Field { value, status ∈ {sourced, pending, missing, conflict}, citations:[{page_no, quote}], conflict_set, reason }`.
Before any draft is emitted, a deterministic pass (no LLM involved) runs over the fields:

1. **Verbatim-quote verification.** A `sourced` value must carry ≥1 citation whose `quote`
   fuzzily appears in the cited page's cached OCR text (`rapidfuzz.partial_ratio ≥ 80`, or a
   stdlib `difflib` fallback — there is no hard dependency). If no cited page supports it, the
   value is **deleted** (status → `missing`, reason `unverifiable_claim`) and flagged. A
   citation that merely *exists* is not enough; the quote must actually be on the page. This is
   the line that turns "don't hallucinate" into a checkable property.
2. **Value against quote.** Every number and word of the value must also be in that quote and on
   the page. A dose, date or schedule such as `1-0-1` counts as one number and must match
   exactly; in a medication list one quote has to cover each line. If something is missing, the
   value stays visible but becomes `pending` (`value_not_supported`) and the flag names what is
   missing. It is not dropped because, on the two shipped drafts, 5 of the 20 printed values fail
   this check and 4 of those 5 are right or nearly right: their quotes were cut short. The check
   does not understand meaning: it misses a dropped "no", doses swapped within one line, and a
   true quote filed under the wrong section.
3. **Legibility downgrade.** Handwritten pages self-report `legibility: low`. A value supported
   only by a low-legibility span is kept but softened to `pending` (`low_confidence_source`) —
   readable enough to note, never confident enough to assert.
4. **Pending / missing honesty.** Awaited labs and absent notes are rendered explicitly as
   pending/missing with a flag, never back-filled with a plausible value. If a `pending` field
   does print a value, rules 1 and 2 apply to it too. Both sides of a `conflict` are checked
   against rule 2; an unsupported side is flagged and kept, so the conflict stays visible.

The agent's `emit_draft` is **gated**: if verification fails, the failure is injected back as an
observation and the loop re-plans. Even at the hard step cap, the finalizer strips anything
unverifiable, so a failed verification can never leak a confident clinical claim.

### Medication reconciliation (`reconcile_meds` + policy)
Admission vs discharge med lists are diffed (`added` / `stopped` / `continued`, normalized across
brand→generic and dosage-form prefixes). For any change, the agent is instructed to **first
search** the progress/course notes for a documented reason (`ask_open_question` → re-read); only
if none is found does it `flag_for_review` with reason `med_no_documented_reason`. "No reason"
is a *searched conclusion*, not the absence of a look.

### Conflicts
Finding a conflict is the agent's job. Its instructions tell it to check other notes before it
trusts a diagnosis or a date, and to record two different values as `status: conflict` with both
in `conflict_set`. The draft then prints both with their page quotes and asks the clinician to
resolve them. **The agent is told never to pick one.** No code compares pages on its own, so a
conflict the agent does not notice is not reported.

`provenance.build_conflict_field` compares values by rule (equal text, or numbers within 2%, count
as the same). It has tests, but the agent does not use it. It looks only at the first number of
each value, so it would treat 09.03.2026 and 09.04.2026, or two drugs of the same strength, as the
same and hide a real conflict. That has to be fixed before it is connected.

### Failure handling (`src/tools.py`, Hard req #8)
Every tool returns a `ToolResult { ok, data, error_kind, partial, attempts }` and never raises
uncaught. The wrapper retries, times out, and — critically — keeps **failed distinct from
empty**: an `ok` result with `[]` is a fact ("no known interactions"); a failed call is an open
question that is reported, never rendered as a clean field. `tests/test_tool_failure.py` forces
every tool to fail and asserts no section flips to a confident value. The `--chaos` flag injects
faults live for the demo.

A `reconcile_meds` **gate** also blocks `emit_draft` until admission/discharge meds have been
reconciled; if the agent tries to finish without it, the loop performs the reconciliation as a
backstop and flags unexplained changes (the system enforces the safety *step*; it never invents
clinical content). In the same way, if the agent never looked up drug interactions, the loop checks
the final discharge list and escalates what it finds.

### Control & observability (Hard reqs #9, #10)
Hard `MAX_STEPS` cap **plus** stall detection (a hash of the progress-bearing state; N no-delta
steps → graceful early finalize with a `stalled` flag). The JSONL trace (`src/trace.py`) records
`reasoning → action → inputs → expected_signal → result → next_decision` per step, plus gate
events (`verified`, `verification_failed`, `stalled`, `step_cap`, `forced_reconciliation`,
`forced_interaction_check`).

### Result on the provided patient (patient 2, 71-page scanned record)
A clean run produced a verified draft in 21 steps: **9 sourced / 1 pending / 2 missing / 1 flag.**
Every sourced field carries a verbatim citation that passed the quote-verification pass. The
`pending_results` field correctly shows the awaited urine culture; `admission_date` and
`discharge_date` are honestly marked **missing** (the agent did not fabricate a date). The
medication-reconciliation gate fired at emit time, surfacing a top-of-draft flag:
*"Medication changes between admission and discharge … with no documented reason found … reconcile
before finalizing."* See `outputs/patient2/draft.md` and `outputs/patient2/trace.jsonl`.

The shipped drafts were made before the value-against-quote check existed. On the same evidence it
would mark two of these nine sourced fields (`hospital_course`, `follow_up_instructions`) as
pending and flag them. The agent also never looked up interactions in either shipped run; the
backstop would now escalate one moderate interaction in this discharge list.

> **Note on the data:** the 71 pages span what appear to be multiple admissions / problem lists
> (acute gastroenteritis + UTI on the typed discharge pages; DKA and uncontrolled T2DM /
> pyelonephritis in later admission and consultation notes). This is exactly the kind of
> cross-note disagreement that should become a `conflict`. Surfacing every such conflict by rule,
> also from low-legibility handwriting, is still to do (see "with more time" below).

---

## Part 2 — Learning from doctor edits

**Mechanism: in-context learning from structured corrections (correction-memory injection).**
Justification: with O(10) examples there is no statistical power for DPO / a learned reward model
/ a contextual bandit — they would fit noise. Retrieval-augmented correction memory learns from a
handful of examples, and (decisively for a clinical setting) it is **auditable**: every stored
item is a short, human-readable, *fact-free* formatting rule, so we can guarantee it nudges
wording and never medicine.

- **Simulated reviewer** (`learning/simulated_reviewer.py`): a deterministic, hidden, rule-based
  stand-in "doctor" producing `(draft, edited)` pairs. **Hard constraint: it only reformats /
  rephrases / reorders / standardizes — it never adds, removes, or alters a clinical fact.** This
  is the bridge that keeps Part 2 from teaching the agent to fabricate.
- **Reward** (`learning/reward.py`): three metrics reported *together* so the loop can't be gamed
  — `section_match_rate` ↑, `mean_edit_distance` ↓, and the anti-gaming counter-metric
  `fact_retention` (a vaguer/shorter draft would lower edit distance but *drop facts*, which this
  catches by counting each case's facts in the draft).
- **Memory** (`learning/memory.py`): distills fact-free hints from edit deltas and injects the
  most frequent into future prompts. It knows three kinds of edit in advance: writing out an
  abbreviation, turning bullets into prose, and adding a closing line. Which of them the doctor
  makes, what each abbreviation stands for and how the line is worded come only from the edits.
  An expansion must contain the letters of its abbreviation in order, so a corrected diagnosis is
  not learned as another word for the old one.
- **Held-out eval** (`learning/eval_harness.py`): trains memory on three cases and reports every
  number on three others. The drafts are written by a small rule-based writer, not by GPT-4o, and
  the writer has only the learned hints.

### Result (held-out test set)

| | Section match rate ↑ | Mean edit distance ↓ | Fact retention |
|---|---|---|---|
| **Before (cold start)** | 0.07 | 0.60 | 8 |
| **After 1 example** | 0.80 | 0.07 | 8 |
| **After 2 examples** | **1.00** | **0.00** | **8** |
| **After 3 examples** | 1.00 | 0.00 | 8 |

![improvement curve](outputs/part2/curve.png)

Edit burden falls as corrections accumulate while **fact retention stays flat**, so the gain does
not come from vaguer drafts.

Read the 1.00 with care: every abbreviation in the three held-out cases also occurs in the first
two training cases. With one new abbreviation in each held-out case the score stops at 0.80,
because the writer cannot know a term no doctor has written out for it. This shows that the loop
repeats what it was shown, not that it generalizes. (An earlier version of this table reached 1.00
after one example. Its writer used the reviewer's own abbreviation list, so it could not miss.)

### Limitations (honest)
- **Cold start:** memory is empty on the first patient → no benefit until edits accumulate.
- **Convergence is fast and the curve is illustrative, not statistically significant** — N=1
  real patient, a small synthetic population manufactured to exercise the loop. The 4th hidden
  rule (whitespace normalization) is below our delta-detector, so it is never learned — a real
  example of incomplete signal recovery.
- **Fabrications are not measured here.** `scores.jsonl` has a `fabrication_failures` column that
  this offline run always writes as 0.
- **Metric gaming** is the central risk the brief warns about; we defend against it with the
  `fact_retention` counter-metric and by *constructing the agent's drafting so facts are
  invariant to formatting hints* — but in a full LLM-drafting loop this must be enforced by the
  Part-1 verifier on every learned draft, which is exactly why the safety core runs unchanged
  inside the learning loop.
- **Memory poisoning:** an irrelevant retrieved hint could hurt; mitigated here by frequency
  ranking, but a relevance/recency model would be better at scale.

---

## What I'd do with more time
- Run the live agent over multiple patients and report cross-patient trace variation (proves
  emergence with N>1 instead of the single contrived chaos case).
- Replace the regex hint-distiller with an LLM-based but **schema-constrained** corrector that
  still cannot emit clinical tokens, and add best-of-N draft selection ranked by the reward fn.
- A relevance-weighted correction memory (embeddings) instead of frequency counts.
- A rule-based conflict check between pages that understands dates, units and drug names (the
  current one is not safe to connect, see "Conflicts"), and an explicit lab-trend extractor.

## Repo layout
```
src/        config, schema, ingestion, provenance (safety core), tools, agent, policy,
            verification, summary, trace, cli, llm
learning/   simulated_reviewer, reward, memory, eval_harness
tests/      provenance · tool_failure · loop_cap · part2   (61 tests, no API key needed)
outputs/    per-patient draft.json / draft.md / trace.jsonl / cache  +  part2/curve.png
```

## Robustness demo (recorded in `outputs/patient2_chaos/`)
Running with `--chaos 0.6` (60% of tool attempts fault-injected) on the same patient: the agent
**recovered from 4 transient failures via retry** ("extract_page(p1) succeeded after 3 attempts")
and **handled 3 hard failures** (all retries exhausted) by reading other pages instead, and ended
with the same counts (9 sourced / 1 pending / 2 missing). The content is not the same, though:
`demographics` is missing, `allergies` holds a date, and `discharge_date` cites a line that does
not state the date. The value-against-quote check now flags the last one; the date under
`allergies` still passes, because its quote does contain it. See `trace.jsonl` events `tool_recovered` and the
`"ok": false` results the agent routed around.

## 3–5 minute video demo — suggested script
1. **(0:00) The data.** Show `patient 2 (1).pdf` — 71 scanned pages mixing typed, handwritten, and
   imaging. Run `python -m src.cli index …` → the page-index table. "No text layer; GPT-4o vision
   reads every page, cached."
2. **(0:45) Clean run.** `python -m src.cli run … --patient patient2`. Watch the live trace:
   extract → record → reconcile. Open `draft.md`: point at the **top-of-draft med-change flag**
   and at `admission_date`/`discharge_date` marked **missing** — "it refused to guess a date."
3. **(2:00) The guardrail.** Open `provenance.py` `quote_supported`; show `test_provenance.py`'s
   `test_fabricated_field_is_downgraded_to_missing` and
   `test_value_its_quote_does_not_state_is_flagged` passing — "the check is code, not a prompt."
4. **(2:45) Failure recovery.** Show `outputs/patient2_chaos/trace.jsonl`: `tool_recovered` after
   3 attempts, and a hard failure the agent routed around.
5. **(3:30) Part 2.** `python -m learning.eval_harness`; show `curve.png`: edit burden 0.60 → 0.00
   while **fact-retention stays flat at 8** — "the gain is real, not the agent getting vaguer."

## Notes
- Any LLM provider works; this uses OpenAI GPT-4o (vision for the scanned/handwritten pages).
- The API key is read only at the moment of a live call (`config.require_api_key`) — tests and
  cached runs need no key. The key and full page images are never logged.
- A clear from-scratch loop was chosen over LangGraph/CrewAI so every decision the agent makes is
  inspectable and justifiable.
