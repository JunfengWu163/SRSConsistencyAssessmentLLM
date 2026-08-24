# Marking an AI-Welcomed Assessment: Requirements Consistency Checking

A worked example of setting and marking an assessment that students can only do well
with real LLM support — applied to a classic Software Requirements Specification (SRS)
quality attribute, **consistency** (ISO/IEC/IEEE 29148).

**The task:** given a real ~100-requirement SRS (a Rochester Institute of Technology
senior capstone project, publicly available), students optimize a crude starter prompt
into a well-specified one that reliably finds genuine inconsistencies between
requirements — then submit both the prompt and the output it produced.

**The marking mechanism:** two independent LLM providers (Claude and GPT), so neither
model marks its own homework:

- **Debate 1 (Result Precision):** the full 3-round debate mechanism — for every
  conflict pair a submission flags, both models independently verdict (Round 1). If
  they agree, it resolves immediately. If they disagree, each critiques the other's
  argument (Round 2, mutual flaw-finding), then each reconsiders its own verdict in
  light of that critique (Round 3, rebuttal). A case that still doesn't converge after
  revision is escalated to a human, not auto-scored.
- **Debate 2 (Reproducibility & Self-Consistency):** the submitted prompt is re-run live
  several times; pairs that recur in a majority of runs form a "stable set," which the
  submission is checked against.

An earlier, cheaper single-round design (fixed advocate/skeptic roles, one judge call,
no revision) was tested and compared against this one on the same real submission —
see `full_debate_comparison.json`. It turned out not to be a clean cost win: on that
run both mechanisms landed at the exact same call count, and the full mechanism was
only ~1.15x more expensive, not several times more — so this repository now runs the
more rigorous full version.

Everything in this repository is real, executed output — not mock-ups. Scores are
intentionally not clean numbers, because the marking mechanism is adversarial by
design: it holds even a well-specified prompt's claims to a genuine standard, rather
than rubber-stamping plausible-sounding output.

## Repository contents

| File | What it is |
|---|---|
| `RIT_CoopEvaluationSystem_SRS.pdf` | The real, full source SRS (~100 requirements) |
| `mini_srs.txt` | A 20-requirement excerpt, curated from real conflicts already found in the full document — small enough to run the whole pipeline live in a few minutes |
| `optimized_prompt.txt` | A sample well-specified student prompt (ROLE / INPUT / TASK / OUTPUT FORMAT / CONSTRAINTS) |
| `optimized_output.txt` | That prompt's real output against the full SRS — the sample submission |
| `crude_output.txt` | Real output from the unspecified starter prompt, `"Check this document for consistency issues."` — used as an offline fallback by `live_demo.py` |
| `llm_utils.py` | Shared LLM plumbing (Claude/GPT calls, SRS text extraction, JSON parsing) |
| `mark_assessment.py` | The full marking pipeline — Debate 1 + Debate 2, against the full SRS |
| `live_demo.py` | A ~15-20s live flourish: streams the crude prompt's output in real time, with a graceful offline fallback |
| `live_full_demo.py` | The full marking pipeline against the fast 20-requirement excerpt (~4 min end to end) |
| `build_notebook.py` | Generates `SRS_Consistency_Demo.ipynb` from scratch |
| `SRS_Consistency_Demo.ipynb` | The notebook demo, already executed — real saved output, no rerun needed to view it |
| `SRS_Consistency_Demo_results.html` | Standalone HTML export of the executed notebook — opens in any browser, no Jupyter required |
| `marking_report.json` | Example output from a real `mark_assessment.py` run |
| `full_debate_comparison.json` | Real head-to-head data: full 3-round mechanism vs. the earlier single-round design, same real pairs, same session — the basis for the design decision above |

## Setup

### 1. Python version

Requires **Python 3.10 or later** (the code uses `X \| None` union type hints).

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This installs the `anthropic` and `openai` SDKs, and `markitdown` — a CLI tool this
project shells out to for extracting text from the SRS PDF. Confirm it's on your `PATH`
after installing:

```bash
markitdown --version
```

To regenerate or re-execute the notebook, you'll also need Jupyter's notebook tooling
(not required just to view the already-executed `.ipynb` or the `.html` export):

```bash
pip install jupyter nbformat nbclient
```

### 3. Environment variables

Every script calls both providers, so both keys are required:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

Get an Anthropic key from [console.anthropic.com](https://console.anthropic.com/settings/keys)
and an OpenAI key from [platform.openai.com](https://platform.openai.com/api-keys). The
SDKs pick these up automatically from the environment — no code changes or config files
needed. Set them in your shell profile, or export them in the same terminal session
before running any script below.

The code pins specific models (`claude-sonnet-5` in Anthropic's Messages API,
`gpt-5.5` in OpenAI's Chat Completions API — see `llm_utils.py`). If either model is
retired or renamed by the time you run this, update `CLAUDE_MODEL` / `GPT_MODEL` in
`llm_utils.py`.

## Running it

All commands assume you're in this directory with both environment variables set.

**Fast, ~15-20 seconds** — streams the crude (unspecified) prompt's real output live:

```bash
python3 live_demo.py
```

**Fast-ish, ~4 minutes** — the full two-debate marking pipeline, but against the small
20-requirement excerpt instead of the full document:

```bash
python3 live_full_demo.py
```

**Slower, ~5 minutes, ~$3.10 in API costs (real, measured)** — the full marking
pipeline against the real ~100-requirement SRS, marking the sample submission in
`optimized_prompt.txt` / `optimized_output.txt`. Writes `marking_report.json`,
including the real cost of that specific run under `total_cost_usd`.

```bash
python3 mark_assessment.py
```

**Regenerate the notebook from scratch, then execute it for real:**

```bash
python3 build_notebook.py
jupyter nbconvert --to notebook --execute --inplace SRS_Consistency_Demo.ipynb
jupyter nbconvert --to html SRS_Consistency_Demo.ipynb --output SRS_Consistency_Demo_results.html
```

Note: `build_notebook.py` writes the notebook as a side effect of running the file
top to bottom (not gated behind `if __name__ == "__main__":`) — run it as a script,
don't import it, or it will silently overwrite `SRS_Consistency_Demo.ipynb` with a
fresh, unexecuted copy.

## Cost

Measured on a real run against the full SRS, full 3-round Debate 1 mechanism:
**$3.107 per marking pass** — Debate 1: 24 calls, $2.312; Debate 2: 13 calls, $0.794.
Real token usage, not an estimate (`llm_utils.get_usage_summary()` / `usage_cost()`,
printed at the end of every `mark_assessment.py` run and saved in `marking_report.json`
under `total_cost_usd`).

This is essentially unchanged from the earlier single-round design's ~$3.10 — on this
submission, 6 of 8 pairs resolved immediately at Round 1 (both models agreed without
needing to argue), so both mechanisms landed at the same 24-call total. The 20-requirement
excerpt cuts the per-call token cost substantially but not the call count, so it isn't
proportionally faster — worth knowing if you're estimating your own costs at scale.

Two pairs out of 8 never converged even after mutual critique and revision — those are
escalated to `recommend_teacher_review` and excluded from the weighted score entirely,
not auto-penalized or auto-passed. That's a real, load-bearing part of the design, not
an edge case: a genuinely unresolved disagreement between two independent reviewers is
exactly the kind of case that should reach a human, not get silently averaged away.

**Not yet implemented, worth doing before running this at real class size:** prompt
caching for the repeated SRS prefix (both providers support it), and offloading Round 1/
Round 2 (which don't decide the final outcome) to a smaller local or hosted model,
reserving frontier-model calls for Round 3, where a disagreement actually gets resolved.
