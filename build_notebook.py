import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Marking an AI-Welcomed Assessment: Requirements Consistency Checking

**Live demo notebook** — companion to the interview slides, using a 20-requirement excerpt
so the full pipeline (not just one prompt call) can run live, end to end, in a few minutes.

Every requirement in the excerpt below is copied verbatim from a real Software Requirements
Specification (RIT Co-op Evaluation System, 2014–2015 senior capstone) — curated because
these specific requirements are involved in genuine inconsistencies already found across
repeated independent LLM runs against the full ~100-requirement document, not invented for
this notebook.

**Structure, matching the interview's four-part split:**
1. Content already taught — requirements consistency, and why it has more than one failure mode
2. The assessment task — prompt-engineer a checker; students can only do this well with an LLM
3. A sample submission — one student's optimized prompt, run live
4. How it's marked — two live debates: result validity, then reproducibility & self-consistency
""")

md("""## Part 1 · Content Already Taught

A Software Requirements Specification (SRS) is **consistent** when no two requirements
contradict each other — one of the classic quality attributes taught in requirements
analysis and modelling (ISO/IEC/IEEE 29148). In practice it's not one failure mode, it's (at
least) four:

| Type | Failure mode | Example (real, from this excerpt) |
|---|---|---|
| (a) | Direct contradiction | Two requirements demand mutually exclusive behavior |
| (b) | Terminology drift | Same concept, different words — e.g. "accept/reject" vs. "Approved/Rejected" |
| (c) | Priority-vs-narrative conflict | Prose implies mandatory; formal priority says optional |
| (d) | Scope confusion | An "Out of Scope" item worded so it only looks contradictory |

Let's load the actual excerpt.""")

code("""from llm_utils import load_mini_srs_text, call_claude, call_gpt, parse_pairs, HERE

srs_text = load_mini_srs_text()
print(srs_text)""")

md("""## Part 2 · The Assessment Task

**Task given to students:** optimize a crude starter prompt until it reliably surfaces
genuine conflicts in a real SRS — then submit the prompt *and* the output it produced.

**Why this needs an LLM, not just a good student:**
- **Scale.** The full source document has ~100 requirements — around 5,000 possible pairs.
  No student checks that by hand in an assessment sitting.
- **Verification only by running it.** There is no way to know a prompt specification is
  good without testing it against the real document — you can't guess your way to a working
  prompt.

**The starter prompt every student gets:**
```
Check this document for consistency issues.
```
No role, no defined task, no output format, no constraints. Watch what that produces,
live, against the excerpt above.""")

code("""crude_prompt = "Check this document for consistency issues."

crude_output = call_claude(
    "You are given a full Software Requirements Specification document as context. "
    "Follow the user's instructions exactly.",
    f"ATTACHED SRS DOCUMENT:\\n{srs_text}\\n\\n{crude_prompt}",
    max_tokens=900,
)
print(crude_output)""")

md("""Unstructured, not checkable pair-by-pair, no verbatim quotes to verify against the
source. This is exactly the failure mode the optimized prompt is built to avoid.

## Part 3 · A Sample Submission

One student's optimized prompt — the same five-field specification method
(ROLE / INPUT / TASK / OUTPUT FORMAT / CONSTRAINTS) used throughout the research this
talk is drawn from.""")

code("""optimized_prompt = (HERE / "optimized_prompt.txt").read_text()
print(optimized_prompt)""")

code("""submission_text = call_claude(
    "You are given a full Software Requirements Specification document as context. "
    "Follow the user's instructions exactly.",
    f"ATTACHED SRS DOCUMENT:\\n{srs_text}\\n\\n{optimized_prompt}",
    max_tokens=2000,
)
print(submission_text)""")

md("""Structured, verbatim-quoted, typed by conflict category — this is what a real
submission looks like, generated live just now, not a pre-written example.

## Part 4 · How It's Marked

Three-part rubric:
- **A — Prompt Specification Quality**: checked against the five fields (not automated here — a
  human/rubric check)
- **B — Result Precision**: Debate 1, the full 3-round mechanism — both models independently
  verdict on each flagged pair (Round 1); if they disagree, each critiques the other's
  argument (Round 2) then reconsiders its own verdict (Round 3). A pair that still doesn't
  converge is escalated to a human, not auto-scored.
- **D — Reproducibility & Self-Consistency**: Debate 2 — the same prompt is re-run live
  several times; pairs that recur in a majority form a "stable set," compared against what
  was submitted

**Debate 1, live, per pair:**""")

code("""from mark_assessment import debate_pair_validity, weighted_score

pairs = parse_pairs(submission_text)
print(f"{len(pairs)} pairs parsed from the submission\\n")

debate1_results = []
for i, pair in enumerate(pairs, 1):
    print(f"[{i}/{len(pairs)}] {pair['id_a']} vs {pair['id_b']}...")
    r = debate_pair_validity(pair, srs_text)
    debate1_results.append(r)
    print(f"  -> {r['outcome']}")

confirmed = sum(1 for r in debate1_results if r["verdict"] == "CONFIRMED")
low_confidence = sum(1 for r in debate1_results if r["verdict"] == "LOW_CONFIDENCE")
not_confirmed = sum(1 for r in debate1_results if r["verdict"] == "NOT_CONFIRMED")
escalated = sum(1 for r in debate1_results if r["outcome"] == "DISAGREE")
precision = weighted_score(debate1_results)

print(f"\\nResult Precision (weighted, resolved only): {confirmed} confirmed + {low_confidence} "
      f"low-confidence (half credit) + {not_confirmed} not confirmed, out of "
      f"{len(debate1_results) - escalated} resolved = {precision:.0%}"
      if precision is not None else "no resolved pairs")
if escalated:
    print(f"{escalated} pair(s) escalated to teacher review (models never converged) - not scored")
for r in debate1_results:
    p = r["pair"]
    print(f"  [{r['outcome']}:{r['verdict']}] {p['id_a']} vs {p['id_b']} ({p['type']})")""")

md("""**Real transcripts, not mock-ups** — collapsed by default, click to expand. Showing the
**highest-scoring** debate (the pair both reviewers were most confident is genuine) and the
**lowest-scoring** one (rejected, or escalated because the reviewers never converged), so
both ends of the range are visible, not just a cherry-picked example. Each shows every round
that pair actually went through — just Round 1 if the reviewers agreed immediately, or all
three rounds if they didn't.""")

code("""import html as _html
from IPython.display import display, HTML
from mark_assessment import VERDICT_WEIGHT

def render_dialogue_detail(summary_label, sections, open_by_default=False):
    \"\"\"sections: list of (label, text) tuples. Renders a native <details> block -
    collapsed by default, works in a live kernel AND in a static nbconvert HTML export,
    no JavaScript required.\"\"\"
    body = "".join(
        f"<p><strong>{_html.escape(label)}:</strong><br>"
        f"{_html.escape(text).replace(chr(10), '<br>')}</p>"
        for label, text in sections
    )
    open_attr = " open" if open_by_default else ""
    display(HTML(
        f"<details{open_attr} style='margin:8px 0;padding:10px 14px;"
        f"border:1px solid #ddd;border-radius:8px;background:#fafafa;'>"
        f"<summary style='cursor:pointer;font-weight:bold;'>"
        f"{_html.escape(summary_label)}</summary>"
        f"<div style='margin-top:10px;'>{body}</div></details>"
    ))

def debate_sections(r):
    \"\"\"Builds (label, text) pairs for whichever rounds this pair actually went
    through - just Round 1 on an immediate AGREE, all three rounds otherwise.\"\"\"
    r1 = r["round1"]
    sections = [
        ("ROUND 1 - Claude's independent verdict", f"{r1['claude']['verdict']}: {r1['claude']['reasoning']}"),
        ("ROUND 1 - GPT's independent verdict", f"{r1['gpt']['verdict']}: {r1['gpt']['reasoning']}"),
    ]
    if "round2" in r:
        r2, r3 = r["round2"], r["round3"]
        sections += [
            ("ROUND 2 - Claude critiques GPT's verdict", r2["claude_critiques_gpt"]),
            ("ROUND 2 - GPT critiques Claude's verdict", r2["gpt_critiques_claude"]),
            ("ROUND 3 - Claude's revised verdict", f"{r3['claude_revised']['verdict']}: {r3['claude_revised']['reasoning']}"),
            ("ROUND 3 - GPT's revised verdict", f"{r3['gpt_revised']['verdict']}: {r3['gpt_revised']['reasoning']}"),
        ]
    return sections

ranked = sorted(debate1_results, key=lambda r: VERDICT_WEIGHT.get(r.get("verdict"), 0.0))
lowest, highest = ranked[0], ranked[-1]

for label, r in [("HIGHEST-scoring", highest), ("LOWEST-scoring", lowest)]:
    p = r["pair"]
    render_dialogue_detail(
        f"{label} debate: {p['id_a']} vs {p['id_b']} -> {r['outcome']}:{r['verdict']} (click to expand)",
        debate_sections(r),
    )""")

md("""**Debate 2, live — self-consistency across fresh re-runs of the same prompt:**""")

code("""from mark_assessment import debate_reproducibility, run_prompt_live_on_gpt, pair_key
from collections import defaultdict

N_LIVE_RUNS = 3
STABILITY_MAJORITY = 2

tally = defaultdict(list)
for i in range(1, N_LIVE_RUNS + 1):
    print(f"Live run {i}/{N_LIVE_RUNS}...")
    out = run_prompt_live_on_gpt(optimized_prompt, srs_text)
    for pr in parse_pairs(out):
        tally[pair_key(pr)].append(pr)

stable_set = []
for key, occ in tally.items():
    if len(occ) >= STABILITY_MAJORITY:
        rep = occ[0]
        stable_set.append({"id_a": rep["id_a"], "id_b": rep["id_b"], "frequency": len(occ),
                            "out_of": N_LIVE_RUNS, "quote_a": rep["quote_a"],
                            "quote_b": rep["quote_b"], "type": rep["type"]})

print(f"\\n{len(stable_set)} pairs recurred in >= {STABILITY_MAJORITY}/{N_LIVE_RUNS} independent runs:")
for s in stable_set:
    print(f"  [{s['frequency']}/{s['out_of']}] {s['id_a']} vs {s['id_b']}")

debate2_result = debate_reproducibility(submission_text, stable_set)
print(f"\\nReproducibility & Self-Consistency verdict: {debate2_result.get('verdict')}")
print(debate2_result.get("reasoning", ""))
if debate2_result.get("recommend_teacher_review"):
    print("\\n>> FLAGGED FOR TEACHER REVIEW (not an automatic penalty - the debate flags where to look, a human decides)")

render_dialogue_detail(
    f"Reproducibility debate transcript -> {debate2_result.get('verdict')} (click to expand)",
    [("ARGUMENT FOR MATCH (Claude)", debate2_result.get("for_match", "")),
     ("ARGUMENT AGAINST MATCH (GPT)", debate2_result.get("against_match", "")),
     ("JUDGE (Claude)", debate2_result.get("reasoning", ""))],
)""")

md("""## Summary

This ran the entire pipeline — submission generation, per-pair adversarial validation, and
self-consistency-based reproducibility checking — live, on a real (if excerpted) SRS,
across two independent model providers. Nothing above was pre-computed for this notebook.

Same mechanism as the fact-checking and debate engines from my own published research
(WWW2025, Deep16SCulture), pointed at requirements engineering instead of chemistry
protocols and biology culture recipes.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

with open("SRS_Consistency_Demo.ipynb", "w") as f:
    nbf.write(nb, f)
print("written")
