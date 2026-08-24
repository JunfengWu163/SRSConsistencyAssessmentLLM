"""
Marking pipeline for the SRS Consistency-Check Prompt assessment.

Two debates, using two independent providers so neither model marks its own homework:
  Debate 1 (Result Validity)     - for every conflict pair the student's submission flags,
                                    Claude argues it is a genuine, correctly-quoted conflict;
                                    GPT argues it is a false positive; a judge call resolves it
                                    against the actual SRS text.
  Debate 2 (Reproducibility +    - the submitted prompt is re-run live on GPT (OpenAI credits)
            Self-Consistency)      N_LIVE_RUNS times, not once. Pairs that show up in a
                                    majority of those independent runs form a "stable set" -
                                    what the prompt reliably finds, not what one lucky run
                                    happened to surface. Claude and GPT then debate whether the
                                    submitted results substantively overlap with that stable
                                    set.

This folds in what was originally a separate Component C (Coverage against a fixed
answer key): a real experiment showed cross-model consensus on exact conflict pairs is
essentially nonexistent (out of ~17 distinct candidate pairs across 5 Claude + 5 GPT
runs of the identical prompt, only 1 was found by both model families at all) - so
grading against any fixed list mostly measures which model a student happened to use,
not prompt quality. What IS stable is within-model self-consistency, which is what this
merged Debate 2 now checks instead.

Inputs required from the student: the optimized prompt text, and the results text it produced.
The SRS itself is read directly from the PDF placed alongside this script.

Cost note (measured on the real 8-pair example submission, current published pricing):
~$3.10/submission, ~$1.6 of it on GPT calls and ~$1.5 on Claude calls. The dominant cost
is resending the ~20K-token SRS on most of the ~34 calls per run, not the reasoning
itself - prompt caching (both providers support a repeated-prefix cache) is the
straightforward fix, not yet implemented here.

Future work: mix local and hosted models by task difficulty, not just by cost. Several
steps here don't need frontier judgment - parse_pairs (pure extraction into JSON) and
the "against" skeptic arguments in both debates are candidates for a small local model
(a distilled Llama/Qwen-class model, or a cheap hosted one), reserving frontier-model
calls for the final judge verdicts where the nuanced call actually happens. This is the
same "which step needs an LLM vs. plain code" question the General Rule of LLM
Programming already asks, just applied one level down to which TIER of model a given
step needs.

Usage:
    python3 mark_assessment.py
"""

import json
import sys
from collections import defaultdict

from llm_utils import HERE, call_claude, call_gpt, extract_json_block, extract_srs_text, parse_pairs

SUBMITTED_PROMPT_FILE = HERE / "optimized_prompt.txt"
SUBMITTED_RESULTS_FILE = HERE / "optimized_output.txt"
N_LIVE_RUNS = 5
STABILITY_MAJORITY = 3  # out of N_LIVE_RUNS


def debate_pair_validity(pair: dict, srs_text: str) -> dict:
    context = (
        f"SOURCE DOCUMENT (ground truth):\n{srs_text}\n\n"
        f"FLAGGED PAIR UNDER REVIEW:\n"
        f"{pair['id_a']}: \"{pair['quote_a']}\"\n"
        f"{pair['id_b']}: \"{pair['quote_b']}\"\n"
        f"Claimed conflict type: {pair['type']}\n"
        f"Student's explanation: {pair['explanation']}\n"
    )

    for_argument = call_claude(
        "You are a requirements-review advocate. Argue that the flagged pair IS a "
        "genuine, correctly-quoted inconsistency. Verify both quotes appear "
        "verbatim in the source document, then argue why they are logically "
        "inconsistent under the claimed type. Be specific, cite the source text. "
        "3-5 sentences.",
        context,
        max_tokens=500,
    )

    against_argument = call_gpt(
        "You are a skeptical requirements reviewer. Argue that the flagged pair is "
        "NOT a genuine inconsistency - look for misquotation, paraphrase drift from "
        "the source, or a case where the two requirements are merely thematically "
        "related rather than actually in conflict. Be specific, cite the source "
        "text. 3-5 sentences.",
        context,
        max_tokens=500,
    )

    judge_context = (
        context
        + f"\nADVOCATE ARGUMENT (for genuine conflict):\n{for_argument}\n"
        + f"\nSKEPTIC ARGUMENT (for false positive):\n{against_argument}\n"
    )
    verdict_raw = call_claude(
        "You are an impartial judge. Weigh both arguments against the source "
        "document text itself, not against rhetorical strength. Return ONLY JSON: "
        '{"verdict": "CONFIRMED"|"NOT_CONFIRMED"|"LOW_CONFIDENCE", "reasoning": str}. '
        "CONFIRMED = both quotes are verbatim and the conflict is real. "
        "NOT_CONFIRMED = misquoted, or not actually inconsistent. "
        "LOW_CONFIDENCE = quotes check out but the 'conflict' is debatable/thematic.",
        judge_context,
        max_tokens=800,
    )
    try:
        verdict = json.loads(extract_json_block(verdict_raw))
    except json.JSONDecodeError:
        verdict = {"verdict": "LOW_CONFIDENCE", "reasoning": "Judge output unparseable: " + verdict_raw}

    return {
        "pair": pair,
        "for_argument": for_argument,
        "against_argument": against_argument,
        **verdict,
    }


def run_prompt_live_on_gpt(prompt_text: str, srs_text: str) -> str:
    return call_gpt(
        "You are given a full Software Requirements Specification document as "
        "context. Follow the user's instructions exactly.",
        f"ATTACHED SRS DOCUMENT:\n{srs_text}\n\n{prompt_text}",
        max_tokens=6000,
    )


def pair_key(pair: dict) -> frozenset:
    return frozenset({pair["id_a"], pair["id_b"]})


def build_stable_set(prompt_text: str, srs_text: str) -> dict:
    """Runs the submitted prompt N_LIVE_RUNS times on GPT and keeps pairs that
    recur in a majority of runs - the self-consistency 'reliable core' of what
    this prompt actually finds, as opposed to any single run's luck."""
    runs = []
    for i in range(1, N_LIVE_RUNS + 1):
        print(f"  live run {i}/{N_LIVE_RUNS}...", file=sys.stderr)
        output_text = run_prompt_live_on_gpt(prompt_text, srs_text)
        pairs = parse_pairs(output_text)
        runs.append({"run": i, "raw_output": output_text, "pairs": pairs})

    tally = defaultdict(list)
    for run in runs:
        for pair in run["pairs"]:
            tally[pair_key(pair)].append(pair)

    stable = []
    for key, occurrences in tally.items():
        if len(occurrences) >= STABILITY_MAJORITY:
            rep = occurrences[0]
            stable.append({
                "id_a": rep["id_a"],
                "id_b": rep["id_b"],
                "frequency": len(occurrences),
                "out_of": N_LIVE_RUNS,
                "quote_a": rep["quote_a"],
                "quote_b": rep["quote_b"],
                "type": rep["type"],
            })
    stable.sort(key=lambda s: -s["frequency"])

    return {"runs": runs, "stable_set": stable}


def debate_reproducibility(submitted_text: str, stable_set: list[dict]) -> dict:
    stable_text = "\n".join(
        f"- {s['id_a']} vs {s['id_b']} ({s['frequency']}/{s['out_of']} independent live runs): "
        f'"{s["quote_a"]}" / "{s["quote_b"]}"'
        for s in stable_set
    ) or "(no pair recurred in a majority of live runs)"

    context = (
        f"SUBMITTED RESULTS (what the student turned in):\n{submitted_text}\n\n"
        f"STABLE SET (pairs that recurred in >= {STABILITY_MAJORITY}/{N_LIVE_RUNS} "
        f"independent fresh runs of the SAME submitted prompt - the reliable core of "
        f"what this prompt actually finds, not one lucky run):\n{stable_text}\n"
    )
    for_match = call_claude(
        "Argue that the submitted results substantively overlap with the stable set - "
        "i.e. the student's one submitted run is representative of what this prompt "
        "reliably finds, not a fluke. Cite specific overlapping pairs. 3-5 sentences.",
        context,
        max_tokens=500,
    )
    against_match = call_gpt(
        "Argue that the submitted results do NOT substantively overlap with the stable "
        "set - identify pairs in the stable set that the submission missed, or pairs the "
        "submission relied on that never recurred reliably, suggesting the submitted run "
        "was a one-off rather than representative. 3-5 sentences.",
        context,
        max_tokens=500,
    )
    judge_context = (
        context
        + f"\nARGUMENT FOR MATCH:\n{for_match}\n"
        + f"\nARGUMENT AGAINST MATCH:\n{against_match}\n"
    )
    verdict_raw = call_claude(
        "You are an impartial judge scoring reproducibility and self-consistency "
        "together. Return ONLY JSON: "
        '{"verdict": "MATCH"|"PARTIAL_MATCH"|"DIVERGENT", "reasoning": str, '
        '"recommend_teacher_review": bool}. '
        "MATCH = the submission is clearly representative of the stable set (most of "
        "what the student found is stable, most of what's stable was found). "
        "PARTIAL_MATCH = meaningful overlap but real gaps either direction. "
        "DIVERGENT = little to no overlap - the submission looks like a one-off, not a "
        "representative run of this prompt. Set recommend_teacher_review=true only for "
        "DIVERGENT - this flags for human review, it does not auto-penalize.",
        judge_context,
        max_tokens=800,
    )
    try:
        verdict = json.loads(extract_json_block(verdict_raw))
    except json.JSONDecodeError:
        verdict = {
            "verdict": "PARTIAL_MATCH",
            "reasoning": "Judge output unparseable: " + verdict_raw,
            "recommend_teacher_review": True,
        }
    return {"for_match": for_match, "against_match": against_match, **verdict}


# CONFIRMED counts in full; LOW_CONFIDENCE counts as a defensible catch worth half
# credit (a real, verbatim-quoted tension a human would still want flagged, even if
# reconcilable under a generous reading); NOT_CONFIRMED counts for nothing.
VERDICT_WEIGHT = {"CONFIRMED": 1.0, "LOW_CONFIDENCE": 0.5, "NOT_CONFIRMED": 0.0}


def weighted_score(debate1_results: list[dict]) -> float | None:
    if not debate1_results:
        return None
    total = sum(VERDICT_WEIGHT.get(r.get("verdict"), 0.0) for r in debate1_results)
    return total / len(debate1_results)


def main():
    print("Extracting SRS text...", file=sys.stderr)
    srs_text = extract_srs_text()

    prompt_text = SUBMITTED_PROMPT_FILE.read_text()
    results_text = SUBMITTED_RESULTS_FILE.read_text()

    print("Parsing submitted results into structured pairs...", file=sys.stderr)
    pairs = parse_pairs(results_text)
    print(f"  -> {len(pairs)} pairs parsed", file=sys.stderr)

    print("Running Debate 1 (result validity) per pair...", file=sys.stderr)
    debate1_results = []
    for i, pair in enumerate(pairs, 1):
        print(f"  pair {i}/{len(pairs)}: {pair.get('id_a')} vs {pair.get('id_b')}", file=sys.stderr)
        debate1_results.append(debate_pair_validity(pair, srs_text))

    confirmed = sum(1 for r in debate1_results if r["verdict"] == "CONFIRMED")
    low_confidence = sum(1 for r in debate1_results if r["verdict"] == "LOW_CONFIDENCE")
    not_confirmed = sum(1 for r in debate1_results if r["verdict"] == "NOT_CONFIRMED")
    precision = weighted_score(debate1_results)

    print(f"Building self-consistency stable set ({N_LIVE_RUNS} live GPT runs)...", file=sys.stderr)
    consistency = build_stable_set(prompt_text, srs_text)

    print("Running Debate 2 (reproducibility + self-consistency)...", file=sys.stderr)
    debate2_result = debate_reproducibility(results_text, consistency["stable_set"])

    report = {
        "component_B_result_precision": {
            "confirmed": confirmed,
            "low_confidence": low_confidence,
            "not_confirmed": not_confirmed,
            "total_flagged": len(debate1_results),
            "weighted_score": precision,
            "per_pair": debate1_results,
        },
        "component_D_reproducibility_and_consistency": {
            "n_live_runs": N_LIVE_RUNS,
            "stability_majority": STABILITY_MAJORITY,
            "stable_set": consistency["stable_set"],
            "live_runs_raw": consistency["runs"],
            **debate2_result,
        },
    }

    report_path = HERE / "marking_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nFull report written to {report_path}", file=sys.stderr)

    print("\n=== MARKING SUMMARY ===")
    if precision is not None:
        print(f"Component B - Result Precision (weighted): {confirmed} confirmed + "
              f"{low_confidence} low-confidence (half credit) + {not_confirmed} not confirmed, "
              f"out of {len(debate1_results)} = {precision:.0%}")
    else:
        print("Component B: no pairs flagged")
    for r in debate1_results:
        p = r["pair"]
        print(f"  [{r['verdict']}] {p['id_a']} vs {p['id_b']} ({p['type']}) - {r['reasoning'][:120]}")

    print(f"\nStable set from {N_LIVE_RUNS} live runs ({len(consistency['stable_set'])} pairs "
          f"recurred >= {STABILITY_MAJORITY}/{N_LIVE_RUNS} times):")
    for s in consistency["stable_set"]:
        print(f"  [{s['frequency']}/{s['out_of']}] {s['id_a']} vs {s['id_b']}")

    print(f"\nComponent D - Reproducibility + Self-Consistency: {debate2_result.get('verdict')}")
    print(f"  {debate2_result.get('reasoning', '')[:300]}")
    if debate2_result.get("recommend_teacher_review"):
        print("  >> FLAGGED FOR TEACHER REVIEW (not an automatic penalty)")


if __name__ == "__main__":
    main()
