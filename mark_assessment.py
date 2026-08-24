"""
Marking pipeline for the SRS Consistency-Check Prompt assessment.

Two debates, using two independent providers so neither model marks its own homework:
  Debate 1 (Result Validity)     - the FULL 3-round debate mechanism, matching the
                                    published multi-LLM debate flowchart: both models
                                    independently verdict on each flagged pair (Round 1);
                                    if they disagree, each critiques the other's argument
                                    (Round 2) and then reconsiders its own verdict
                                    (Round 3). AGREE/CONVERGED resolve automatically;
                                    DISAGREE escalates to a human, unscored.
  Debate 2 (Reproducibility +    - the submitted prompt is re-run live on GPT (OpenAI
            Self-Consistency)      credits) N_LIVE_RUNS times, not once. Pairs that show
                                    up in a majority of those independent runs form a
                                    "stable set" - what the prompt reliably finds, not
                                    what one lucky run happened to surface. Claude and
                                    GPT then debate whether the submitted results
                                    substantively overlap with that stable set.

This folds in what was originally a separate Component C (Coverage against a fixed
answer key): a real experiment showed cross-model consensus on exact conflict pairs is
essentially nonexistent (out of ~17 distinct candidate pairs across 5 Claude + 5 GPT
runs of the identical prompt, only 1 was found by both model families at all) - so
grading against any fixed list mostly measures which model a student happened to use,
not prompt quality. What IS stable is within-model self-consistency, which is what this
merged Debate 2 now checks instead.

Debate 1 was originally a streamlined single-round advocate/skeptic/judge design
(each provider assigned a fixed, opposite stance, no cross-visibility, no revision) - a
real same-data comparison (full_debate_comparison.json) found it cost about the same as
the full 3-round mechanism on a real submission (both landed at 24 calls on 8 pairs;
full 3-round was 1.15x more expensive, not because of round count - both mechanisms
tied there - but because the full mechanism splits calls 50/50 between Claude and GPT
while the streamlined version happened to route only 1/3 of calls to GPT, the pricier
provider). Given the cost difference wasn't the large efficiency win it looked like on
paper, this now runs the full, more rigorous mechanism.

Inputs required from the student: the optimized prompt text, and the results text it produced.
The SRS itself is read directly from the PDF placed alongside this script.

Cost note (measured on a real 8-pair submission, current published pricing): see the
printed summary at the end of a run for this pipeline's actual cost, computed from real
token usage via llm_utils.get_usage_summary()/usage_cost() - not an estimate.

Future work: mix local and hosted models by task difficulty, not just by cost. Several
steps here don't need frontier judgment - parse_pairs (pure extraction into JSON) and
the Round 1/Round 2 calls that don't decide the final outcome are candidates for a
smaller local model, reserving frontier-model calls for Round 3 (the reconsideration
that actually resolves a disagreement). Also not yet implemented: prompt caching for
the repeated SRS prefix, which both providers support.

Usage:
    python3 mark_assessment.py
"""

import json
import sys
from collections import defaultdict

from llm_utils import (
    HERE,
    call_claude,
    call_gpt,
    extract_json_block,
    extract_srs_text,
    get_usage_summary,
    parse_pairs,
    reset_usage_log,
    usage_cost,
)

SUBMITTED_PROMPT_FILE = HERE / "optimized_prompt.txt"
SUBMITTED_RESULTS_FILE = HERE / "optimized_output.txt"
N_LIVE_RUNS = 5
STABILITY_MAJORITY = 3  # out of N_LIVE_RUNS

VERDICT_SCHEMA = (
    'Return ONLY JSON: {"verdict": "CONFIRMED"|"NOT_CONFIRMED"|"LOW_CONFIDENCE", "reasoning": str}. '
    "CONFIRMED = you are confident this is a genuine, verbatim-quoted inconsistency. "
    "NOT_CONFIRMED = you are confident it is not (misquoted, or not actually inconsistent). "
    "LOW_CONFIDENCE = you are not sure either way."
)


def _parse_verdict(raw: str, fallback_prefix: str) -> dict:
    try:
        return json.loads(extract_json_block(raw))
    except json.JSONDecodeError:
        return {"verdict": "LOW_CONFIDENCE", "reasoning": fallback_prefix + raw}


def pair_context(pair: dict, srs_text: str) -> str:
    return (
        f"SOURCE DOCUMENT (ground truth):\n{srs_text}\n\n"
        f"FLAGGED PAIR UNDER REVIEW:\n"
        f"{pair['id_a']}: \"{pair['quote_a']}\"\n"
        f"{pair['id_b']}: \"{pair['quote_b']}\"\n"
        f"Claimed conflict type: {pair['type']}\n"
        f"Student's explanation: {pair['explanation']}\n"
    )


def _round1_verdict(call_fn, ctx: str) -> dict:
    raw = call_fn(
        "You are an independent requirements reviewer. Read the flagged pair and the "
        "source document, and give YOUR OWN honest verdict on whether this is a "
        "genuine inconsistency - do not assume a side, do not try to argue either way, "
        "just judge it. " + VERDICT_SCHEMA,
        ctx,
        max_tokens=800,
    )
    return _parse_verdict(raw, "Round1 unparseable: ")


def _round2_critique(call_fn, ctx: str, opponent_verdict: dict) -> str:
    return call_fn(
        "You are reviewing another reviewer's verdict on the same flagged pair. Find "
        "flaws in their reasoning - misquotes, logical gaps, unsupported claims. Be "
        "specific and cite the source text. 3-5 sentences.",
        ctx + f"\n\nTHE OTHER REVIEWER'S VERDICT AND REASONING:\n"
              f"{opponent_verdict['verdict']}: {opponent_verdict['reasoning']}",
        max_tokens=800,
    )


def _round3_revise(call_fn, ctx: str, own_verdict: dict, critique_of_own_flaws: str) -> dict:
    raw = call_fn(
        "You gave an initial verdict on this flagged pair. Another reviewer has now "
        "critiqued your reasoning, finding potential flaws in it. Reconsider your "
        "verdict in light of that critique - you may keep it or change it. "
        + VERDICT_SCHEMA,
        ctx
        + f"\n\nYOUR INITIAL VERDICT: {own_verdict['verdict']}: {own_verdict['reasoning']}"
        + f"\n\nCRITIQUE OF YOUR REASONING:\n{critique_of_own_flaws}",
        max_tokens=800,
    )
    return _parse_verdict(raw, "Round3 unparseable: ")


def debate_pair_validity(pair: dict, srs_text: str) -> dict:
    """Full 3-round debate: verdict, then flaw-finding, then rebuttal. Both models
    independently verdict (Round 1); if they disagree, each critiques the other's
    argument (Round 2) and then reconsiders its own verdict in light of that critique
    (Round 3). AGREE (Round 1 match) and CONVERGED (Round 3 match) resolve to a real
    verdict; DISAGREE means the models never converged even after critique and
    revision - that's not auto-scored, it's flagged for a human, same principle as
    Debate 2's recommend_teacher_review."""
    ctx = pair_context(pair, srs_text)

    v1 = _round1_verdict(call_claude, ctx)
    v2 = _round1_verdict(call_gpt, ctx)

    both_sure = v1["verdict"] != "LOW_CONFIDENCE" and v2["verdict"] != "LOW_CONFIDENCE"
    if v1["verdict"] == v2["verdict"] and both_sure:
        return {
            "pair": pair, "outcome": "AGREE", "verdict": v1["verdict"],
            "reasoning": (
                f"Both reviewers independently reached {v1['verdict']} without disagreement. "
                f"Claude: {v1['reasoning']} | GPT: {v2['reasoning']}"
            ),
            "round1": {"claude": v1, "gpt": v2},
        }

    critique_of_v2_by_1 = _round2_critique(call_claude, ctx, v2)
    critique_of_v1_by_2 = _round2_critique(call_gpt, ctx, v1)
    v1_revised = _round3_revise(call_claude, ctx, v1, critique_of_v1_by_2)
    v2_revised = _round3_revise(call_gpt, ctx, v2, critique_of_v2_by_1)

    round2 = {"claude_critiques_gpt": critique_of_v2_by_1, "gpt_critiques_claude": critique_of_v1_by_2}
    round3 = {"claude_revised": v1_revised, "gpt_revised": v2_revised}

    if v1_revised["verdict"] == v2_revised["verdict"]:
        return {
            "pair": pair, "outcome": "CONVERGED", "verdict": v1_revised["verdict"],
            "reasoning": (
                f"Converged after mutual critique and revision. "
                f"Claude (revised): {v1_revised['reasoning']} | GPT (revised): {v2_revised['reasoning']}"
            ),
            "round1": {"claude": v1, "gpt": v2}, "round2": round2, "round3": round3,
        }
    return {
        "pair": pair, "outcome": "DISAGREE", "verdict": None,
        "reasoning": (
            f"Escalated - reviewers did not converge even after critique and revision. "
            f"Claude: {v1_revised['verdict']} ({v1_revised['reasoning']}) | "
            f"GPT: {v2_revised['verdict']} ({v2_revised['reasoning']})"
        ),
        "recommend_teacher_review": True,
        "round1": {"claude": v1, "gpt": v2}, "round2": round2, "round3": round3,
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
# reconcilable under a generous reading); NOT_CONFIRMED counts for nothing. DISAGREE
# (verdict=None) is excluded from the average entirely - it's escalated, not scored.
VERDICT_WEIGHT = {"CONFIRMED": 1.0, "LOW_CONFIDENCE": 0.5, "NOT_CONFIRMED": 0.0}


def weighted_score(debate1_results: list[dict]) -> float | None:
    resolved = [r for r in debate1_results if r.get("outcome") != "DISAGREE"]
    if not resolved:
        return None
    total = sum(VERDICT_WEIGHT.get(r.get("verdict"), 0.0) for r in resolved)
    return total / len(resolved)


def main():
    print("Extracting SRS text...", file=sys.stderr)
    srs_text = extract_srs_text()

    prompt_text = SUBMITTED_PROMPT_FILE.read_text()
    results_text = SUBMITTED_RESULTS_FILE.read_text()

    print("Parsing submitted results into structured pairs...", file=sys.stderr)
    pairs = parse_pairs(results_text)
    print(f"  -> {len(pairs)} pairs parsed", file=sys.stderr)

    reset_usage_log()

    print("Running Debate 1 (full 3-round result validity) per pair...", file=sys.stderr)
    debate1_results = []
    for i, pair in enumerate(pairs, 1):
        print(f"  pair {i}/{len(pairs)}: {pair.get('id_a')} vs {pair.get('id_b')}", file=sys.stderr)
        r = debate_pair_validity(pair, srs_text)
        debate1_results.append(r)
        print(f"    -> {r['outcome']}", file=sys.stderr)

    confirmed = sum(1 for r in debate1_results if r["verdict"] == "CONFIRMED")
    low_confidence = sum(1 for r in debate1_results if r["verdict"] == "LOW_CONFIDENCE")
    not_confirmed = sum(1 for r in debate1_results if r["verdict"] == "NOT_CONFIRMED")
    escalated = sum(1 for r in debate1_results if r["outcome"] == "DISAGREE")
    precision = weighted_score(debate1_results)
    debate1_usage = get_usage_summary()
    debate1_cost = usage_cost(debate1_usage)

    reset_usage_log()
    print(f"Building self-consistency stable set ({N_LIVE_RUNS} live GPT runs)...", file=sys.stderr)
    consistency = build_stable_set(prompt_text, srs_text)

    print("Running Debate 2 (reproducibility + self-consistency)...", file=sys.stderr)
    debate2_result = debate_reproducibility(results_text, consistency["stable_set"])
    debate2_usage = get_usage_summary()
    debate2_cost = usage_cost(debate2_usage)

    total_cost = debate1_cost["total_cost"] + debate2_cost["total_cost"]

    report = {
        "component_B_result_precision": {
            "confirmed": confirmed,
            "low_confidence": low_confidence,
            "not_confirmed": not_confirmed,
            "escalated_to_teacher": escalated,
            "total_flagged": len(debate1_results),
            "weighted_score": precision,
            "per_pair": debate1_results,
            "usage": debate1_usage,
            "cost": debate1_cost,
        },
        "component_D_reproducibility_and_consistency": {
            "n_live_runs": N_LIVE_RUNS,
            "stability_majority": STABILITY_MAJORITY,
            "stable_set": consistency["stable_set"],
            "live_runs_raw": consistency["runs"],
            "usage": debate2_usage,
            "cost": debate2_cost,
            **debate2_result,
        },
        "total_cost_usd": total_cost,
    }

    report_path = HERE / "marking_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nFull report written to {report_path}", file=sys.stderr)

    print("\n=== MARKING SUMMARY ===")
    if precision is not None:
        print(f"Component B - Result Precision (weighted, resolved cases only): {confirmed} confirmed + "
              f"{low_confidence} low-confidence (half credit) + {not_confirmed} not confirmed, "
              f"out of {len(debate1_results) - escalated} resolved = {precision:.0%}")
    else:
        print("Component B: no resolved pairs")
    if escalated:
        print(f"  {escalated} pair(s) escalated to teacher review (models never converged) - not scored")
    for r in debate1_results:
        p = r["pair"]
        print(f"  [{r['outcome']}:{r['verdict']}] {p['id_a']} vs {p['id_b']} ({p['type']})")

    print(f"\nStable set from {N_LIVE_RUNS} live runs ({len(consistency['stable_set'])} pairs "
          f"recurred >= {STABILITY_MAJORITY}/{N_LIVE_RUNS} times):")
    for s in consistency["stable_set"]:
        print(f"  [{s['frequency']}/{s['out_of']}] {s['id_a']} vs {s['id_b']}")

    print(f"\nComponent D - Reproducibility + Self-Consistency: {debate2_result.get('verdict')}")
    print(f"  {debate2_result.get('reasoning', '')[:300]}")
    if debate2_result.get("recommend_teacher_review"):
        print("  >> FLAGGED FOR TEACHER REVIEW (not an automatic penalty)")

    print(f"\n=== REAL COST (measured, this run) ===")
    print(f"Debate 1: {debate1_usage['n_calls']} calls, ${debate1_cost['total_cost']:.3f}")
    print(f"Debate 2: {debate2_usage['n_calls']} calls, ${debate2_cost['total_cost']:.3f}")
    print(f"TOTAL: ${total_cost:.3f} per submission")


if __name__ == "__main__":
    main()
