"""
Full live marking demo, run against the 20-requirement mini SRS instead of the full
100-requirement one - fast enough to run entirely live in the interview, not just the
crude-prompt flourish. Generates a fresh submission live (optimized prompt run against
the mini SRS), then runs Debate 1 (result validity) and Debate 2 (reproducibility +
self-consistency) exactly as mark_assessment.py does, just pointed at the smaller
document and with fewer self-consistency re-runs (3 instead of 5) to keep total time
in the range of a single demo beat.

Usage:
    python3 live_full_demo.py
"""

import sys
import time

from llm_utils import HERE, call_claude, load_mini_srs_text, parse_pairs
from mark_assessment import debate_pair_validity, debate_reproducibility, weighted_score, run_prompt_live_on_gpt, pair_key
from collections import defaultdict

SUBMITTED_PROMPT_FILE = HERE / "optimized_prompt.txt"
N_LIVE_RUNS = 3
STABILITY_MAJORITY = 2  # out of 3


def main():
    t_start = time.time()
    srs_text = load_mini_srs_text()
    prompt_text = SUBMITTED_PROMPT_FILE.read_text()

    print(f"[SRS: {len(srs_text)} chars, ~{len(srs_text)//4} tokens - the 20-requirement excerpt]\n", file=sys.stderr)

    t0 = time.time()
    print("Generating submission (optimized prompt vs. mini SRS)...", file=sys.stderr)
    results_text = call_claude(
        "You are given a full Software Requirements Specification document as context. Follow the user's instructions exactly.",
        f"ATTACHED SRS DOCUMENT:\n{srs_text}\n\n{prompt_text}",
        max_tokens=2000,
    )
    pairs = parse_pairs(results_text)
    print(f"  -> {len(pairs)} pairs flagged [{time.time()-t0:.1f}s]\n", file=sys.stderr)

    t0 = time.time()
    print("Debate 1 (full 3-round result validity) per pair...", file=sys.stderr)
    debate1_results = []
    for i, pair in enumerate(pairs, 1):
        print(f"  pair {i}/{len(pairs)}: {pair.get('id_a')} vs {pair.get('id_b')}", file=sys.stderr)
        r = debate_pair_validity(pair, srs_text)
        debate1_results.append(r)
        print(f"    -> {r['outcome']}", file=sys.stderr)
    print(f"  [{time.time()-t0:.1f}s]\n", file=sys.stderr)

    confirmed = sum(1 for r in debate1_results if r["verdict"] == "CONFIRMED")
    low_confidence = sum(1 for r in debate1_results if r["verdict"] == "LOW_CONFIDENCE")
    not_confirmed = sum(1 for r in debate1_results if r["verdict"] == "NOT_CONFIRMED")
    escalated = sum(1 for r in debate1_results if r["outcome"] == "DISAGREE")
    precision = weighted_score(debate1_results)

    t0 = time.time()
    print(f"Self-consistency: {N_LIVE_RUNS} live re-runs on GPT...", file=sys.stderr)
    tally = defaultdict(list)
    for i in range(1, N_LIVE_RUNS + 1):
        print(f"  live run {i}/{N_LIVE_RUNS}...", file=sys.stderr)
        out = run_prompt_live_on_gpt(prompt_text, srs_text)
        for p in parse_pairs(out):
            tally[pair_key(p)].append(p)
    stable_set = []
    for key, occ in tally.items():
        if len(occ) >= STABILITY_MAJORITY:
            rep = occ[0]
            stable_set.append({"id_a": rep["id_a"], "id_b": rep["id_b"], "frequency": len(occ), "out_of": N_LIVE_RUNS,
                                "quote_a": rep["quote_a"], "quote_b": rep["quote_b"], "type": rep["type"]})
    print(f"  -> {len(stable_set)} stable pairs [{time.time()-t0:.1f}s]\n", file=sys.stderr)

    t0 = time.time()
    print("Debate 2 (reproducibility + self-consistency)...", file=sys.stderr)
    debate2_result = debate_reproducibility(results_text, stable_set)
    print(f"  [{time.time()-t0:.1f}s]\n", file=sys.stderr)

    print("=" * 70)
    print(f"TOTAL WALL TIME: {time.time()-t_start:.1f}s")
    print("=" * 70)
    resolved = len(debate1_results) - escalated
    print(f"\nComponent B - Result Precision (weighted, resolved only): {confirmed} confirmed + {low_confidence} "
          f"low-confidence + {not_confirmed} not confirmed, out of {resolved} resolved = {precision:.0%}"
          if precision is not None else "no resolved pairs")
    if escalated:
        print(f"  {escalated} pair(s) escalated to teacher review (not scored)")
    for r in debate1_results:
        p = r["pair"]
        print(f"  [{r['outcome']}:{r['verdict']}] {p['id_a']} vs {p['id_b']} ({p['type']})")
    print(f"\nComponent D - Reproducibility: {debate2_result.get('verdict')}")
    print(f"  {debate2_result.get('reasoning', '')[:250]}")


if __name__ == "__main__":
    main()
