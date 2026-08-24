"""
Live-flourish demo for the interview: fires the CRUDE starter prompt against a real
LLM in front of the panel, streaming the response as it generates. Meant to run
during slide 4 ("The Assessment Task") - takes ~10-20 seconds, nothing else in the
10-minute segment is run live (see the design discussion: everything past this point
is pre-baked real evidence, because the full marking pipeline takes minutes).

Uses the same plain-text SRS representation (markitdown extraction) the rest of the
pipeline uses - not the raw PDF - specifically to keep this fast and low-risk: a PDF
attachment would process ~5x more tokens and materially raise the odds of this running
long or timing out live in front of the panel.

Fails gracefully: if the live call errors (network, rate limit, timeout - all real
risks in a room with unknown wifi), it falls back to a genuine cached real run
(crude_output.txt) rather than leaving the presenter with nothing on screen. The
fallback is not a simulation - it's the actual transcript from an earlier real run.

Usage:
    python3 live_demo.py           # live call (what you run in the actual interview)
    python3 live_demo.py --rehearse  # same, for practicing beforehand
"""

import sys
import time

from llm_utils import HERE, anthropic_client, CLAUDE_MODEL, extract_srs_text

CRUDE_PROMPT = "Check this document for consistency issues."
FALLBACK_FILE = HERE / "crude_output.txt"
MAX_TOKENS = 1100  # bounded so a live, somewhat rambly crude-prompt answer still
                    # finishes in a reasonable time on stage (~15-20s observed)


def run_live():
    print("Attaching the real 54-page RIT SRS (~100 requirements)...", file=sys.stderr)
    srs_text = extract_srs_text()
    print(f"Sending the crude prompt: \"{CRUDE_PROMPT}\"\n", file=sys.stderr)
    print("-" * 70)

    t0 = time.time()
    with anthropic_client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        thinking={"type": "disabled"},
        messages=[{
            "role": "user",
            "content": f"ATTACHED SRS DOCUMENT:\n{srs_text}\n\n{CRUDE_PROMPT}",
        }],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    elapsed = time.time() - t0
    print("\n" + "-" * 70)
    print(f"\n[{elapsed:.1f}s, live]", file=sys.stderr)


def run_fallback(reason: Exception):
    print(f"\n[Live call failed ({reason}) - showing a genuine earlier real run instead]\n", file=sys.stderr)
    print("-" * 70)
    print(FALLBACK_FILE.read_text())
    print("-" * 70)


if __name__ == "__main__":
    rehearse = "--rehearse" in sys.argv
    try:
        run_live()
    except Exception as e:
        if rehearse:
            # In rehearsal you want the real error surfaced so it can be fixed
            # before the interview, not silently papered over.
            raise
        run_fallback(e)
