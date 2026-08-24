"""Shared LLM plumbing for the SRS Consistency-Check marking pipeline."""

import json
import re
import subprocess
import sys
from pathlib import Path

from anthropic import Anthropic
from openai import OpenAI

HERE = Path(__file__).parent
SRS_PDF = HERE / "RIT_CoopEvaluationSystem_SRS.pdf"
MINI_SRS_FILE = HERE / "mini_srs.txt"

CLAUDE_MODEL = "claude-sonnet-5"
GPT_MODEL = "gpt-5.5"

anthropic_client = Anthropic()
openai_client = OpenAI()


def call_claude(system: str, user: str, max_tokens: int = 2000) -> str:
    resp = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        thinking={"type": "disabled"},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "\n".join(b.text for b in resp.content if b.type == "text")


def call_gpt(system: str, user: str, max_tokens: int = 2000) -> str:
    # reasoning_effort="low": on gpt-5.5, default reasoning depth on a hard/long-context
    # task (e.g. reviewing a 100+-page SRS) can consume the entire max_completion_tokens
    # budget on hidden reasoning tokens, leaving zero for the actual answer (finish_reason
    # "length", empty content). Capping effort avoids that failure mode for this pipeline's
    # extraction/argument tasks, none of which need deep reasoning.
    resp = openai_client.chat.completions.create(
        model=GPT_MODEL,
        max_completion_tokens=max_tokens,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length" and not choice.message.content:
        raise RuntimeError(
            f"GPT call truncated with empty content (reasoning ate the budget). "
            f"usage={resp.usage}. Increase max_tokens and retry."
        )
    return choice.message.content or ""


def extract_srs_text() -> str:
    out = subprocess.run(
        ["markitdown", str(SRS_PDF)], capture_output=True, text=True, check=True
    )
    return out.stdout


def load_mini_srs_text() -> str:
    """The ~20-requirement curated excerpt - real text, drawn from requirements
    already confirmed (via repeated independent runs) to be involved in genuine
    conflicts. Roughly 1/5 the token count of the full SRS, for a fast live demo."""
    return MINI_SRS_FILE.read_text()


def extract_json_block(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1)
    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if match:
        return match.group(1)
    return text


def parse_pairs(results_text: str) -> list[dict]:
    """Structure a free-form results submission into a flat list of flagged pairs.
    Works whether the submission is already well-structured (an optimized prompt's
    output) or a loose prose dump (a crude prompt's output) - this is itself the
    'LLM parses text into structure' move from Demo A, reused here for marking."""
    system = (
        "You extract flagged requirement-conflict claims from a student's SRS "
        "consistency-review output into strict JSON. Return ONLY a JSON array, "
        "no prose, no markdown fences. Each element: "
        '{"id_a": str, "id_b": str, "quote_a": str, "quote_b": str, '
        '"type": str, "explanation": str}. '
        "If the submission names a section instead of a requirement ID (e.g. "
        "'Section 2.3'), use that section label as the id, prefixed 'N/A-' "
        "(e.g. 'N/A-2.3'). If the submission is unstructured prose, do your best "
        "to recover discrete pairwise claims; if a claim doesn't clearly involve "
        "two identifiable requirements/sections, omit it rather than guessing."
    )
    raw = call_claude(system, results_text, max_tokens=3000)
    try:
        return json.loads(extract_json_block(raw))
    except json.JSONDecodeError:
        print("WARNING: could not parse pairs as JSON, raw model output was:\n", raw, file=sys.stderr)
        return []
