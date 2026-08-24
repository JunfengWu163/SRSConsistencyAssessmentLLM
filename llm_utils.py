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

# Lightweight, opt-in usage tracking: doesn't change call_claude/call_gpt's return
# type (still plain str, every existing call site keeps working), just accumulates
# token usage on the side so a script can bracket a block of calls with
# reset_usage_log()/get_usage_summary() to measure real cost of that block.
_usage_log = []


def reset_usage_log():
    _usage_log.clear()


def get_usage_summary() -> dict:
    def _sum(provider, field):
        return sum(u[field] for u in _usage_log if u["provider"] == provider)

    return {
        "n_calls": len(_usage_log),
        "claude_calls": sum(1 for u in _usage_log if u["provider"] == "claude"),
        "gpt_calls": sum(1 for u in _usage_log if u["provider"] == "openai"),
        "claude_input_tokens": _sum("claude", "input_tokens"),
        "claude_output_tokens": _sum("claude", "output_tokens"),
        "gpt_input_tokens": _sum("openai", "input_tokens"),
        "gpt_output_tokens": _sum("openai", "output_tokens"),
    }


# Pricing per 1M tokens, standard (non-intro) rate, as published when this was written.
CLAUDE_PRICE = {"input": 3.00, "output": 15.00}
GPT_PRICE = {"input": 5.00, "output": 30.00}


def usage_cost(summary: dict) -> dict:
    claude_cost = (
        summary["claude_input_tokens"] / 1_000_000 * CLAUDE_PRICE["input"]
        + summary["claude_output_tokens"] / 1_000_000 * CLAUDE_PRICE["output"]
    )
    gpt_cost = (
        summary["gpt_input_tokens"] / 1_000_000 * GPT_PRICE["input"]
        + summary["gpt_output_tokens"] / 1_000_000 * GPT_PRICE["output"]
    )
    return {"claude_cost": claude_cost, "gpt_cost": gpt_cost, "total_cost": claude_cost + gpt_cost}


def call_claude(system: str, user: str, max_tokens: int = 2000) -> str:
    resp = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        thinking={"type": "disabled"},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    _usage_log.append({
        "provider": "claude",
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
    })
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
    _usage_log.append({
        "provider": "openai",
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens,
    })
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
