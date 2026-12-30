"""Shared prompt formatting and ChatML serialization for train, dev, and test.

Guarantees exact prompt-template alignment across Step 1 (dev baseline),
Step 2 (352-example QLoRA SFT), and Step 3 (740-prompt frozen test).
"""
from __future__ import annotations

from src.scorer import blank_template

SYSTEM_RETRIEVAL = (
    "Use the complete records for this receipt. Locate the signed transfer register. "
    "Each printed reading page starts with its own RP code. The original leaf numbers and "
    "endorsements identify the source leaves. Use the RP code when the question asks for a "
    "reading page. The signature is the final field of each entry. Request, request code, "
    "ticket and request identifier refer to the same register field. Copy the requested values "
    "exactly. Return only one JSON object with the specified string fields, and no extra text "
    'or Markdown. If a requested item has no matching entry, return {"status":"not_found"}. '
    'If multiple entries match and no unique face exists, return {"status":"ambiguous"}.'
)

SYSTEM_DECISION = (
    "Act as the independent reviewer of one closed archive volume. Use only the complete records "
    "supplied. Determine which revision controlled custody, which profile applied, and which of "
    "the seven worksheet readings fall outside their limits at the cut-off. Return only a single "
    "<answer>...</answer> block containing one JSON object with exactly the fields "
    '"governing_revision" (string Rev NN), "clause" (numeric section string), and "flags" '
    '(array of flagged field names). Return "flags": [] when no fields are flagged. '
    "Do not add any note, explanation, or Markdown."
)


def append_blank_template(user_content: str, task: str) -> str:
    """Append the blank JSON template for `task` to a user prompt."""
    tmpl = blank_template(task)
    if task == "decision":
        return (
            user_content.rstrip()
            + '\n\nReturn "flags": [] when no fields are flagged.\n'
            + f"Blank template for the response:\n{tmpl}"
        )
    return user_content.rstrip() + f"\n\nBlank template for the response:\n{tmpl}"


def serialize_chat(messages: list[dict[str, str]]) -> str:
    """Serialize [system, user] messages into Qwen2.5 ChatML prompt ending at assistant turn."""
    assert [m["role"] for m in messages] == ["system", "user"]
    for m in messages:
        for tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
            assert tok not in m["content"], f"Special token {tok} found in message content"
    return (
        "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        + "<|im_start|>assistant\n"
    )
