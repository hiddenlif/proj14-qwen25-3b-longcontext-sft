"""Prompt-token loss masking and sliced-logit cross-entropy for 16 GB long-context QLoRA SFT.

By running only the transformer backbone and slicing shifted hidden states to positions where
`shift_labels != -100` (typically 8-40 assistant tokens) before calling `lm_head`, the logit
tensor shrinks from ~11.3 GB ([1, 18566, 151936] FP32) to ~25 MB.
"""
from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn.functional as F

from src.prompts import SYSTEM_RETRIEVAL, append_blank_template, serialize_chat

EOS_TOKEN_ID = 151645  # <|im_end|>


def infer_task_from_target(target_json_str: str) -> str:
    obj = json.loads(target_json_str)
    keys = set(obj.keys())
    if keys == {"page"}:
        return "navigation"
    if keys == {"value"}:
        return "direct"
    if keys == {"face"}:
        return "reverse"
    if keys == {"page", "face", "value", "signer"}:
        return "evidence"
    if keys == {"status"}:
        return "missing" if obj["status"] == "not_found" else "ambiguous"
    if keys == {"governing_revision", "clause", "flags"}:
        return "decision"
    raise ValueError(f"Unknown target schema: {keys}")


def build_aligned_sft_tokens(
    raw_messages: list[dict[str, str]],
    tokenizer: Any,
    eos_token_id: int = EOS_TOKEN_ID,
) -> dict[str, Any]:
    """Format a 3-turn [system, user, assistant] example with the exact Step 1 template
    and construct (input_ids, labels) with -100 on 100% of prompt tokens.
    """
    assert len(raw_messages) == 3
    assert [m["role"] for m in raw_messages] == ["system", "user", "assistant"]
    target_text = raw_messages[2]["content"].strip()
    task = infer_task_from_target(target_text)

    aligned_user = append_blank_template(raw_messages[1]["content"], task)
    prompt_str = serialize_chat(
        [
            {"role": "system", "content": SYSTEM_RETRIEVAL},
            {"role": "user", "content": aligned_user},
        ]
    )

    # Support both `tokenizers.Tokenizer` (returns Encoding with `.ids`) and HF PreTrainedTokenizer
    def _encode(text: str) -> list[int]:
        out = tokenizer.encode(text, add_special_tokens=False)
        return list(out.ids) if hasattr(out, "ids") else list(out)

    prompt_ids = _encode(prompt_str)
    answer_ids = _encode(target_text) + [eos_token_id]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids

    return {
        "task": task,
        "prompt_len": len(prompt_ids),
        "answer_len": len(answer_ids),
        "input_ids": input_ids,
        "labels": labels,
    }


def sliced_lm_head_cross_entropy(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: torch.nn.Module,
) -> torch.Tensor:
    """Compute next-token cross-entropy ONLY on positions where `shift_labels != -100`.

    Args:
        hidden_states: [B, T, H] output of the transformer backbone (after final RMSNorm).
        labels: [B, T] token IDs with -100 on all prompt/ignored positions.
        lm_head: linear projection H -> V.
    """
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        raise ValueError("No valid (non -100) target tokens found in labels")

    active_hidden = shift_hidden[valid_mask]  # [N_active, H]
    active_labels = shift_labels[valid_mask]  # [N_active]
    active_logits = lm_head(active_hidden).float()  # [N_active, V] in FP32
    return F.cross_entropy(active_logits, active_labels, reduction="mean")
