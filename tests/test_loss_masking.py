"""Unit tests for prompt-token loss masking (-100) and sliced lm_head cross-entropy.

Verifies:
  1. 100% of prompt tokens (including an injected canary string) have label == -100.
  2. 100% of assistant answer + EOS tokens have label != -100.
  3. Sliced lm_head cross-entropy matches full-sequence cross-entropy numerically and
     produces zero direct loss gradient on prompt/canary token positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss_masking import EOS_TOKEN_ID, build_aligned_sft_tokens, sliced_lm_head_cross_entropy


class _SimpleWordTokenizer:
    """Deterministic whitespace/char-level stub tokenizer for fast CPU unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for piece in text.split():
            if piece not in self._vocab:
                self._vocab[piece] = len(self._vocab) + 10
            ids.append(self._vocab[piece])
        return ids


def test_canary_prompt_masked_and_assistant_unmasked():
    tok = _SimpleWordTokenizer()
    canary = "CANARY_SECRET_DO_NOT_LEARN_998123"
    messages = [
        {"role": "system", "content": "System instructions."},
        {
            "role": "user",
            "content": f"[D.1] Archive document with {canary} inside.\n\n"
            "========== End of records ==========\n\n"
            'On which reading page does face F031 appear? Return "page".',
        },
        {"role": "assistant", "content": '{"page":"RP-3142"}'},
    ]
    ex = build_aligned_sft_tokens(messages, tok, eos_token_id=EOS_TOKEN_ID)
    input_ids = ex["input_ids"]
    labels = ex["labels"]
    p_len = ex["prompt_len"]
    a_len = ex["answer_len"]

    assert len(input_ids) == len(labels) == p_len + a_len
    assert a_len >= 2  # at least target JSON token(s) + EOS

    # 1. Every prompt token (including canary) must have label == -100
    assert all(lbl == -100 for lbl in labels[:p_len])
    canary_id = tok.encode(canary)[0]
    canary_positions = [i for i, tid in enumerate(input_ids) if tid == canary_id]
    assert len(canary_positions) == 1
    assert canary_positions[0] < p_len
    assert labels[canary_positions[0]] == -100

    # 2. Every assistant + EOS token must have label == input_id != -100
    assert all(lbl != -100 and lbl == tid for lbl, tid in zip(labels[p_len:], input_ids[p_len:]))
    assert labels[-1] == EOS_TOKEN_ID


def test_sliced_lm_head_matches_full_and_zero_prompt_loss_grad():
    torch.manual_seed(0)
    B, T, H, V = 1, 24, 16, 64
    prompt_len = 18

    hidden_a = torch.randn(B, T, H, requires_grad=True)
    hidden_b = hidden_a.detach().clone().requires_grad_(True)
    lm_head = nn.Linear(H, V, bias=False)

    # Labels: -100 on all 18 prompt tokens, valid IDs on last 6 assistant tokens
    labels = torch.full((B, T), -100, dtype=torch.long)
    labels[:, prompt_len:] = torch.randint(0, V, (B, T - prompt_len))

    loss_sliced = sliced_lm_head_cross_entropy(hidden_a, labels, lm_head)
    loss_sliced.backward()

    # Compare against full-sequence lm_head cross-entropy
    full_logits = lm_head(hidden_b[:, :-1, :]).float()
    loss_full = F.cross_entropy(full_logits.reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss_full.backward()

    assert torch.allclose(loss_sliced, loss_full, atol=1e-6)
    assert torch.allclose(hidden_a.grad, hidden_b.grad, atol=1e-6)

    # Hidden states strictly before (prompt_len - 1) do not predict any assistant token -> zero grad
    assert hidden_a.grad[:, : prompt_len - 1, :].abs().max().item() == 0.0
    # Final position (T - 1) predicts nothing -> zero grad
    assert hidden_a.grad[:, -1, :].abs().max().item() == 0.0
    # Positions [prompt_len - 1 : T - 1] predict assistant tokens -> non-zero grad
    assert hidden_a.grad[:, prompt_len - 1 : T - 1, :].abs().max().item() > 0.0
