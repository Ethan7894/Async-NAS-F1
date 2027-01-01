"""Compile a tiny MoE block with the November NAS review compiler. See README.md."""
import argparse
import json
from pathlib import Path

from host import Tensor, bfloat16, float32, int32, make_kernel


def build(pk, slots=2, k=2):
    # One token per slot. This snapshot requires 128 experts and aligned widths.
    H, I, E = 128, 128, 128
    grid, block = (slots, 1, 1), (256, 1, 1)
    row_bytes = {}

    def tensor(name, shape, dtype=bfloat16):
        t = Tensor(shape, dtype)
        row_bytes[name] = t.stride()[0] * t.element_size()
        return pk.attach_input(t, name=name)

    # Inputs are already computed. Both slots read the same two weight banks.
    x = tensor("x", (slots, H))
    logits = tensor("logits", (slots, E))
    w13 = tensor("w13", (E, 2 * I, H))
    w2 = tensor("w2", (E, H, I))

    probs = tensor("probs", (slots, k), float32)
    ranks = tensor("ranks", (slots, E), int32)
    gate_up = tensor("gate_up", (slots, k, 2 * I))
    act = tensor("act", (slots, k, I))
    down = tensor("down", (slots, k, H))
    y = tensor("y", (slots, H))

    pk.moe_topk_row_layer(logits, probs, ranks, grid, block)
    pk.moe_slot_w13_layer(x, w13, ranks, gate_up, grid, block)
    pk.moe_silu_mul_layer(gate_up, act, grid, block)
    pk.moe_slot_w2_layer(act, w2, ranks, down, grid, block)
    pk.moe_weighted_sum_layer(down, probs, y, grid, block)
