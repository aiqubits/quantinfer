#!/usr/bin/env python3
"""Independently reproduce the nonlinear AWQ clipping counterexample.

Requires the pinned Torch 2.11.0 CPU reference environment. The fixture uses
only synthetic calibration inputs, never real-model holdouts.
"""
import hashlib
import json
import struct
from pathlib import Path

import torch
from awq_reference import quantize


def decoded(weight):
    codes, scales = quantize(weight, 4, 32, refined=True)
    return codes.float() * scales


def clipped(weight, inputs):
    parts = []
    for group, observations in zip(weight.split(32), inputs.split(32, dim=1), strict=True):
        peak = group.abs().amax(dim=0)
        reference = observations.double() @ group.double()
        candidates, errors = [], []
        for step in range(10):
            bound = peak * (torch.tensor(1.) - torch.tensor(step, dtype=torch.float32) / 20)
            candidate = group.clamp(-bound, bound)
            candidates.append(candidate)
            errors.append(((observations.double() @ decoded(candidate).double() - reference) ** 2).mean(dim=0))
        best = torch.stack(errors).argmin(dim=0)
        parts.append(torch.stack(candidates).permute(2, 0, 1)[torch.arange(weight.shape[1]), best].T)
    candidate = torch.cat(parts)
    reference = inputs @ weight
    before = float(((inputs @ decoded(weight) - reference) ** 2).mean())
    after = float(((inputs @ decoded(candidate) - reference) ** 2).mean())
    assert after < before
    return candidate, [before, after]


def ffn(inputs, gate, up, down):
    return (torch.nn.functional.silu(inputs @ gate) * (inputs @ up)) @ down


def main():
    torch.set_num_threads(1)
    directory = Path(__file__).resolve().parents[1] / "fixtures/awq-block-clipping"
    expected = json.loads((directory / "counterexample.json").read_text())
    raw = (directory / "counterexample.f32").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected["sha256"]
    # Torch's normal RNG produces different bytes with scalar and AVX2 CPU
    # dispatch. The fixture freezes inputs, independently of evaluator ISA.
    values = struct.unpack(f"<{len(raw) // 4}f", raw)
    tensors, offset = [], 0
    for rows, columns in expected["shapes"]:
        count = rows * columns
        tensors.append(torch.tensor(values[offset:offset + count]).reshape(rows, columns))
        offset += count
    assert offset == len(values)
    inputs, gate, up, down = tensors
    downstream = torch.nn.functional.silu(inputs @ gate) * (inputs @ up)
    candidates, projection_losses = [], []
    for weight, observed in ((gate, inputs), (up, inputs), (down, downstream)):
        candidate, losses = clipped(weight, observed)
        candidates.append(candidate)
        projection_losses.append(losses)
    reference = ffn(inputs, gate, up, down)
    before = float(((ffn(inputs, *map(decoded, (gate, up, down))) - reference) ** 2).mean())
    after = float(((ffn(inputs, *map(decoded, candidates)) - reference) ** 2).mean())
    assert after > before * 1.01
    assert abs(before - expected["ffn_loss_before"]) < 1e-8
    assert abs(after - expected["ffn_loss_candidate"]) < 1e-8
    for actual, saved in zip(projection_losses, expected["projection_losses"], strict=True):
        assert all(abs(a - b) < 1e-8 for a, b in zip(actual, saved, strict=True))
    print(json.dumps({"projection_losses": projection_losses, "ffn_loss_before": before,
                      "ffn_loss_candidate": after, "block_clipping_accepted": False}))


if __name__ == "__main__":
    main()
