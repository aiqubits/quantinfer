#!/usr/bin/env python3
"""Check scale ranking with frozen synthetic inputs and packed companions."""
import hashlib
import json
import math
import struct
from pathlib import Path

import torch
from awq_reference import quantize


def decoded(weight):
    codes, scales = quantize(weight, 4, 32, refined=True)
    return codes.float() * scales


def ffn(x, gate, up, down):
    return (torch.nn.functional.silu(x @ gate) * (x @ up)) @ down


def main():
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parents[1] / 'fixtures/awq-scale-objective'
    expected = json.loads((folder / 'counterexample.json').read_text())
    raw = (folder / 'counterexample.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected['fixture_sha256']
    values = struct.unpack(f'<{len(raw)//4}f', raw)
    tensors, offset = [], 0
    for rows, columns in expected['shapes']:
        count = rows * columns
        tensors.append(torch.tensor(values[offset:offset+count]).reshape(rows, columns))
        offset += count
    assert offset == len(values)
    x, gate, up, down = tensors
    reference, packed_down = ffn(x, gate, up, down), decoded(down)
    means = x.double().abs().mean(0)
    floating, packed = [], []
    for index in range(40):
        scales = means.pow(index/40).clamp_min(1e-4)
        scales = (scales/(scales.min()*scales.max()).sqrt()).float()
        g, u = [decoded(w*scales[:, None])/scales[:, None] for w in (gate, up)]
        floating.append(float((ffn(x, g, u, down).double()-reference.double()).square().mean()))
        packed.append(float((ffn(x, g, u, packed_down).double()-reference.double()).square().mean()))
    old = min(range(40), key=floating.__getitem__)
    best = min(range(40), key=packed.__getitem__)
    assert old == expected['selected_with_floating_down']
    assert best == expected['selected_with_packed_down']
    for actual, frozen in [(floating, expected['floating_down_losses']), (packed, expected['packed_down_losses'])]:
        assert all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7) for a, b in zip(actual, frozen, strict=True))
    assert packed[old] > packed[best]*1.02
    print(json.dumps({'fixture_sha256': expected['fixture_sha256'], 'old_ratio': old/40,
                      'packed_ratio': best/40, 'actual_old_loss': packed[old],
                      'actual_best_loss': packed[best], 'synthetic_only': True}))


if __name__ == '__main__':
    main()
