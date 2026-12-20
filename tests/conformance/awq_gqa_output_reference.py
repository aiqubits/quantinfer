"""Independent full-attention check of frozen GQA V/O channel scaling."""
import hashlib
import json
import math
from pathlib import Path

import torch
from awq_reference import quantize


def attention(x, q, k, v, o, heads, kv_heads, width):
    rows = len(x)
    query = (x @ q).reshape(rows, heads, width)
    key = (x @ k).reshape(rows, kv_heads, width)
    value = (x @ v).reshape(rows, kv_heads, width)
    query *= torch.rsqrt(query.square().mean(-1, keepdim=True) + 1e-6)
    key *= torch.rsqrt(key.square().mean(-1, keepdim=True) + 1e-6)
    frequency = 1000000. ** (-torch.arange(0, width, 2).float() / width)
    angle = torch.arange(rows)[:, None] * frequency[None, :]
    cosine, sine = angle.cos()[:, None, :], angle.sin()[:, None, :]

    def rope(values):
        first, second = values.chunk(2, -1)
        return torch.cat((first * cosine - second * sine,
                          second * cosine + first * sine), -1)

    query = rope(query)
    key = rope(key).repeat_interleave(heads // kv_heads, 1)
    value = value.repeat_interleave(heads // kv_heads, 1)
    scores = torch.einsum('thd,shd->hts', query, key) / math.sqrt(width)
    scores.masked_fill_(torch.ones(rows, rows, dtype=torch.bool).triu(1), -float('inf'))
    hidden = torch.einsum('hts,shd->thd', scores.softmax(-1), value).reshape(rows, heads * width)
    return hidden @ o, hidden


def main():
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parents[1] / 'fixtures/awq-gqa-output-scales'
    meta = json.loads((folder / 'counterexample.json').read_text())
    raw = (folder / 'counterexample.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta['fixture_sha256']
    values = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    tensors, offset = [], 0
    for rows, columns in meta['shapes']:
        count = rows * columns
        tensors.append(values[offset:offset + count].clone().reshape(rows, columns))
        offset += count
    assert offset == len(values)
    x, q, k, v, o = tensors
    heads, kv_heads, width = meta['head_count'], meta['kv_head_count'], meta['head_dim']
    repeat = heads // kv_heads

    def run(*weights):
        return attention(x, *weights, heads, kv_heads, width)

    def decoded(weight):
        codes, scales = quantize(weight, 4, 32, refined=True)
        return codes.float() * scales

    target, observed = run(q, k, v, o)
    means = observed.double().abs().reshape(len(x), kv_heads, repeat, width).mean((0, 2))
    losses, errors = [], []
    for index in range(40):
        scale = means.pow(index / 40).clamp_min(1e-4)
        scale = (scale / (scale.min() * scale.max()).sqrt()).float()
        repeated = scale[:, None, :].expand(kv_heads, repeat, width).reshape(heads * width)
        transformed_v = v / scale.reshape(1, kv_heads * width)
        transformed_o = o * repeated[:, None]
        floating, _ = run(q, k, transformed_v, transformed_o)
        actual, _ = run(decoded(q), decoded(k), decoded(transformed_v), decoded(transformed_o))
        errors.append(float((floating - target).abs().max()))
        losses.append(float((actual.double() - target.double()).square().mean()))
    assert all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-8)
               for a, b in zip(losses, meta['full_attention_losses'], strict=True))
    best = min(range(40), key=losses.__getitem__)
    assert best == meta['selected_index'] and losses[best] < losses[0] * .1
    assert max(errors) < 1e-5
    print(json.dumps({'fixture_sha256': meta['fixture_sha256'], 'selected_index': best,
                      'no_scale_loss': losses[0], 'best_loss': losses[best],
                      'float_equivalence_maximum_error': max(errors),
                      'all40_losses_checked': True, 'synthetic_only': True}))


if __name__ == '__main__':
    main()
