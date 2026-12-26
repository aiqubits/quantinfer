"""Cross-interface checks with synthetic weights and an optional pinned Qwen3 BPE."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

from http_smoke import request, server

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
from quantinfer import Model, QuantInferError


def run(*args):
    return subprocess.check_output(args, text=True, timeout=90)


def build(binary, root, selected, official=None):
    vocab = 151936 if official else 4
    config = dict(model_type="qwen3", vocab_size=vocab, hidden_size=4,
                  intermediate_size=8, num_hidden_layers=1, num_attention_heads=2,
                  num_key_value_heads=1, max_position_embeddings=256,
                  tie_word_embeddings=False, eos_token_id=151645 if official else 1)
    (root / "config.json").write_text(json.dumps(config))
    options = []
    if official:
        tokenizer = official / "tokenizer.json"
        options = ["--tokenizer-config", official / "tokenizer_config.json"]
        generation = official / "generation_config.json"
    else:
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1, "c": 2, "ç": 3}, "merges": []}}))
        generation = root / "generation_config.json"
        generation.write_text('{"eos_token_id":[1,2]}')
    header, data = {}, bytearray()

    def add(key, shape, value):
        start = len(data)
        data.extend((array("f", [value]) * math.prod(shape)).tobytes())
        header[key + ".weight"] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    assert sys.byteorder == "little"
    add("model.embed_tokens", [vocab, 4], 1)
    add("model.norm", [4], 1)
    add("lm_head", [vocab, 4], 0)
    offset = header["lm_head.weight"]["data_offsets"][0] + 16 * selected
    struct.pack_into("<4f", data, offset, 1, 1, 1, 1)
    for key, shape in [
        ("input_layernorm", [4]), ("post_attention_layernorm", [4]),
        ("self_attn.q_proj", [4, 4]), ("self_attn.k_proj", [2, 4]),
        ("self_attn.v_proj", [2, 4]), ("self_attn.o_proj", [4, 4]),
        ("self_attn.q_norm", [2]), ("self_attn.k_norm", [2]),
        ("mlp.gate_proj", [8, 4]), ("mlp.up_proj", [8, 4]), ("mlp.down_proj", [4, 8]),
    ]:
        add("model.layers.0." + key, shape, 1 if len(shape) == 1 else 0.01)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    weights = root / "tiny.safetensors"
    weights.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    output = root / f"{selected}.qif"
    run(binary / "quantinfer-convert", "--config", root / "config.json", "--weights", weights,
        "--tokenizer", tokenizer, "--generation-config", generation, *options, "--output", output)
    verified = run(binary / "quantinfer-cli", "verify", "--input", output, "--json", "--model")
    assert json.loads(verified)["model_verified"]
    return output


def cli(binary, model, *options):
    text = run(binary / "quantinfer-cli", "generate", "--input", model, *options)
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def compare_interfaces(binary, root):
    for selected in [2, 3]:
        path = build(binary, root, selected)
        limit = 4 if selected == 2 else 1
        reason = "eos" if selected == 2 else "length"
        with Model(path, library=binary / "libquantinfer_c.so") as model:
            expected = model.generate_tokens([0], max_new_tokens=limit)
            assert expected == [selected]
            if selected == 3:
                try:
                    model.detokenize([3])
                except QuantInferError:
                    pass
                else:
                    raise AssertionError("strict UTF-8 decoding accepted a partial token")
                assert model.generate("a", max_new_tokens=1) == "�"
            for args in [("--tokens", "0"), ("--prompt", "a")]:
                result = cli(binary, path, *args, "--max-new-tokens", str(limit))
                assert json.loads(result["generated_tokens"]) == expected
                assert result["finish_reason"] == reason
                if selected == 3 and args[0] == "--prompt":
                    assert result["generated_text"] == "�"
            options = dict(max_new_tokens=12, temperature=5, top_k=4, top_p=0.99, seed=42)
            sampled = model.generate_tokens([0], eos_token_id=None, **options)
            assert len(set(sampled)) > 1 and len(sampled) == 12
            flags = [arg for k, v in options.items() for arg in ("--" + k.replace("_", "-"), str(v))]
            result = cli(binary, path, "--tokens", "0", "--ignore-eos", *flags)
            assert json.loads(result["generated_tokens"]) == sampled
        for kv in ["f32", "f16"]:
            with server(binary / "quantinfer-server", "--model", f"test={path}", "--kv-cache-dtype", kv,
                        "--max-batch-tokens", "2") as (base, _, _):
                for inputs in [{"tokens": [0]}, {"prompt": "a" * 6}]:
                    body = dict(model="test", max_new_tokens=limit, **inputs)
                    response = json.loads(request(base, "/v1/generate", body))
                    assert (response["tokens"], response["finish_reason"]) == (expected, reason)
                    if selected == 3:
                        assert response["text"] == "�"
                    stream = request(base, "/v1/generate", dict(body, stream=True))
                    events = [json.loads(s[5:]) for s in stream.splitlines() if s.startswith("data:")]
                    assert [event["token_id"] for event in events] == expected
                    assert events[-1]["finish_reason"] == reason
                body = dict(model="test", tokens=[0], ignore_eos=True, **options)
                assert json.loads(request(base, "/v1/generate", body))["tokens"] == sampled
    print("CLI, C/Python, HTTP and SSE passed with F32/F16 KV")


def compare_reference(binary, root, source):
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    assert tokenizers.__version__ == "0.22.1"
    manifest = json.loads((ROOT / "model-zoo/manifests/qwen3-0.6b.json").read_text())
    for item in manifest["artifacts"]:
        if item["path"] != "config.json":
            assert hashlib.sha256((source / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    ref = tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
    config = json.loads((source / "tokenizer_config.json").read_text())
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
    golden = json.loads((ROOT / "model-zoo/tokenizer/qwen3-0.6b-golden.json").read_text())
    rows = [x["text"] for x in golden["vectors"]] + [v.content for v in ref.get_added_tokens_decoder().values()]
    rows += ["Café", "Cafe\u0301", "    return x", "北京  上海", "def f(x):\n    return x + 1", "龘", "👩🏽‍💻汉字👋"]
    rng = random.Random(42)
    rows += ["".join(rng.choices(" aαb0\t\n\r\u2007\u2028\u0301 @☀️😃👊中文ก!", k=60)) for _ in range(500)]
    path = build(binary, root, 82912, source)
    with Model(path, library=binary / "libquantinfer_c.so") as model:
        for text in rows:
            ids = ref.encode(text, add_special_tokens=False).ids
            assert model.tokenize(text) == ids, repr(text)
            assert model.detokenize(ids) == ref.decode(ids), repr(text)
        for text in ["龘", "👩🏽‍💻汉字👋", "a😃b"]:
            ids = model.tokenize(text)
            for i in range(1, len(ids) + 1):
                assert model.detokenize(ids[:i], generated=True) == ref.decode(ids[:i])
        assert model.generate("a", max_new_tokens=1) == "�"
        print(f"{len(rows)} independent tokenizer vectors passed")
        frozen = json.loads((ROOT / "docs/architecture/evidence/qwen3-x86-2026-12/integration-2aea/gptq/calibrated/preparation.json").read_text())
        for split in ("calibration", "holdout"):
            fixture = ROOT / f"tests/fixtures/qwen3-calibration/{split}.jsonl"
            digest = hashlib.sha256()
            for line in fixture.read_text().splitlines():
                entry = json.loads(line)
                text = template.render(messages=entry["messages"], enable_thinking=entry.get("enable_thinking", False),
                                       add_generation_prompt=True)
                ids = ref.encode(text, add_special_tokens=False).ids
                assert model.tokenize(text) == ids
                digest.update((json.dumps({"tokens": ids}, separators=(",", ":")) + "\n").encode())
            assert digest.hexdigest() == frozen[split]["tokens_sha256"], split
            print(split, digest.hexdigest())
    stopped = build(binary, root, 151643, source)
    with Model(stopped, library=binary / "libquantinfer_c.so") as model:
        assert model.generate_tokens([0], max_new_tokens=3) == [151643]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("target/debug"))
    parser.add_argument("--qwen3", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        compare_interfaces(args.bin.resolve(), Path(folder))
        if args.qwen3:
            compare_reference(args.bin.resolve(), Path(folder), args.qwen3)
