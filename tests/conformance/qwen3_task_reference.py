"""Prepare pinned public cohorts and independent Qwen3 F32 likelihood references."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "tests/fixtures/qwen3-quality/protocol.json"


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch_data(directory, protocol):
    directory.mkdir(parents=True, exist_ok=True)
    for record in protocol["datasets"]:
        path = directory / record["file"]
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=directory) as stage:
                with urllib.request.urlopen(record["url"], timeout=120) as source:
                    shutil.copyfileobj(source, stage)
                stage.flush()
                if Path(stage.name).stat().st_size != record["bytes"] or digest(stage.name) != record["sha256"]:
                    raise ValueError(f"download hash/size mismatch: {record['file']}")
                shutil.copyfile(stage.name, path)
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"data hash/size mismatch: {record['file']}")


def split_perplexity(tokens, selection):
    count = selection["predicted_perplexity_tokens"]
    stride = selection["perplexity_stride"]
    window = selection["perplexity_window_tokens"]
    if (window != stride + 1 or stride != 128 or count not in (1024, 8192)
            or count % stride or len(tokens) != count + 1):
        raise ValueError("incomplete or incompatible perplexity cohort")
    return [tokens[offset:offset + window] for offset in range(0, count, stride)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=["standard", "extended"], default="standard")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory must be new; retain previous evidence")
    path = PROTOCOL if args.cohort == "standard" else PROTOCOL.with_name("protocol-extended.json")
    protocol = json.loads(path.read_text())
    protocol_sha256 = digest(path)
    fetch_data(args.data, protocol)
    manifest_path = ROOT / protocol["model_manifest"]
    manifest = json.loads(manifest_path.read_text())
    for record in [*manifest["artifacts"], manifest["weights"]]:
        if digest(args.model / record["path"]) != record["sha256"]:
            raise ValueError(f"model source hash mismatch: {record['path']}")

    import pyarrow
    import pyarrow.parquet as pq
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert pyarrow.__version__ == "22.0.0"
    assert torch.__version__.split("+")[0] == "2.11.0"
    assert transformers.__version__ == "4.57.6"
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    selection = protocol["selection"]
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    text = lambda name: "\n\n".join(pq.read_table(args.data / name)["text"].to_pylist())
    calibration = encode(text("wikitext-validation.parquet"))[:selection["calibration_validation_first_tokens"]]
    perplexity = encode(text("wikitext-test.parquet"))[:selection["wikitext_test_first_tokens"]]
    assert len(calibration) == 512
    windows = split_perplexity(perplexity, selection)
    questions = [json.loads(line) for line in (args.data / "piqa-valid.jsonl").read_text().splitlines()]
    labels = [int(line) for line in (args.data / "piqa-valid-labels.lst").read_text().splitlines()]
    assert len(questions) == len(labels) == 1838
    tasks = []
    for index in range(selection["piqa_samples"]):
        row = questions[index]
        context = selection["piqa_prompt"].format(goal=row["goal"])
        context_tokens = encode(context)
        choices = []
        for solution in (row["sol1"], row["sol2"]):
            continuation = selection["piqa_continuation"].format(solution=solution)
            tokens = encode(continuation)
            assert encode(context + continuation) == context_tokens + tokens, index
            assert 0 < len(tokens) and len(context_tokens) + len(tokens) <= selection["maximum_context"], index
            choices.append(tokens)
        tasks.append({"index": index, "context_tokens": context_tokens, "choices": choices, "label": labels[index]})

    args.output.mkdir(parents=True)
    calibration_path = args.output / "calibration-tokens.jsonl"
    calibration_path.write_text("".join(json.dumps({"tokens":calibration[i:i + 64]}) + "\n" for i in range(0, 512, 64)))
    prepared = {"schema_version": 1, "status": "prepared", "source_commit": os.environ.get("GITHUB_SHA"), "protocol": protocol,
                "protocol_sha256": protocol_sha256, "driver_sha256": digest(Path(__file__)),
                "model_manifest_sha256": digest(manifest_path), "source_revision": manifest["source_revision"],
                "reference": {"torch": torch.__version__, "transformers": transformers.__version__,
                              "pyarrow": pyarrow.__version__, "dtype":"float32", "attention":"eager", "device":"cpu", "threads":2},
                "calibration_sha256": digest(calibration_path), "perplexity_windows":windows, "tasks":tasks}
    # Freeze IDs independently of model-dependent scores and JSON formatting.
    for name, rows in (("calibration", calibration), ("perplexity", perplexity), ("piqa", tasks)):
        encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        prepared.setdefault("token_inputs_sha256", {})[name] = hashlib.sha256(encoded).hexdigest()
    output = args.output / "reference.json"
    def save():
        output.write_text(json.dumps(prepared, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    save()
    if args.prepare_only:
        return
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
        attn_implementation="eager", local_files_only=True).eval()

    def losses(tokens, start):
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([tokens[:-1]]), use_cache=False).logits[0, start - 1:]
            labels = torch.tensor(tokens[start:])
            nll = -torch.log_softmax(logits.to(torch.float64), dim=-1).gather(1, labels[:,None]).flatten()
            assert torch.isfinite(nll).all()
            return nll.tolist()

    prepared["perplexity_nll"] = [losses(window,1) for window in windows]
    for task in tasks:
        task["reference_nll"] = [losses(task["context_tokens"] + choice,len(task["context_tokens"])) for choice in task["choices"]]
        print(f"piqa_reference={task['index'] + 1}/{len(tasks)}", flush=True)
    # Independent expected bytes for every unquantized tensor in native QIF.
    norm_names = {"input_layernorm.weight":"attn_norm.weight", "post_attention_layernorm.weight":"ffn_norm.weight",
                  "self_attn.q_norm.weight":"attn_q_norm.weight", "self_attn.k_norm.weight":"attn_k_norm.weight"}
    hashes = {}
    for name, tensor in model.state_dict().items():
        if name == "model.embed_tokens.weight":
            target = "token_embd.weight"
        elif name == "lm_head.weight":
            target, tensor = "output.weight", tensor.T.contiguous()
        elif name == "model.norm.weight":
            target = "output_norm.weight"
        elif name.startswith("model.layers.") and ".".join(name.split(".")[3:]) in norm_names:
            target = "blk." + name.split(".")[2] + "." + norm_names[".".join(name.split(".")[3:])]
        else:
            continue
        hashes[target] = hashlib.sha256(tensor.detach().float().numpy().astype("<f4",copy=False).tobytes()).hexdigest()
    assert len(hashes) == 115
    prepared["source_nonprojection_sha256"] = hashes
    prepared["status"] = "reference_complete"
    save()
    print(f"independent_reference_complete={output}", flush=True)


if __name__ == "__main__":
    main()
