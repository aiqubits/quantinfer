"""Independent pinned Qwen3 F32 references for causal prefill and cached decode."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--long-tokens", type=int, default=256)
    parser.add_argument("--decode-steps", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.long_tokens <= 4096 or not 1 <= args.decode_steps <= 16:
        parser.error("long-tokens must be 1..4096 and decode-steps must be 1..16")
    manifest = json.loads((Path(__file__).parents[2] / "model-zoo/manifests/qwen3-0.6b.json").read_text())
    for record in [*manifest["artifacts"], manifest["weights"]]:
        with (args.model_dir / record["path"]).open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == record["sha256"], record["path"]
    assert transformers.__version__ == "4.57.6"
    assert torch.__version__.split("+")[0] == "2.11.0"
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
    ).eval()
    inputs = [
        {"name": "english", "messages": [{"role": "user", "content": "What is 2 + 2? Reply with only the number."}]},
        {"name": "chinese_history", "messages": [
            {"role": "system", "content": "请简短回答。"},
            {"role": "user", "content": "苹果的英文是什么？"},
            {"role": "assistant", "content": "apple"},
            {"role": "user", "content": "请将这个英文单词大写。"},
        ]},
        {"name": "thinking", "enable_thinking": True, "messages": [
            {"role": "user", "content": "Compute 3 times 7."},
        ]},
        {"name": "long_prefill", "text": "The river flows past the quiet village.\n" * args.long_tokens},
    ]
    cases = []
    with torch.inference_mode():
        for case in inputs:
            if "messages" in case:
                prompt = tokenizer.apply_chat_template(
                    case["messages"], tokenize=True, add_generation_prompt=True,
                    enable_thinking=case.get("enable_thinking", False),
                )
            else:
                prompt = tokenizer.encode(case["text"], add_special_tokens=False)[:args.long_tokens]
                assert len(prompt) == args.long_tokens
            current, past, position = prompt, None, 0
            steps = []
            for _ in range(args.decode_steps + 1):
                end = position + len(current)
                result = model(
                    input_ids=torch.tensor([current]),
                    attention_mask=torch.ones((1, end), dtype=torch.long),
                    position_ids=torch.arange(position, end).unsqueeze(0),
                    past_key_values=past, use_cache=True, logits_to_keep=1,
                )
                logits = result.logits[0, -1]
                assert torch.isfinite(logits).all()
                next_token = logits.argmax().item()
                steps.append({"input_tokens": current, "logits": logits.tolist(), "next_token": next_token})
                past, position = result.past_key_values, end
                if next_token == tokenizer.eos_token_id:
                    break
                current = [next_token]
            cases.append({**case, "prompt_tokens": prompt, "steps": steps})
    print(json.dumps({
        "model_id": manifest["model_id"], "source_revision": manifest["source_revision"],
        "tokenizer_config_sha256": next(r["sha256"] for r in manifest["artifacts"] if r["path"] == "tokenizer_config.json"),
        "reference": {"transformers": transformers.__version__, "torch": torch.__version__,
                      "dtype": "float32", "attention": "eager", "threads": 1, "use_cache": True},
        "cases": cases,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
