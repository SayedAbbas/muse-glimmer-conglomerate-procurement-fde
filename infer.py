"""Run procurement test prompts against base or QLoRA adapter on a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from score import read_jsonl

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    parser.add_argument("--adapter", type=Path, help="Final Axolotl PEFT adapter directory; omit for base")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Muse Glimmer 30B inference requires a configured GPU")
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.bfloat16,
                                     bnb_4bit_quant_storage=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
                quantization_config=quantization, dtype=torch.bfloat16, device_map="auto").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter)).eval()

    rows = read_jsonl(args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            prompt = row["messages"][:-1]  # gold assistant turn is never sent to the model
            inputs = tokenizer.apply_chat_template(prompt, tokenize=True,
                        add_generation_prompt=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                result = model.generate(inputs, max_new_tokens=180, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(result[0][inputs.shape[1]:], skip_special_tokens=True)
            handle.write(json.dumps({"index": index, "raw": answer}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
