import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def project_vocab_weights_(new_weight: torch.Tensor, old_weight: torch.Tensor) -> None:
    """Copy overlapping vocab rows and initialize the extra rows."""
    rows_to_copy = min(new_weight.shape[0], old_weight.shape[0])
    new_weight[:rows_to_copy].copy_(old_weight[:rows_to_copy])
    if new_weight.shape[0] > rows_to_copy:
        old_std = old_weight.std().item()
        if old_std <= 0:
            old_std = 0.02
        torch.nn.init.normal_(new_weight[rows_to_copy:], mean=0.0, std=old_std)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a DeepSeek model with GPT-OSS tokenizer and resized vocab.",
    )
    parser.add_argument(
        "--base-model",
        default="deepseek-ai/deepseek-coder-1.3b-base",
        help="Source model weights to load.",
    )
    parser.add_argument(
        "--target-tokenizer-model",
        default="openai/gpt-oss-20b",
        help="Tokenizer source model (defines target vocab/special tokens).",
    )
    parser.add_argument(
        "--prompt",
        default="#write a quick sort algorithm",
        help="Prompt text.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading base model: {args.base_model}")
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        dtype=dtype,
    ).to(device)

    print(f"Loading target tokenizer: {args.target_tokenizer_model}")
    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target_tokenizer_model,
        trust_remote_code=True,
    )
    new_vocab_size = len(target_tokenizer)
    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    print(f"Base vocab size: {old_vocab_size}")
    print(f"Target vocab size: {new_vocab_size}")

    # Preserve old input/output projection rows before resizing.
    with torch.no_grad():
        old_input_weight = model.get_input_embeddings().weight.detach().clone()
        old_lm_head = model.get_output_embeddings()
        old_lm_head_weight = None
        if old_lm_head is not None:
            old_lm_head_weight = old_lm_head.weight.detach().clone()

    # Resize token embeddings and LM head to the GPT-OSS tokenizer vocab.
    model.resize_token_embeddings(new_vocab_size)
    model.config.vocab_size = new_vocab_size

    # Align config special token ids with the target tokenizer.
    model.config.bos_token_id = target_tokenizer.bos_token_id
    model.config.eos_token_id = target_tokenizer.eos_token_id
    model.config.pad_token_id = target_tokenizer.pad_token_id
    model.generation_config.bos_token_id = target_tokenizer.bos_token_id
    model.generation_config.eos_token_id = target_tokenizer.eos_token_id
    model.generation_config.pad_token_id = target_tokenizer.pad_token_id

    with torch.no_grad():
        project_vocab_weights_(model.get_input_embeddings().weight, old_input_weight)

        new_lm_head = model.get_output_embeddings()
        if new_lm_head is not None and old_lm_head_weight is not None:
            project_vocab_weights_(new_lm_head.weight, old_lm_head_weight)

    print("Hybrid model ready (weights are intentionally mismatched to tokenizer).")

    inputs = target_tokenizer(args.prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=target_tokenizer.pad_token_id,
            eos_token_id=target_tokenizer.eos_token_id,
        )

    generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
    decoded = target_tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    print("\n=== Hybrid output ===")
    print(decoded.strip())

    with open("output_hybrid.txt", "w", encoding="utf-8") as f:
        f.write(decoded)
    print("\nSaved to output_hybrid.txt")
    print(f"Original tokenizer class: {base_tokenizer.__class__.__name__}")
    print(f"Target tokenizer class:   {target_tokenizer.__class__.__name__}")


if __name__ == "__main__":
    main()
