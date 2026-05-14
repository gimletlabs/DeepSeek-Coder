import argparse
from typing import Iterable

from transformers import AutoTokenizer


#DEFAULT_DRAFTER_MODEL = "deepseek-ai/deepseek-coder-1.3b-base"
DEFAULT_DRAFTER_MODEL = "openai/gpt-oss-120b"
DEFAULT_TARGET_MODEL = "openai/gpt-oss-20b"


def load_tokenizer(model_id: str, trust_remote_code: bool):
    return AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )


def format_token_pairs(ids: list[int], tokens: list[str], limit: int = 12) -> str:
    pairs = [f"{i}:{repr(t)}" for i, t in zip(ids[:limit], tokens[:limit])]
    if len(ids) > limit:
        pairs.append("...")
    return ", ".join(pairs)


def print_tokenizer_summary(name: str, tokenizer) -> None:
    print(f"\n== {name} tokenizer summary ==")
    print(f"class: {tokenizer.__class__.__name__}")
    print(f"vocab size: {len(tokenizer)}")
    print(f"bos token/id: {repr(tokenizer.bos_token)} / {tokenizer.bos_token_id}")
    print(f"eos token/id: {repr(tokenizer.eos_token)} / {tokenizer.eos_token_id}")
    print(f"pad token/id: {repr(tokenizer.pad_token)} / {tokenizer.pad_token_id}")
    print(f"unk token/id: {repr(tokenizer.unk_token)} / {tokenizer.unk_token_id}")
    print(f"special tokens map: {tokenizer.special_tokens_map}")


def compare_samples(
    drafter_tokenizer,
    target_tokenizer,
    samples: Iterable[str],
    add_special_tokens: bool,
) -> None:
    mode = "with special tokens" if add_special_tokens else "without special tokens"
    print(f"\n== Sample comparison ({mode}) ==")

    for idx, sample in enumerate(samples, start=1):
        print(f"\nSample {idx}: {repr(sample)}")

        drafter_ids = drafter_tokenizer.encode(sample, add_special_tokens=add_special_tokens)
        target_ids = target_tokenizer.encode(sample, add_special_tokens=add_special_tokens)
        drafter_tokens = drafter_tokenizer.convert_ids_to_tokens(drafter_ids)
        target_tokens = target_tokenizer.convert_ids_to_tokens(target_ids)

        print(f"  drafter token count: {len(drafter_ids)}")
        print(f"  target  token count: {len(target_ids)}")
        print(f"  same length: {len(drafter_ids) == len(target_ids)}")
        print(f"  exact id match: {drafter_ids == target_ids}")

        print("  drafter ids/tokens:", format_token_pairs(drafter_ids, drafter_tokens))
        print("  target  ids/tokens:", format_token_pairs(target_ids, target_tokens))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare tokenizer behavior for drafter and target models.",
    )
    parser.add_argument("--drafter-model", default=DEFAULT_DRAFTER_MODEL)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trust_remote_code for both tokenizers.",
    )
    parser.add_argument(
        "--sample",
        action="append",
        dest="samples",
        help="Custom sample text. Repeat flag for multiple samples.",
    )

    args = parser.parse_args()

    samples = args.samples or [
        "#write a quick sort algorithm",
        "def hello_world():\n    print('Hello')",
        "C++: vector<int> nums = {5, 4, 3};",
    ]

    print("Loading tokenizers...")
    drafter_tokenizer = load_tokenizer(args.drafter_model, args.trust_remote_code)
    target_tokenizer = load_tokenizer(args.target_model, args.trust_remote_code)

    print_tokenizer_summary("drafter", drafter_tokenizer)
    print_tokenizer_summary("target", target_tokenizer)

    compare_samples(drafter_tokenizer, target_tokenizer, samples, add_special_tokens=False)
    compare_samples(drafter_tokenizer, target_tokenizer, samples, add_special_tokens=True)


if __name__ == "__main__":
    main()
