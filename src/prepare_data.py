import argparse
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Task 1: Dataset Selection and Preparation")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max_samples", type=int, default=3000)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--output_dir", type=str, default="./prepared_cs_dataset")
    args = parser.parse_args()

    print(f"Loading dataset: {args.dataset_name}")
    raw_dataset = load_dataset(args.dataset_name, split="train")

    if args.max_samples and args.max_samples < len(raw_dataset):
        raw_dataset = raw_dataset.shuffle(seed=42).select(range(args.max_samples))

    split_dataset = raw_dataset.train_test_split(test_size=0.1, seed=42)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_prompt(example):
        text = (
            f"### Instruction:\n{example['instruction'].strip()}\n\n"
            f"### Response:\n{example['response'].strip()}{tokenizer.eos_token}"
        )
        return {"formatted_text": text}

    formatted = split_dataset.map(format_prompt)

    def tokenize_for_clm(batch):
        tokenized = tokenizer(
            batch["formatted_text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )
        tokenized["labels"] = [
            [tok if tok != tokenizer.pad_token_id else -100 for tok in ids]
            for ids in tokenized["input_ids"]
        ]
        return tokenized

    tokenized_datasets = formatted.map(
        tokenize_for_clm,
        batched=True,
        remove_columns=formatted["train"].column_names,
    )

    tokenized_datasets.save_to_disk(args.output_dir)
    print(f"Saved prepared datasets to {args.output_dir}")


if __name__ == "__main__":
    main()
