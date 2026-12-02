import argparse
import os
import shutil
import torch
from datasets import load_from_disk
from huggingface_hub import HfApi, login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def main():
    parser = argparse.ArgumentParser(description="Task 2: Fine-Tune and Publish Decoder-Only Model")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./prepared_cs_dataset")
    parser.add_argument("--output_dir", type=str, default="./final_customer_support_model")
    parser.add_argument("--hub_repo_id", type=str, default=None)
    parser.add_argument("--model_card_path", type=str, default="./MODEL_CARD.md")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--push_to_hub", action="store_true")
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    datasets = load_from_disk(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir="./checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["test"],
        processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()

    model.config.use_cache = True
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if os.path.exists(args.model_card_path):
        shutil.copyfile(args.model_card_path, os.path.join(args.output_dir, "README.md"))

    print(f"Saved fine-tuned model to {args.output_dir}")

    if args.push_to_hub:
        if not args.hub_repo_id:
            raise ValueError("--hub_repo_id is required when --push_to_hub is set.")
        model.push_to_hub(args.hub_repo_id)
        tokenizer.push_to_hub(args.hub_repo_id)
        if os.path.exists(args.model_card_path):
            api = HfApi()
            api.upload_file(
                path_or_fileobj=args.model_card_path,
                path_in_repo="README.md",
                repo_id=args.hub_repo_id,
                repo_type="model",
            )
        print(f"Published model and Model Card to https://huggingface.co/{args.hub_repo_id}")


if __name__ == "__main__":
    main()
