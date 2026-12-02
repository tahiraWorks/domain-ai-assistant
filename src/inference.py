import argparse
from transformers import AutoTokenizer, pipeline


def generate_response(model_id: str, instruction: str, max_new_tokens: int = 150) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    generator = pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer,
        device_map="auto",
    )
    prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
    result = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id,
    )
    full_text = result[0]["generated_text"]
    return full_text.split("### Response:\n", 1)[-1].strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on fine-tuned assistant")
    parser.add_argument("--model_id", type=str, default="./final_customer_support_model")
    parser.add_argument(
        "--prompt",
        type=str,
        default="How can I cancel my order before it ships?",
    )
    args = parser.parse_args()

    print("Prompt:", args.prompt)
    print("\nAssistant:", generate_response(args.model_id, args.prompt))
