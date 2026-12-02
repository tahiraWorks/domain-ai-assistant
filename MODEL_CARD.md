---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
datasets:
- bitext/Bitext-customer-support-llm-chatbot-training-dataset
tags:
- text-generation
- causal-lm
- customer-support
- fine-tuned
- transformers
pipeline_tag: text-generation
---

# Qwen2.5-0.5B Customer Support Assistant

## Model Description
This model is a fine-tuned version of [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) trained for **Causal Language Modeling (CLM)** on domain-specific customer support instruction-response pairs. It generates helpful, structured customer service responses to user inquiries such as order cancellations, refunds, billing issues, and account management.

## Intended Use
- **Primary Use:** Automated customer support assistant and draft response generation.
- **Out-of-Scope Use:** Medical, legal, or financial advisory tasks; high-stakes autonomous actions without human review.

## Training Data
- **Dataset:** [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- **Split:** 90% Training / 10% Validation
- **Prompt Template:**
  ```text
  ### Instruction:
  {instruction}

  ### Response:
  {response}<|im_end|>
  ```

## Training Procedure
- **Architecture:** Decoder-only Transformer (`AutoModelForCausalLM`)
- **Epochs:** 2
- **Effective Batch Size:** 16 (`per_device_train_batch_size=4`, `gradient_accumulation_steps=4`)
- **Learning Rate:** `2e-5` with linear warmup (`warmup_ratio=0.05`) and weight decay `0.01`
- **Max Sequence Length:** 256 tokens

## How to Use
```python
from transformers import AutoTokenizer, pipeline

model_id = "YOUR_USERNAME/qwen2.5-0.5b-customer-support-assistant"
tokenizer = AutoTokenizer.from_pretrained(model_id)
generator = pipeline("text-generation", model=model_id, tokenizer=tokenizer, device_map="auto")

prompt = "### Instruction:\nHow do I request a refund for a duplicate charge?\n\n### Response:\n"
output = generator(prompt, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9)
print(output[0]["generated_text"])
```

## Limitations & Bias
- Responses reflect patterns in the synthetic/curated Bitext customer support dataset and may occasionally hallucinate company-specific policies (e.g., exact return windows or phone numbers) if not grounded with RAG or system rules.
