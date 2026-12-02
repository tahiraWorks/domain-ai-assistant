# domain-ai-assistant
# Domain-Specific AI Assistant (Decoder-Only Transformer)

End-to-end pipeline for preparing instruction-response datasets, fine-tuning a decoder-only Causal Language Model (`Qwen/Qwen2.5-0.5B-Instruct`), and publishing to the Hugging Face Hub.

## Project Structure
- `src/prepare_data.py`: Loads, formats, splits, and tokenizes the Hugging Face dataset for Causal LM.
- `src/train.py`: Fine-tunes the decoder-only model using Hugging Face `Trainer` and pushes artifacts (including the Model Card) to the Hub.
- `src/inference.py`: Runs CLI inference from a local checkpoint or Hugging Face Hub model ID.
- `MODEL_CARD.md`: Hugging Face Model Card (`README.md` for your Hugging Face Hub model repository).

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Authenticate with Hugging Face:**
   ```bash
   hf auth login
   ```

3. **Prepare dataset (Task 1):**
   ```bash
   python src/prepare_data.py --output_dir ./prepared_cs_dataset --max_samples 3000
   ```

4. **Fine-tune & publish model (Task 2):**
   ```bash
   python src/train.py \
     --data_dir ./prepared_cs_dataset \
     --hub_repo_id YOUR_USERNAME/qwen2.5-0.5b-customer-support-assistant \
     --push_to_hub
   ```

5. **Run inference:**
   ```bash
   python src/inference.py --model_id YOUR_USERNAME/qwen2.5-0.5b-customer-support-assistant
   ```
