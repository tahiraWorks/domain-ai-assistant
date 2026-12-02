import os
import ctranslate2
import streamlit as st
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL_ID = "TahiraAbbas/qwen2.5-0.5b-customer-support-assistant"
CT2_DIR = "/tmp/qwen_ct2_int8"

st.set_page_config(
    page_title="Customer Support AI Assistant",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Domain AI Customer Support Assistant")
st.caption(f"Powered by fine-tuned decoder-only model: `{MODEL_ID}`")


@st.cache_resource(show_spinner="Preparing fine-tuned model...")
def load_generator(model_id: str):
    local_hf_dir = snapshot_download(repo_id=model_id)
    tokenizer = AutoTokenizer.from_pretrained(local_hf_dir)

    if not os.path.exists(os.path.join(CT2_DIR, "model.bin")):
        converter = ctranslate2.converters.TransformersConverter(local_hf_dir)
        converter.convert(CT2_DIR, quantization="int8", force=True)

    generator = ctranslate2.Generator(CT2_DIR, device="cpu")
    return tokenizer, generator


try:
    tokenizer, generator = load_generator(MODEL_ID)
except Exception as e:
    st.error(f"Model initialization error: `{type(e).__name__}: {e}`")
    st.stop()


def generate_reply(instruction: str, max_new_tokens: int, temperature: float) -> str:
    prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
    tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

    results = generator.generate_batch(
        [tokens],
        max_length=max_new_tokens,
        sampling_temperature=temperature,
        sampling_topp=0.9,
        sampling_topk=40,
        include_prompt_in_result=False,
    )
    output_ids = tokenizer.convert_tokens_to_ids(results[0].sequences[0])
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()


with st.sidebar:
    st.header("Generation Settings")
    max_tokens = st.slider("Max New Tokens", min_value=50, max_value=250, value=140, step=10)
    temp = st.slider("Temperature", min_value=0.1, max_value=1.0, value=0.7, step=0.1)

    st.divider()
    st.subheader("Sample Queries")
    sample_queries = [
        "I was charged twice for my subscription. How do I get a refund?",
        "How can I cancel my order before it ships?",
        "I forgot my password and cannot log into my account.",
        "Where can I track my delivery status?",
    ]
    for q in sample_queries:
        if st.button(q, use_container_width=True):
            st.session_state["prefill_prompt"] = q

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your Customer Support AI Assistant. How can I help you today?",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Ask a customer support question...")
if "prefill_prompt" in st.session_state:
    user_prompt = st.session_state.pop("prefill_prompt")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            response = generate_reply(user_prompt, max_tokens, temp)
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
