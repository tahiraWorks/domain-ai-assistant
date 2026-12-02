import os
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "TahiraAbbas/qwen2.5-0.5b-customer-support-assistant"


def get_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if not token:
        try:
            token = st.secrets.get("HF_TOKEN")
        except Exception:
            token = None
    return token.strip() if isinstance(token, str) and token.strip() else None


HF_TOKEN = get_hf_token()

st.set_page_config(
    page_title="Customer Support AI Assistant",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Domain AI Customer Support Assistant")
st.caption(f"Powered by fine-tuned decoder-only model: `{MODEL_ID}`")


@st.cache_resource(show_spinner="Loading fine-tuned model from Hugging Face Hub...")
def load_model_and_tokenizer(model_id: str, token: str | None):
    kwargs = {"token": token} if token else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        **kwargs,
    )
    model.eval()
    return tokenizer, model


try:
    tokenizer, model = load_model_and_tokenizer(MODEL_ID, HF_TOKEN)
except Exception as e:
    st.error(f"Could not load `{MODEL_ID}` from Hugging Face Hub.")
    st.code(f"{type(e).__name__}: {e}")
    st.stop()


def generate_reply(instruction: str, max_new_tokens: int, temperature: float) -> str:
    prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return decoded.split("### Response:\n", 1)[-1].strip()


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
