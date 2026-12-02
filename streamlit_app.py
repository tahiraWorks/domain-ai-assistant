import os
import streamlit as st
from huggingface_hub import InferenceClient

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


@st.cache_resource
def get_client(token: str | None) -> InferenceClient:
    return InferenceClient(model=MODEL_ID, token=token)


client = get_client(HF_TOKEN)


def generate_reply(instruction: str, max_new_tokens: int, temperature: float) -> str:
    prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
    response_text = client.text_generation(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.9,
        do_sample=True,
        return_full_text=False,
    )
    return response_text.strip()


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
            try:
                response = generate_reply(user_prompt, max_tokens, temp)
            except Exception as e:
                response = (
                    f"⚠️ Inference error: `{type(e).__name__}: {e}`\n\n"
                    "Make sure your `HF_TOKEN` is added in **Manage app → Settings → Secrets** (`HF_TOKEN = \"hf_...\"`)."
                )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
