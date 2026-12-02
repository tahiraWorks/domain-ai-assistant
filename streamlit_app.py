import json
import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL_ID = "TahiraAbbas/qwen2.5-0.5b-customer-support-assistant"

st.set_page_config(
    page_title="Customer Support AI Assistant",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Domain AI Customer Support Assistant")
st.caption(f"Powered by fine-tuned decoder-only model: `{MODEL_ID}`")


@st.cache_resource(show_spinner="Loading fine-tuned Qwen2.5-0.5B weights...")
def load_model(model_id: str):
    cfg_path = hf_hub_download(model_id, "config.json")
    tok_path = hf_hub_download(model_id, "tokenizer.json")
    weights_path = hf_hub_download(model_id, "model.safetensors")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer = Tokenizer.from_file(tok_path)

    weights = {}
    with safe_open(weights_path, framework="np", device="cpu") as f:
        for key in f.keys():
            tensor_slice = f.get_slice(key)
            if tensor_slice.get_dtype() == "BF16":
                shape = tensor_slice.get_shape()
                # Read raw uint16 bytes via safetensors header offset and convert BF16 -> FP16
                raw_u16 = np.frombuffer(
                    f.get_tensor(key) if False else _read_bf16_bytes(weights_path, key),
                    dtype=np.uint16,
                ).reshape(shape)
                f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32)
                weights[key] = f32.astype(np.float16)
            else:
                weights[key] = f.get_tensor(key).astype(np.float16)

    return cfg, tokenizer, weights


def _read_bf16_bytes(path: str, tensor_name: str) -> bytes:
    with open(path, "rb") as fp:
        header_len = int.from_bytes(fp.read(8), "little")
        header = json.loads(fp.read(header_len).decode("utf-8"))
        start, end = header[tensor_name]["data_offsets"]
        fp.seek(8 + header_len + start)
        return fp.read(end - start)


try:
    cfg, tokenizer, W = load_model(MODEL_ID)
except Exception as e:
    st.error(f"Model load error: `{type(e).__name__}: {e}`")
    st.stop()


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f32 ** 2, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(np.float32)).astype(x.dtype)


def silu(x: np.ndarray) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    return (x_f32 / (1.0 + np.exp(-np.clip(x_f32, -20.0, 20.0)))).astype(x.dtype)


def rope_rotate(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def generate_reply(instruction: str, max_new_tokens: int, temperature: float) -> str:
    prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n"
    input_ids = tokenizer.encode(prompt).ids

    hidden_size = cfg["hidden_size"]
    num_layers = cfg["num_hidden_layers"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = hidden_size // num_heads
    kv_groups = num_heads // num_kv_heads
    eps = cfg["rms_norm_eps"]
    rope_theta = cfg.get("rope_theta", 1000000.0)
    eos_id = cfg.get("eos_token_id", 151645)
    eos_set = set(eos_id) if isinstance(eos_id, list) else {eos_id, 151643, 151645}

    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))

    k_cache = [None] * num_layers
    v_cache = [None] * num_layers

    embed_w = W["model.embed_tokens.weight"]
    lm_head_w = W.get("lm_head.weight", embed_w)

    def forward_tokens(token_ids: list[int], start_pos: int) -> np.ndarray:
        seq_len = len(token_ids)
        h = embed_w[token_ids].astype(np.float32)

        positions = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)[:, None]
        freqs = positions * inv_freq[None, :]
        cos = np.cos(freqs)[None, :, :]
        sin = np.sin(freqs)[None, :, :]

        for layer in range(num_layers):
            p = f"model.layers.{layer}"
            norm_h = rms_norm(h, W[f"{p}.input_layernorm.weight"], eps)

            q = norm_h @ W[f"{p}.self_attn.q_proj.weight"].astype(np.float32).T + W[f"{p}.self_attn.q_proj.bias"].astype(np.float32)
            k = norm_h @ W[f"{p}.self_attn.k_proj.weight"].astype(np.float32).T + W[f"{p}.self_attn.k_proj.bias"].astype(np.float32)
            v = norm_h @ W[f"{p}.self_attn.v_proj.weight"].astype(np.float32).T + W[f"{p}.self_attn.v_proj.bias"].astype(np.float32)

            q = q.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, num_kv_heads, head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, num_kv_heads, head_dim).transpose(1, 0, 2)

            q = rope_rotate(q, cos, sin)
            k = rope_rotate(k, cos, sin)

            if k_cache[layer] is None:
                k_cache[layer] = k
                v_cache[layer] = v
            else:
                k_cache[layer] = np.concatenate([k_cache[layer], k], axis=1)
                v_cache[layer] = np.concatenate([v_cache[layer], v], axis=1)

            k_full = np.repeat(k_cache[layer], kv_groups, axis=0)
            v_full = np.repeat(v_cache[layer], kv_groups, axis=0)

            scores = (q @ k_full.transpose(0, 2, 1)) / np.sqrt(head_dim)
            if seq_len > 1:
                total_len = k_full.shape[1]
                mask = np.triu(np.full((seq_len, total_len), -1e9, dtype=np.float32), k=total_len - seq_len + 1)
                scores = scores + mask[None, :, :]

            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)

            attn_out = (probs @ v_full).transpose(1, 0, 2).reshape(seq_len, hidden_size)
            h = h + attn_out @ W[f"{p}.self_attn.o_proj.weight"].astype(np.float32).T

            norm_h2 = rms_norm(h, W[f"{p}.post_attention_layernorm.weight"], eps)
            gate = silu(norm_h2 @ W[f"{p}.mlp.gate_proj.weight"].astype(np.float32).T)
            up = norm_h2 @ W[f"{p}.mlp.up_proj.weight"].astype(np.float32).T
            h = h + (gate * up) @ W[f"{p}.mlp.down_proj.weight"].astype(np.float32).T

        last_h = rms_norm(h[-1:], W["model.norm.weight"], eps)
        logits = (last_h @ lm_head_w.astype(np.float32).T)[0]
        return logits

    logits = forward_tokens(input_ids, 0)
    cur_pos = len(input_ids)
    generated = []

    for _ in range(max_new_tokens):
        scaled = logits / max(temperature, 1e-4)
        scaled = scaled - np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        sorted_idx = np.argsort(probs)[::-1]
        cum_probs = np.cumsum(probs[sorted_idx])
        cutoff = int(np.searchsorted(cum_probs, 0.9)) + 1
        top_idx = sorted_idx[:cutoff]
        top_probs = probs[top_idx]
        top_probs /= np.sum(top_probs)

        next_id = int(np.random.choice(top_idx, p=top_probs))
        if next_id in eos_set:
            break
        generated.append(next_id)
        logits = forward_tokens([next_id], cur_pos)
        cur_pos += 1

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


with st.sidebar:
    st.header("Generation Settings")
    max_tokens = st.slider("Max New Tokens", min_value=30, max_value=160, value=80, step=10)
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
