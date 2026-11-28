import os
import streamlit as st
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

st.set_page_config(page_title="Brand Voice Studio", page_icon="✍️", layout="wide")
st.title("✍️ Brand Voice Studio")
st.caption("Research prototype — generated copy should be reviewed before publication.")

MODEL_DIR = os.environ.get("CONDITIONAL_MODEL_DIR", "./conditional_gpt2/best")
BASE_MODEL = "gpt2"
MAX_LENGTH = 192
MAX_VOICE_TOKENS = 96

class ConditionalGPT2(torch.nn.Module):
    def __init__(self, model_name, tokenizer):
        super().__init__()
        self.lm = GPT2LMHeadModel.from_pretrained(model_name)
        self.lm.resize_token_embeddings(len(tokenizer))
        self.lm.config.pad_token_id = tokenizer.pad_token_id
        hidden = self.lm.config.n_embd
        self.voice_projection = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden)
        )

    def _voice_prefix(self, voice_ids, voice_mask):
        embeds = self.lm.transformer.wte(voice_ids)
        mask = voice_mask.unsqueeze(-1).to(embeds.dtype)
        pooled = (embeds * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.voice_projection(pooled).unsqueeze(1)

    @torch.no_grad()
    def generate_copy(self, prompt, voice, max_new_tokens=80, temperature=0.8):
        device = next(self.parameters()).device
        p = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        v = tokenizer(voice, return_tensors="pt", truncation=True,
                      max_length=MAX_VOICE_TOKENS, padding="max_length").to(device)
        prefix = self._voice_prefix(v["input_ids"], v["attention_mask"])
        prompt_embeds = self.lm.transformer.wte(p["input_ids"])
        inputs_embeds = torch.cat([prefix, prompt_embeds], dim=1)
        prefix_mask = torch.ones((1, 1), device=device, dtype=p["attention_mask"].dtype)
        combined_mask = torch.cat([prefix_mask, p["attention_mask"]], dim=1)
        output = self.lm.generate(
            input_ids=p["input_ids"], inputs_embeds=inputs_embeds,
            attention_mask=combined_mask, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature, top_p=0.92,
            repetition_penalty=1.15, no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id
        )
        continuation = output[0, p["input_ids"].shape[1]:]
        return tokenizer.decode(continuation, skip_special_tokens=True).strip()

@st.cache_resource
def load_model(model_dir):
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"Model folder not found: {model_dir}. Extract conditional_gpt2_best.zip "
            "into ./conditional_gpt2/best."
        )
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.pad_token = tok.eos_token
    model = ConditionalGPT2(BASE_MODEL, tok)
    weights_path = os.path.join(model_dir, "pytorch_model.bin")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing model weights: {weights_path}")
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tok, model, device

with st.sidebar:
    st.header("Brand voice")
    brand_name = st.text_input("Brand name (optional)", "My Brand")
    category = st.selectbox("Brand category", [
        "Lifestyle", "Technology / SaaS", "Food & beverage", "Beauty & skincare",
        "Fashion", "Fitness & wellness", "Hospitality", "Other"
    ])
    tone = st.selectbox("Tone", [
        "Warm and conversational", "Playful and humorous", "Confident and direct",
        "Professional and precise", "Supportive and encouraging", "Bold and energetic"
    ])
    personality = st.text_input("Brand personality", "Friendly, clear and approachable")
    voice_summary = st.text_area(
        "Voice guidelines",
        "Use simple language, sound human, focus on customer benefits, avoid exaggerated claims."
    )
    avoid = st.text_area("Words or styles to avoid (optional)", "Avoid jargon and aggressive sales language.")

st.subheader("Campaign brief")
brief = st.text_area(
    "What are you promoting?",
    "A productivity app that helps freelancers organise projects, manage deadlines and save time.",
    height=120
)
col1, col2, col3 = st.columns(3)
with col1:
    channel = st.selectbox("Platform", ["Instagram", "LinkedIn", "Website", "Email", "Facebook", "X"])
with col2:
    format_type = st.selectbox("Copy format", ["Caption", "Headline", "Short advertisement", "Product description", "Call to action", "Email"])
with col3:
    length = st.selectbox("Length", ["Short (1–2 sentences)", "Medium (3–5 sentences)", "Long (one short paragraph)"])
variations = st.slider("Number of variations", 1, 4, 2)
temperature = st.slider("Creativity", 0.3, 1.2, 0.8, 0.1)

if st.button("Generate marketing copy", type="primary", use_container_width=True):
    if not brief.strip():
        st.error("Please enter a campaign brief.")
    else:
        voice_parts = [
            f"Brand: {brand_name}" if brand_name.strip() else "",
            f"Category: {category}",
            f"Tone: {tone}",
            f"Personality: {personality}",
            f"Voice guidelines: {voice_summary}",
            f"Avoid: {avoid}" if avoid.strip() else ""
        ]
        voice_text = " | ".join(x for x in voice_parts if x)
        prompt = (
            f"Write marketing copy. Campaign brief: {brief}. "
            f"Channel: {channel}. Format: {format_type}. Desired length: {length}. Copy:"
        )
        max_tokens = 45 if length.startswith("Short") else (80 if length.startswith("Medium") else 110)
        try:
            with st.spinner("Generating brand-voice-aligned copy..."):
                tokenizer, model, device = load_model(MODEL_DIR)
                outputs = []
                for i in range(variations):
                    outputs.append(model.generate_copy(
                        prompt, voice_text, max_new_tokens=max_tokens,
                        temperature=temperature
                    ))
            st.success("Generation complete")
            for i, output in enumerate(outputs, 1):
                with st.container(border=True):
                    st.markdown(f"**Variation {i}**")
                    st.write(output if output else "The model returned an empty completion. Try a different brief or longer length.")
                    st.download_button(
                        f"Download variation {i}",
                        data=output,
                        file_name=f"brand_copy_variation_{i}.txt",
                        mime="text/plain",
                        key=f"download_{i}"
                    )
        except Exception as e:
            st.error(f"Could not load or run the model: {e}")

st.divider()
st.caption("This is an experimental fine-tuned GPT-2 model. Outputs may be inaccurate, repetitive or inconsistent; human review is required.")
