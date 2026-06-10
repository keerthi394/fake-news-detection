import streamlit as st
import torch
import re
from transformers import BertTokenizer, BertForSequenceClassification

# ===============================
# LOAD MODEL
# ===============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained("bert_model")
model = BertForSequenceClassification.from_pretrained("bert_model")
model.to(device)
model.eval()

# ===============================
# CLEAN TEXT
# ===============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    return text

# ===============================
# STREAMLIT UI
# ===============================

st.set_page_config(page_title="Fake News Detection (BERT)")
st.title("📰 Fake News Detection using BERT")
st.write("⚠️ Prediction is based on language patterns, not factual verification.")

news_input = st.text_area(
    "Enter a detailed news article",
    height=200,
    placeholder="Paste full news text here..."
)

if st.button("Predict"):

    if news_input is None or len(news_input.strip()) < 50:
        st.warning("⚠️ Please enter at least 50 characters.")
    else:
        cleaned = clean_text(news_input)

        inputs = tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=256
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)

        fake_prob = probs[0][0].item()
        real_prob = probs[0][1].item()

        if real_prob >= 0.75:
            st.success(f"✅ REAL NEWS\n\nConfidence: {real_prob*100:.2f}%")
        elif real_prob <= 0.25:
            st.error(f"❌ FAKE NEWS\n\nConfidence: {fake_prob*100:.2f}%")
        else:
            st.warning(
                f"⚠️ UNCERTAIN RESULT\n\nREAL: {real_prob*100:.2f}% | FAKE: {fake_prob*100:.2f}%"
            )
