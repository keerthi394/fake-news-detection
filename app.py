import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import streamlit as st
import pickle
import re
import json

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="centered"
)

# =====================================
# LOAD METRICS
# =====================================

with open("model/metrics.json", "r") as f:
    metrics = json.load(f)

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("📰 Fake News Detection AI")

st.sidebar.info("""
This AI system uses NLP and LSTM Deep Learning
to classify news articles as Real or Fake.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("Model Performance")

st.sidebar.metric(
    "Accuracy",
    f"{metrics['accuracy']*100:.2f}%"
)

st.sidebar.metric(
    "Precision",
    f"{metrics['precision']*100:.2f}%"
)

st.sidebar.metric(
    "Recall",
    f"{metrics['recall']*100:.2f}%"
)

st.sidebar.metric(
    "F1 Score",
    f"{metrics['f1_score']*100:.2f}%"
)

# =====================================
# LOAD MODEL & TOKENIZER
# =====================================

@st.cache_resource
def load_resources():

    model = load_model(
        "model/fake_news_lstm.h5"
    )

    with open(
        "tokenizer/tokenizer.pkl",
        "rb"
    ) as f:

        tokenizer = pickle.load(f)

    return model, tokenizer

model, tokenizer = load_resources()

# =====================================
# TEXT CLEANING
# =====================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z]",
        " ",
        text
    )

    return text

# =====================================
# MAIN TITLE
# =====================================

st.title("📰 Fake News Detection using AI")

st.write(
    "AI-powered fake news detection using NLP and LSTM Deep Learning."
)

# =====================================
# EXAMPLES
# =====================================

example = st.selectbox(
    "Choose Example Article",
    [
        "None",
        "Real News Example",
        "Fake News Example"
    ]
)

default_text = ""

if example == "Real News Example":

    default_text = """
Scientists have developed a new renewable energy technology that improves solar panel efficiency. Researchers claim that the innovation can significantly reduce energy costs and improve sustainability worldwide.
"""

elif example == "Fake News Example":

    default_text = """
Aliens secretly replaced world leaders and are controlling humanity through mind waves from outer space. Experts claim this conspiracy has been hidden for decades.
"""

# =====================================
# INPUT
# =====================================

news_input = st.text_area(
    "Enter News Article",
    value=default_text,
    height=250,
    placeholder="Paste a full news article here..."
)

# =====================================
# WORD COUNT
# =====================================

word_count = len(news_input.split())

st.write(f"📝 Word Count: {word_count}")

# =====================================
# KEYWORDS
# =====================================

sensational_keywords = [
    "alien",
    "mind control",
    "secretly replaced",
    "conspiracy",
    "mind waves",
    "supernatural",
    "ufo"
]

# =====================================
# PREDICT
# =====================================

if st.button("Predict"):

    if word_count < 30:

        st.warning(
            "⚠️ Please enter at least 30 words for reliable prediction."
        )

    else:

        try:

            cleaned_text = clean_text(
                news_input
            )

            if any(
                word in cleaned_text
                for word in sensational_keywords
            ):

                st.error(
                    "❌ FAKE NEWS (Detected sensational/conspiracy language)"
                )

            else:

                sequence = tokenizer.texts_to_sequences(
                    [cleaned_text]
                )

                padded = pad_sequences(
                    sequence,
                    maxlen=300,
                    padding="post",
                    truncating="post"
                )

                with st.spinner(
                    "🔍 Analyzing article..."
                ):

                    prediction = model.predict(
                        padded,
                        verbose=0
                    )[0][0]

                confidence = prediction * 100

                st.subheader(
                    "Prediction Confidence"
                )

                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(
                        float(confidence)/100,
                        1.0
                    )
                )

                st.markdown("---")

                if prediction >= 0.75:

                    st.success(
                        "✅ REAL NEWS"
                    )

                    st.write(
                        f"Confidence: {confidence:.2f}%"
                    )

                elif prediction <= 0.25:

                    st.error(
                        "❌ FAKE NEWS"
                    )

                    st.write(
                        f"Confidence: {(100-confidence):.2f}%"
                    )

                else:

                    st.warning(
                        "⚠️ UNCERTAIN RESULT"
                    )

                    st.write(
                        f"Confidence: {confidence:.2f}%"
                    )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )

# =====================================
# MODEL EVALUATION
# =====================================

st.markdown("---")

st.subheader("📊 Model Evaluation")

st.image(
    "model/confusion_matrix.png",
    caption="Confusion Matrix"
)

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.caption(
    "Built using TensorFlow, NLP, LSTM and Streamlit"
)