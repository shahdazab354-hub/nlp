import json
import pickle
import re

import contractions
import emoji
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

SAVED_DIR = "saved_models"
BERT_DIR = f"{SAVED_DIR}/bert_sentiment_model"

for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

NEGATIONS = {"not", "no", "nor", "never"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    """Must be identical to the notebook preprocessing."""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")
    text = contractions.fix(text)
    text = text.lower()
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def light_clean(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", "", str(text))
    text = re.sub(r"@\w+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_common():
    with open(f"{SAVED_DIR}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return label_encoder


@st.cache_resource
def load_keras_assets(model_file: str):
    from tensorflow.keras.models import load_model

    model = load_model(f"{SAVED_DIR}/{model_file}")
    with open(f"{SAVED_DIR}/keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(f"{SAVED_DIR}/sequence_config.json") as f:
        config = json.load(f)
    return model, tokenizer, config


@st.cache_resource
def load_bert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return tokenizer, model


def predict_keras(text: str, model_file: str) -> np.ndarray:
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer, config = load_keras_assets(model_file)
    cleaned = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        seq, maxlen=config["max_len"], padding=config["padding"], truncating=config["truncating"]
    )
    return model.predict(padded, verbose=0)[0]


def predict_bert(text: str) -> np.ndarray:
    import torch

    tokenizer, model = load_bert()
    inputs = tokenizer(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[0].numpy()


# ----------------------------- UI -----------------------------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="😷")
st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Enter a tweet, choose a model and click **Predict**.")

text = st.text_area("Tweet / text", height=140, placeholder="Type or paste a tweet here...")
model_choice = st.selectbox("Choose model", ["LSTM", "RNN", "BERT/DistilBERT"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            label_encoder = load_common()
            with st.spinner("Predicting..."):
                if model_choice == "LSTM":
                    probs = predict_keras(text, "lstm_model.keras")
                elif model_choice == "RNN":
                    probs = predict_keras(text, "rnn_model.keras")
                else:
                    probs = predict_bert(text)

            classes = list(label_encoder.classes_)
            pred_idx = int(np.argmax(probs))

            st.subheader(f"Predicted sentiment: {classes[pred_idx]}")
            st.metric("Confidence", f"{probs[pred_idx] * 100:.2f}%")

            prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).set_index("Class")
            st.bar_chart(prob_df)
            st.dataframe(prob_df.style.format("{:.4f}"))
        except FileNotFoundError as e:
            st.error(f"Missing saved model files. Run the notebook first. Details: {e}")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
