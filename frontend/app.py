import streamlit as st
import numpy as np
import joblib
import re
import nltk

from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from genai import generate_explanation

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🤖",
    layout="centered"
)

nltk.download("stopwords", quiet=True)
model = load_model("notebooks/bilstm_sentiment_model.keras")
tokenizer = joblib.load("notebooks/tokenizer.pkl")
label_encoder = joblib.load("notebooks//label_encoder.pkl")

stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    text = str(text).lower()

    # Keep only alphabets and spaces
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = [word for word in text.split() if word not in stop_words]

    return " ".join(words)


def predict_sentiment(review):
    clean_review = preprocess_text(review)

    sequence = tokenizer.texts_to_sequences([clean_review])
    padded = pad_sequences(sequence, maxlen=100, padding="post")

    prediction = model.predict(padded, verbose=0)

    predicted_index = np.argmax(prediction)
    sentiment = label_encoder.inverse_transform([predicted_index])[0]

    confidence = float(np.max(prediction) * 100)

    return sentiment, confidence


st.title("🤖 AI-Powered Sentiment Analyzer")

review = st.text_area(
    "Enter your review",
    height=200
)

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        with st.spinner("Analyzing review..."):
            sentiment, confidence = predict_sentiment(review)

            explanation = generate_explanation(
                review,
                sentiment,
                confidence
            )

        if sentiment == "Positive":
            st.success(f"Sentiment: {sentiment}")

        elif sentiment == "Negative":
            st.error(f"Sentiment: {sentiment}")

        else:
            st.info(f"Sentiment: {sentiment}")

        st.metric("Confidence", f"{confidence:.2f}%")

        st.progress(int(confidence))

        st.subheader("📝 Original Review")
        st.write(review)

        st.subheader("🤖 AI Explanation")
        st.markdown(explanation)