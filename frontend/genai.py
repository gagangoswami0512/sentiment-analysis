import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
else:
    model = None


def generate_explanation(review, sentiment, confidence):
    """Generate an AI explanation for the predicted sentiment."""

    # If API key is missing
    if model is None:
        return "Gemini API key not found. Add GEMINI_API_KEY to your .env file."

    prompt = f"""
You are an expert AI Sentiment Analysis Assistant.

The Deep Learning model has already predicted the sentiment.

Review:
{review}

Predicted Sentiment:
{sentiment}

Confidence:
{confidence:.2f}%

Based on the review and prediction, provide:

1. A short explanation of why this sentiment was predicted.
2. Key Positive Aspects (bullet points).
3. Key Negative Aspects (bullet points).
4. One business suggestion.
5. A short professional reply to the customer.

Keep the response concise, professional, and easy to read.
"""

    try:
        response = model.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"Error generating explanation: {str(e)}"