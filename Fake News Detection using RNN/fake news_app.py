import streamlit as st
import pickle
import re
import string

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# Load Model and Tokenizer
# -------------------------------
model = load_model(r"C:\\Users\\inter\\OneDrive\\Desktop\\Shrutika\\Deep Learning\\Fake News Detection using RNN\\fake_news_model.keras")

with open(r"C:\\Users\\inter\\OneDrive\\Desktop\\Shrutika\\Deep Learning\\Fake News Detection using RNN\\tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

# -------------------------------
# Parameters
# -------------------------------
MAX_LENGTH = 300

# -------------------------------
# Text Cleaning Function
# -------------------------------
def clean_text(text):

    text = text.lower()

    text = re.sub(r'http\S+|www\S+', '', text)

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'\d+', '', text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    text = re.sub(r'\s+', ' ', text).strip()

    return text

# -------------------------------
# Prediction Function
# -------------------------------
def predict_news(news):

    news = clean_text(news)

    sequence = tokenizer.texts_to_sequences([news])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(padded, verbose=0)

    probability = prediction[0][0]

    if probability >= 0.5:
        label = "🟢 Real News"
    else:
        label = "🔴 Fake News"

    return label, probability

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection using RNN")
st.write("Enter a news article below to check whether it is **Real** or **Fake**.")

news = st.text_area(
    "Enter News Text",
    height=250
)

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news text.")

    else:

        label, probability = predict_news(news)

        st.subheader("Prediction")

        if "Real" in label:
            st.success(label)
        else:
            st.error(label)

        st.write(f"**Confidence:** {probability:.2%}")