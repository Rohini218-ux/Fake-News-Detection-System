import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub("[^a-zA-Z]", " ", text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

st.title("📰 Fake News Detection System")

news_input = st.text_area("Enter News Text")

if st.button("Predict"):
    if news_input.strip() == "":
        st.warning("Please enter text")
    else:
        cleaned = clean_text(news_input)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        if prediction[0] == 0:
            st.success("✅ Real News")
        else:
            st.error("🚨 Fake News")
