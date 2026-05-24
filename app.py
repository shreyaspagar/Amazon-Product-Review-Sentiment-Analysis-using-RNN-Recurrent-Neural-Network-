import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# 1. Load Model & Tokenizer

model = load_model("models/sentiment_model.h5")

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


# 2. App UI

st.set_page_config(page_title="Sentiment Analysis", page_icon="🛒")

st.title("Amazon Review Sentiment Analysis")
st.subheader("Analyze whether a product review is Positive or Negative")

# Input box
user_input = st.text_area("Enter your review here:")


# 3. Prediction

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter a review first!")
    
    else:
        # Preprocess input
        seq = tokenizer.texts_to_sequences([user_input])
        padded = pad_sequences(seq, maxlen=50, padding='post')

        # Prediction
        prediction = model.predict(padded)[0][0]

        # Show confidence
        st.write(f"🔍 Confidence Score: {prediction:.2f}")

        # Result
        if prediction > 0.5:
            st.success("Positive Review")
        else:
            st.error("Negative Review")


# 4. Footer

st.markdown("---")
