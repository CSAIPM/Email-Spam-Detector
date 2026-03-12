import streamlit as st
import pickle

model = pickle.load(open("model/spam_model.pkl", "rb"))

st.title("📧 Email Spam Detector")

st.write("Enter an email message and the model will predict whether it is spam.")

message = st.text_area("Email Text")

if st.button("Predict"):

    prediction = model.predict([message])

    if prediction[0] == "spam":
        st.error("⚠️ Spam Email Detected")
    else:
        st.success("✅ This is a Normal Email")