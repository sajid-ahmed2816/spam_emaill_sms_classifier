import streamlit as st
from src.predict import predict_message

st.title("Spam Message Classifier")

message = st.text_area("Enter your message:")

if st.button("Predict"):
  if message.strip():
    result = predict_message(message)

    if result == "spam":
      st.error("Spam Message")
    else:
      st.success("Ham (Not Spam)")
  else:
    st.warning("Please enter a message.")