import os
import joblib
from src.preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)

def predict_message(message):
  cleaned_message = clean_text(message)
  message_tfidf = tfidf.transform([cleaned_message])
  prediction = model.predict(message_tfidf)
  return prediction[0]