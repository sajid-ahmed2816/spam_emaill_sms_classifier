import os
import joblib
import pandas as pd
from src.preprocess import clean_text
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "SMSSpamCollection.tsv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

def train_model():
  # Load Dataset
  df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "messages"]
  )

  df = df.drop_duplicates()
  print("Dataset shape:", df.shape)

  # Text Cleaning
  df["messages"] = df["messages"].apply(clean_text)

  X = df["messages"]
  y = df["label"]

  # Train-Test Split
  X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
  )

  # TF-IDF Vectorization
  tfidf = TfidfVectorizer(stop_words="english")
  X_train_tfidf = tfidf.fit_transform(X_train)

  # Model Training
  model = MultinomialNB()
  model.fit(X_train_tfidf, y_train)

  # Save Model and Vectorizer
  os.makedirs(MODEL_DIR, exist_ok=True)

  joblib.dump(model, MODEL_PATH)
  joblib.dump(tfidf, VECTORIZER_PATH)

  print("Model and vectorizer saved successfully!")

if __name__ == "__main__":
  train_model()
