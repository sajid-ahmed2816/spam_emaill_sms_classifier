# Spam Email/SMS Classifier Using Machine Learning

A machine learning project that classifies messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and Multinomial Naive Bayes.

## Project Overview

This project uses the SMS Spam Collection dataset to train a machine learning model that identifies unwanted spam messages.

Text preprocessing and TF-IDF vectorization are used to convert messages into numerical features before classification.

## Features

- Text cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- TF-IDF text vectorization
- Multinomial Naive Bayes classification
- Logistic Regression comparison experiment
- Model evaluation and confusion matrix
- Prediction on new messages
- Streamlit web interface

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK / Regular Expressions
- Matplotlib
- Seaborn
- WordCloud
- Streamlit
- Joblib

## Project Structure

```text
spam-email-sms-classifier/
│
├── data/
│   └── SMSSpamCollection.tsv
│
├── models/
│   ├── spam_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   └── spam_classifier.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses the SMS Spam Collection dataset.

- Total messages after duplicate removal: 5,169
- Ham messages: 4,516
- Spam messages: 653

## Model Performance

The primary model is Multinomial Naive Bayes.

| Metric | Result |
|---|---:|
| Accuracy | 94.78% |
| Ham F1-score | 0.97 |
| Spam F1-score | 0.74 |
| Spam Precision | 1.00 |
| Spam Recall | 0.59 |

Logistic Regression was also tested as an additional experiment and achieved 95.94% accuracy.

## Installation

Clone the repository:

```bash
git clone https://github.com/SoftCr8ors/Spam-Email-Classifier
```

Navigate to the project directory:

```bash
cd spam-email-sms-classifier
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run the training script from the project root:

```bash
python -m src.train
```

## Run the Streamlit App

```bash
python -m streamlit run app.py
```

Enter a message and click the **Predict** button to see whether it is Spam or Ham.

## Future Improvements

- Improve spam detection recall.
- Experiment with additional machine learning algorithms.
- Explore advanced NLP techniques.
- Test the model on larger and more diverse datasets.