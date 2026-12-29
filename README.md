# Spam Email/SMS Classifier Using Machine Learning

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP), TF-IDF vectorization, and Multinomial Naive Bayes.

## Project Overview

This project uses the SMS Spam Collection dataset to build a machine learning model that identifies unwanted spam messages.

Text preprocessing and TF-IDF vectorization are applied to convert messages into numerical features before classification. The project also explores the impact of English stop words removal on model performance.

## Project Objective

The main objective is to develop a machine learning system that can automatically identify spam messages, evaluate classification performance, and predict whether a new message is spam or ham.

## Features

- Text cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- TF-IDF text vectorization
- English stop words removal experiment
- Multinomial Naive Bayes classification
- Logistic Regression comparison experiment
- Model evaluation and confusion matrix
- Prediction on new messages
- Saved model and vectorizer using Joblib
- Interactive Streamlit web application

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Regular Expressions
- Matplotlib
- Seaborn
- WordCloud
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Workflow

1. Load and understand the SMS Spam Collection dataset.
2. Clean the text by converting it to lowercase and removing punctuation and unnecessary whitespace.
3. Perform Exploratory Data Analysis (EDA).
4. Tokenize the cleaned messages.
5. Split the dataset into training and testing sets.
6. Apply TF-IDF vectorization with and without English stop words removal.
7. Train and evaluate Multinomial Naive Bayes models using both vectorization approaches.
8. Train Logistic Regression as an additional experiment.
9. Compare model performance using accuracy, precision, recall, F1-score, and confusion matrix.
10. Test the best-performing model with new custom messages.
11. Save the selected model and its corresponding TF-IDF vectorizer using Joblib.
12. Build a Streamlit application for message classification.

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

The project uses the **SMS Spam Collection** dataset.

**Source:** [UCI Machine Learning Repository – SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Dataset details after duplicate removal:

- Total messages: 5,169
- Ham messages: 4,516
- Spam messages: 653

The dataset contains SMS messages labeled as ham or spam.

## Model Performance

Three machine learning experiments were evaluated.

| Metric | NB (Without Stop Words) | NB (With Stop Words) | Logistic Regression |
|---|---:|---:|---:|
| Accuracy | 94.78% | **96.32%** | 95.94% |
| Ham F1-score | 0.97 | 0.98 | 0.98 |
| Spam Precision | 1.00 | 1.00 | 0.96 |
| Spam Recall | 0.59 | 0.71 | 0.71 |
| Spam F1-score | 0.74 | **0.83** | 0.82 |

**Model Selection:**

- Multinomial Naive Bayes with English stop words removal achieved the best overall performance.
- It achieved 96.32% accuracy and a spam F1-score of 0.83.
- Removing English stop words improved spam recall from 0.59 to 0.71.
- Logistic Regression was evaluated as an additional experiment.
- The saved model and Streamlit application use Multinomial Naive Bayes with stop words removal.

## Sample Predictions

| Message | Expected Prediction |
|---|---|
| I will call you when I reach home. | Ham |
| Congratulations! You have won a free iPhone. Claim your prize now! | Spam |
| Please send me the meeting notes when you get time. | Ham |
| FREE entry in our lucky draw! Text WIN to 80085 now! | Spam |

## Installation

Clone the repository:

```bash
git clone https://github.com/sajid-ahmed2816/spam_emaill_sms_classifier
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

This trains the Multinomial Naive Bayes model using TF-IDF vectorization with English stop words removal and saves the model and vectorizer in the `models/` directory.

## Make a Prediction

Use the prediction function:

```bash
python -c "from src.predict import predict_message; print(predict_message('Congratulations! You have won a free prize.'))"
```

The function returns either `spam` or `ham`.

## Run the Streamlit Application

Start the application:

```bash
python -m streamlit run app.py
```

Enter a message and click the **Predict** button to see whether it is Spam or Ham.

## Future Improvements

- Improve spam detection recall.
- Experiment with additional machine learning algorithms.
- Perform hyperparameter tuning.
- Explore advanced NLP and deep learning techniques.
- Train on larger and more diverse SMS and email datasets.
- Deploy the classifier through a web application or API.
