import pandas as pd
import kagglehub
import nltk
from nltk.corpus import stopwords
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def preprocess_text(text, stop_words):
    text = text.lower()
    text = text.replace("subject:", "")
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

def main():
    # Download dataset
    path = kagglehub.dataset_download("jackksoncsie/spam-email-dataset")
    print(f"Dataset downloaded to: {path}")

    # Download stopwords
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

    # Load dataset
    df = pd.read_csv(f"{path}\\emails.csv")  # Adjust path if needed

    # Preprocess text
    df['processed_text'] = df['text'].apply(lambda text: preprocess_text(text, stop_words))

    # Feature extraction
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['processed_text'])

    # Target variable
    y = df['spam']

    # Split dataset with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Train logistic regression
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Save model and vectorizer for later use
    joblib.dump(model, os.path.join(os.path.dirname(__file__), 'data','spam_model.pkl'))
    joblib.dump(vectorizer, os.path.join(os.path.dirname(__file__), 'data','vectorizer.pkl'))
    print("Model and vectorizer saved as 'data/spam_model.pkl' and 'data/vectorizer.pkl'")

if __name__ == "__main__":
    main()