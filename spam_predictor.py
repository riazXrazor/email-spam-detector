import joblib
import os
import string
import nltk
from nltk.corpus import stopwords

# Download stopwords only once (can be moved outside if calling multiple times)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Preprocessing helper
def preprocess_text(text, stop_words):
    text = text.lower()
    text = text.replace("subject:", "")
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Exportable function to predict spam or not
def predict_spam(email_text):

    # Load model and vectorizer files relative to this file location
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, 'data', 'spam_model.pkl')
    vectorizer_path = os.path.join(base_dir, 'data', 'vectorizer.pkl')

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    # Preprocess and vectorize input email text
    processed_email = preprocess_text(email_text, stop_words)
    features = vectorizer.transform([processed_email])

    # Predict and return human readable result
    prediction = model.predict(features)
    return "SPAM" if prediction[0] == 1 else "NOT SPAM"