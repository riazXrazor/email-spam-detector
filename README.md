# Email Spam Detector

A simple, Machine Learning project to detect spam emails using Python, scikit-learn, and NLTK.

## Features

- Trains a spam classifier using a real spam email dataset from Kaggle.
- NLP preprocessing: lowercasing, punctuation removal, stopword removal.
- Logistic Regression baseline model with easy swap to other classifiers.
- CLI prediction script for one-off email checks.
- Modular code for training, prediction, and experimentation.


## Project Structure

```
.
├── data/                     # Trained model and vectorizer stored here
├── spam_predictor.py         # Spam prediction logic as a function
├── train.py                  # Script to train and save the model/vectorizer
├── email_spam_predict_cli.py # Command line interface for predictions
├── main.py                   # Example usage / can be extended to API/web
├── email-spam-detector.ipynb # Jupyter notebook for experiments
├── README.md                 # This file
├── pyproject.toml            # Package config if needed
```


## Requirements

- Python 3.11+
- uv 0.6.4+

Install dependencies:

```bash
uv sync --locked
```


## 1. Train the Model

Trains on the Kaggle dataset and saves artifacts:

```bash
uv run python train.py
```

Artifacts produced:

- data/spam_model.pkl
- data/vectorizer.pkl


## 2. Predict from CLI

Classify a single email via command line:

```bash
uv run python email_spam_predict_cli.py "Subject: You won a lottery! Claim your prize now!"
```

Example output:

```
SPAM
```


## 3. Predict from Code

```python
from spam_predictor import predict_spam

email = "Subject: Big sale on products!"
result = predict_spam(email)
print(result)  # SPAM or NOT SPAM
```


## Customization

- Extend preprocessing in spam_predictor.py to include email bodies, HTML cleaning, lemmatization, or custom stopwords.
- Try TF-IDF vectorizer or models like Naive Bayes, Linear SVM, or Random Forest.
- Expose predict_spam via Flask or FastAPI for integration with apps.


## Notes

- NLTK stopwords are cached after the first download; subsequent runs won’t re-download.
- Ensure the data/ directory exists before saving artifacts.


## Acknowledgements

- Kaggle: Spam Email Dataset by jackksoncsie.
- Libraries: scikit-learn, NLTK, pandas, kagglehub.


## License

This project is provided as-is for educational and demonstration purposes; add your preferred license file if distributing.

