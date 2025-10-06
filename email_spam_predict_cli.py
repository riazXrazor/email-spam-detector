import argparse
from spam_predictor import predict_spam

def main():
    parser = argparse.ArgumentParser(description="Predict if email is spam or not.")
    parser.add_argument('email', type=str, help='Email text to classify (enclose in quotes)')
    args = parser.parse_args()

    result = predict_spam(args.email)
    print(result)

if __name__ == "__main__":
    main()