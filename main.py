from spam_predictor import predict_spam

email = "Subject: You won a lottery! Claim your prize now!"
result = predict_spam(email)
print(result)
