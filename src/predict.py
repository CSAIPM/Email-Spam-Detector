import joblib

model = joblib.load(r"C:\Users\desal\email-spam-detector\model\spam_model.pkl")
vectorizer = joblib.load(r"C:\Users\desal\email-spam-detector\model\vectorizer.pkl")

message = input("Enter email message: ")

msg_vec = vectorizer.transform([message])

prediction = model.predict(msg_vec)

print("Prediction:", prediction[0])