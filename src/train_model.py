import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import joblib

from preprocess import load_and_clean

# load dataset
df = load_and_clean()

X = df['clean_message']
y = df['label']

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# text vectorization
vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# model
model = MultinomialNB()

model.fit(X_train_vec, y_train)

# predictions
predictions = model.predict(X_test_vec)

print(classification_report(y_test, predictions))

# save model
joblib.dump(model, r"C:\Users\desal\email-spam-detector\model\spam_model.pkl")

# save vectorizer
joblib.dump(vectorizer, r"C:\Users\desal\email-spam-detector\model\vectorizer.pkl")

print("Model saved successfully.")