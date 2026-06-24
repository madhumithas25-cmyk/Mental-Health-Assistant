import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import joblib

data = pd.read_csv("dataset.csv")

X = data["text"]
y = data["label"]

cv = CountVectorizer()
X = cv.fit_transform(X)

model = MultinomialNB()
model.fit(X, y)

joblib.dump((model, cv), "mental_model.pkl")

print("Model saved successfully!")