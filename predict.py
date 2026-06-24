import joblib

model, cv = joblib.load("mental_model.pkl")

text = input("Enter your feeling: ")

data = cv.transform([text])

prediction = model.predict(data)

print("Mental State:", prediction[0])