import joblib

model = joblib.load("complaint_classifier.joblib")

prediction = model.predict([
    "Pothole on the main road"
])

print(prediction)