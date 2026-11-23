
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

df = pd.read_csv(
    "ai grievance report/data/processed/cleaned_complaints.csv"
)

X = df["descriptor"].fillna("Unknown")
y = df["complaint_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000
    )),
    ("classifier", LinearSVC(
        class_weight="balanced"
    ))
])

# Train on training data
model.fit(X_train, y_train)

# Save complete pipeline
joblib.dump(
    model,
    "complaint_classifier.joblib"
)

print("Model saved successfully!")


