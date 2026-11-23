

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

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

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Naive Bayes": MultinomialNB(),

    "Linear SVM": LinearSVC(
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions,
        average="macro"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    print(f"\n{name}")
    print(classification_report(y_test, predictions))

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.sort_values(
    by="Macro F1",
    ascending=False
))

new_complaints = [
    "Pothole on the main road",
    "Water pipe leakage",
    "Garbage accumulating near residential area",
    "Street light not working",
    "Rat infestation near house",
    "Blocked sewer causing flooding"
]

predictions = model.predict(new_complaints)

for complaint, prediction in zip(
    new_complaints, predictions
):
    print("Complaint:", complaint)
    print("Predicted:", prediction)
    print("-" * 40)