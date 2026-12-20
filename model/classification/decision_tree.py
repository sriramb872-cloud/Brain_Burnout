
import joblib
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_preparation import (
    X_train, X_test,
    y_train, y_test,
    preprocessor
)


BASE_DIR = Path(__file__).resolve().parent.parent

model_url = BASE_DIR / "classification" / "decision_tree.pkl"


# Create pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ))
    ]
)


# Train model
model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Evaluation
print("\n===== DECISION TREE RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save model
joblib.dump(model, model_url)

print("\nModel saved successfully!")
print("Model location:", model_url)
