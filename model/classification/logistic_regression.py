
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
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

model_url=Path(__file__).resolve().parent.parent/"D:/ML-Student-Prediction/Project/model/classification/logistic_regression.pkl"

# Create pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)


# Train model
model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Evaluation
print("\n===== LOGISTIC REGRESSION RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save model
joblib.dump(model,model_url)

print("\nModel saved successfully!")

print(model_url)
