
from pathlib import Path

import joblib
import pandas as pd

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_preparation import (
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test
)


# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

model_url = BASE_DIR / "classification" / "svm_tuned.pkl"
results_url = BASE_DIR / "classification" / "svm_tuning_results.csv"


# Create SVM pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", SVC())
])


# Parameters to test
param_grid = [
    {
        "classifier__kernel": ["rbf"],
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": ["scale", "auto", 0.01, 0.1, 1]
    },
    {
        "classifier__kernel": ["linear"],
        "classifier__C": [0.1, 1, 10, 100]
    },
    {
        "classifier__kernel": ["poly"],
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", "auto"],
        "classifier__degree": [2, 3, 4]
    }
]


# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Grid search
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


print("Starting SVM hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# Best model
best_model = grid_search.best_estimator_

print("\n===== BEST SVM PARAMETERS =====")
print(grid_search.best_params_)

print("\nBest CV Macro F1:", round(grid_search.best_score_, 4))


# Evaluate on test data
y_pred = best_model.predict(X_test)

print("\n===== TUNED SVM TEST RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save best model
joblib.dump(best_model, model_url)

# Save all tuning results
results = pd.DataFrame(grid_search.cv_results_)
results.to_csv(results_url, index=False)

print("\nTuned SVM saved successfully!")
print("Model:", model_url)
print("Results:", results_url)
