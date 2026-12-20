
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate

from logistic_regression import model as logistic_model
from decision_tree import model as decision_tree_model
from random_forest import model as random_forest_model
from svm import model as svm_model
from gradient_boosting import model as gradient_boosting_model

from data_preparation import X_train, y_train


# Define models
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model,
    "SVM": svm_model,
    "Gradient Boosting": gradient_boosting_model
}


# 5-Fold Stratified Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Evaluation metrics
scoring = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]


results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision_macro"].mean(),
        "Recall": scores["test_recall_macro"].mean(),
        "F1 Score": scores["test_f1_macro"].mean()
    })


# Display results
results_df = pd.DataFrame(results)

print("\n===== CLASSIFICATION 5-FOLD CV RESULTS =====")
print(results_df.to_string(index=False))

