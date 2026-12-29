import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset (uses 'data.csv' if provided with 'target' column, else Scikit-Learn Breast Cancer dataset)
try:
    df = pd.read_csv("data.csv")
    target_col = "target" if "target" in df.columns else df.columns[-1]
    X = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True)
    y = df[target_col]
    print("Loaded dataset from 'data.csv'.")
except FileNotFoundError:
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target
    print("Loaded Scikit-Learn Breast Cancer classification dataset.")

print(f"Features shape: {X.shape}, Target classes: {np.unique(y)}")

# 2. Train / Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Model Training with Scikit-Learn (Decision Tree Classifier)
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 4. Predictions & Evaluation Metrics (Accuracy, Confusion Matrix, MSE)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\n=== MODEL EVALUATION RESULTS ===")
print(f"Accuracy Score : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
