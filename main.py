
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("heart (2).csv")

print("Dataset Loaded Successfully")
print(df.head())

# 2. Remove duplicate rows
df = df.drop_duplicates()

# 3. Replace invalid zero values
for col in ["RestingBP", "Cholesterol"]:
    df[col] = df[col].replace(0, np.nan)

# 4. Handle missing values correctly
categorical_cols = df.select_dtypes(
    include=["object", "string", "category"]
).columns

numerical_cols = df.select_dtypes(
    include=["number"]
).columns

# Fill categorical columns with mode
for col in categorical_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# Fill numerical columns with median
for col in numerical_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# 5. Separate features and target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# 6. Convert categorical values into numbers
X = pd.get_dummies(X, drop_first=True)

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Train Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 9. Make predictions
y_pred = model.predict(X_test)

# 10. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# 11. Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 12. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Heart Disease Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 13. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
importance.plot(kind="barh")
plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.show()

# 14. Save trained model
joblib.dump(
    {
        "model": model,
        "features": X.columns.tolist()
    },
    "heart_disease_model.pkl"
)

print("\nModel saved successfully!")
print("Project completed successfully!")
