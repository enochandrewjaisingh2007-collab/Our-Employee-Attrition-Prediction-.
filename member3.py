import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
df = pd.read_csv("cleaned1.csv")
df = df.drop(
    ["EmployeeCount", "Over18", "StandardHours",
     "EmployeeNumber"],
    axis=1,
    errors="ignore"
)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)
X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"Yes": 1, "No": 0})
if y.isnull().any():
    raise ValueError("Invalid values found in Attrition column")
X = pd.get_dummies(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training Data:", X_train.shape[0])
print("Testing Data:", X_test.shape[0])
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)
print("Model Training Completed!")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")
print("Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Stayed", "Left"],
    zero_division=0
))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
with open("attrition_model.pkl", "wb") as file:
    pickle.dump({
        "model": model,
        "columns": X.columns.tolist()
    }, file)
print("Model saved successfully!")
