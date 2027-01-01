import pandas as pd
import joblib

from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
data = pd.read_csv("Iris.csv")

print(data.head())
X = data.drop("Species", axis=1)
y = data["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Predictions:")
print(predictions)
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)
print("Classification Report:")
print(classification_report(y_test, predictions))
joblib.dump(model, "iris_model.pkl")
print("Model Saved Successfully!")
