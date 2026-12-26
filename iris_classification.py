
from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Iris dataset
iris = load_iris()

# Display dataset information
print("Iris Flower Classification")
print("---------------------------")

print("\nFeatures:")
print(iris.feature_names)

print("\nTarget Classes:")
print(iris.target_names)

print("\nFirst 5 Records:")
print(iris.data[:5])

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Check dataset size
print("\nDataset Shape:")
print(iris.data.shape)

print("\nTotal Flowers:")
print(len(iris.data))

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Dataset summary
print("\nDataset Summary:")
print(df.describe())

# Visualize the dataset
df["Species"] = iris.target

df["Species"] = df["Species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

sns.pairplot(df, hue="Species")
plt.suptitle("Iris Flower Measurement Analysis", y=1.02)
plt.show()

# Split dataset into training and testing data
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

# Create Machine Learning Model
model = KNeighborsClassifier(n_neighbors=3)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Create Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Visualize Confusion Matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Confusion Matrix")
plt.show()

# Predict a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\nNew Flower Prediction:")
print(iris.target_names[prediction[0]])
