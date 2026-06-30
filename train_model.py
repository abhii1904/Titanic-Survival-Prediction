import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
# Load the dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

# Display first 5 rows
print("\n========== First 5 Rows ==========\n")
print(df.head())

# Display last 5 rows
print("\n========== Last 5 Rows ==========\n")
print(df.tail())

# Display dataset shape
print("\n========== Dataset Shape ==========\n")
print(df.shape)

# Display column names
print("\n========== Column Names ==========\n")
print(df.columns)

# Display dataset information
print("\n========== Dataset Information ==========\n")
df.info()

# Check missing values
print("\n========== Missing Values ==========\n")
print(df.isnull().sum())

# Check duplicate rows
print("\n========== Duplicate Rows ==========\n")
print(df.duplicated().sum())

# Survival Distribution
print("\n========== Survival Distribution ==========\n")
print(df["Survived"].value_counts())



# ==========================================================
# Survival Distribution
# ==========================================================

plt.figure(figsize=(6,4))

sns.countplot(x="Survived", data=df)

plt.title("Survival Distribution")
plt.xlabel(" Survived ")
plt.ylabel("Number of Passengers")

plt.show()

# How many passengers survived?
print(df["Survived"].value_counts())


# ==========================================================
# Survival by Gender
# ==========================================================
# Blue = no. of passengers and orange = no of passengers survived
plt.figure(figsize=(6, 4))

sns.countplot(x="Sex", hue="Survived", data=df)

plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

plt.legend(title="Survived")
plt.show()


# ==========================================================
# Survival by Passenger Class
# ==========================================================

plt.figure(figsize=(6, 4))

sns.countplot(x="Pclass", hue="Survived", data=df)

plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.legend(title="Survived")

plt.show()

# ==========================================================
# Age Distribution  SLOPE WALA GRAPH
# ==========================================================

plt.figure(figsize=(8, 5))

sns.histplot(data=df,x="Age", bins=30, kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()

# ==========================================================
# Fare Distribution
# ==========================================================

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="Fare", bins=30, kde=True)

plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")

plt.show()

# ==========================================================
# Correlation Heatmap
# ==========================================================

plt.figure(figsize=(8, 6))

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap")

plt.show()

# ==================================================================================
# Next Step: Data Cleaning
# Now we'll prepare the dataset for machine learning
# =======================================================================================

# 1 Check missing values one more time
print("\n========== Missing Values Before Cleaning ==========\n")
print(df.isnull().sum())

# 2 Fill missing values in Age
df["Age"] = df["Age"].fillna(df["Age"].median())

# 3 Fill missing values in Embarked
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop the Cabin column
df = df.drop(columns=["Cabin"])

# Drop unnecessary columns
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

# 5. Verify the result
print("\n========== Missing Values After Cleaning ==========\n")
print(df.isnull().sum())
print(df.columns)


# ==========================================================
# Encode Categorical Variables
# ==========================================================
encoder = LabelEncoder() 

df["Sex"] = pd.Series(
    encoder.fit_transform(df["Sex"]),
    index=df.index
)

df["Embarked"] = pd.Series(
    encoder.fit_transform(df["Embarked"]),
    index=df.index
)

print("\n========== Encoded Dataset ==========\n")
print(df.head())

# ==========================================================
# Split Features and Target
# ==========================================================

print("\n========== Columns Before Creating X ==========\n")
print(df.columns) 

X = df.drop("Survived", axis=1)
y = df["Survived"]

print("\n========== Features (X) ==========\n")
print(X.head())

print("\n========== Target (y) ==========\n")
print(y.head())

# ==========================================================
# Split Dataset into Training and Testing Sets
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== Training Set ==========\n")
print(X_train.shape)

print("\n========== Testing Set ==========\n")
print(X_test.shape)

# ==========================================================
# Train Logistic Regression Model
# ==========================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\n========== Model Training Completed ==========\n")

# ==========================================================
# Make Predictions
# ==========================================================

y_pred = model.predict(X_test)

print("\n========== Predictions ==========\n")
print(y_pred[:10])

# ==========================================================
# Model Accuracy
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== Model Accuracy ==========\n")
print(f"Accuracy: {accuracy:.2f}")

# Next Step: Confusion Matrix
# Now we'll see where the model is making mistakes
# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

print("\n========== Confusion Matrix ==========\n")
print(cm)

# ==========================================================
# Confusion Matrix Visualization
# ==========================================================

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Did Not Survive", "Survived"],
    yticklabels=["Did Not Survive", "Survived"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================================================
# Classification Report
# ==========================================================

print("\n========== Classification Report ==========\n")
print(classification_report(y_test, y_pred))

# ==========================================================
# Save Trained Model
# ==========================================================

joblib.dump(model, "models/titanic_model.pkl")

print("\n========== Model Saved Successfully ==========\n")

