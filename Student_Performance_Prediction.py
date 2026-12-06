# =========================================================
# STUDENT ACADEMIC PERFORMANCE PREDICTION USING ML
# =========================================================

# ---------------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# Feature Selection
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_selection import RFE

# =========================================================
# NEW ADDITIONS
# =========================================================

# Subset Selection
from sklearn.feature_selection import SequentialFeatureSelector

# PCA
from sklearn.decomposition import PCA

# Clustering
from sklearn.cluster import KMeans

# Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

data = pd.read_csv("StudentsPerformance.csv")

print("\n================ DATASET =================\n")

print(data.head())

print("\nDataset Shape :", data.shape)

# ---------------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------------

# Create Science Score
data["science score"] = (
    data["math score"] * 0.5 +
    data["reading score"] * 0.5
)

# Create Social Score
data["social score"] = (
    data["writing score"] * 0.6 +
    data["reading score"] * 0.4
)

# Average Score
data["average"] = (
    data["math score"] +
    data["reading score"] +
    data["writing score"] +
    data["science score"] +
    data["social score"]
) / 5

# ---------------------------------------------------------
# PASS / FAIL PREDICTION
# ---------------------------------------------------------

# PASS = 1
# FAIL = 0

data["result"] = data["average"].apply(
    lambda x: 1 if x >= 40 else 0
)

# ---------------------------------------------------------
# GRADE PREDICTION
# ---------------------------------------------------------

def find_grade(avg):

    if avg >= 85:
        return "A"

    elif avg >= 70:
        return "B"

    elif avg >= 50:
        return "C"

    else:
        return "D"

data["grade"] = data["average"].apply(find_grade)

print("\n================ GRADE COUNTS =================\n")

print(data["grade"].value_counts())

# ---------------------------------------------------------
# ENCODE CATEGORICAL COLUMNS
# ---------------------------------------------------------

encoder = LabelEncoder()

categorical_columns = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
    "grade"
]

for col in categorical_columns:

    data[col] = encoder.fit_transform(data[col])

# ---------------------------------------------------------
# FEATURES AND TARGET
# ---------------------------------------------------------

X = data[
    [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "math score",
        "reading score",
        "writing score",
        "science score",
        "social score"
    ]
]

y = data["result"]

# ---------------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# PCA DIMENSIONALITY REDUCTION
# =========================================================

print("\n================ PCA DIMENSION REDUCTION =================\n")

pca = PCA(n_components=5)

X_pca = pca.fit_transform(X_scaled)

print("Original Shape :", X_scaled.shape)

print("Reduced Shape  :", X_pca.shape)

print("\nExplained Variance Ratio:\n")

print(pca.explained_variance_ratio_)

# ---------------------------------------------------------
# PCA VISUALIZATION
# ---------------------------------------------------------

plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=y,
    cmap='viridis'
)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("PCA Dimensionality Reduction")

plt.show()

# ---------------------------------------------------------
# FILTER FEATURE SELECTION
# ---------------------------------------------------------

print("\n================ FILTER FEATURE SELECTION =================\n")

filter_selector = SelectKBest(
    score_func=chi2,
    k=6
)

X_filter = filter_selector.fit_transform(abs(X), y)

selected_filter = filter_selector.get_support(indices=True)

print("Selected Features:\n")

for i in selected_filter:
    print(X.columns[i])

# ---------------------------------------------------------
# WRAPPER FEATURE SELECTION
# ---------------------------------------------------------

print("\n================ WRAPPER FEATURE SELECTION =================\n")

wrapper_model = LogisticRegression(max_iter=1000)

wrapper_selector = RFE(
    wrapper_model,
    n_features_to_select=6
)

X_wrapper = wrapper_selector.fit_transform(
    X_scaled,
    y
)

selected_wrapper = wrapper_selector.get_support(
    indices=True
)

print("Selected Features:\n")

for i in selected_wrapper:
    print(X.columns[i])

# =========================================================
# SUBSET SELECTION METHOD
# =========================================================

print("\n================ SUBSET SELECTION =================\n")

subset_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

subset_selector = SequentialFeatureSelector(
    subset_model,
    n_features_to_select=5,
    direction='forward'
)

subset_selector.fit(X_scaled, y)

selected_subset = subset_selector.get_support(
    indices=True
)

print("Selected Features:\n")

for i in selected_subset:
    print(X.columns[i])

# ---------------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------------

# USING PCA REDUCED DATA

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------------
# CREATE MODELS
# ---------------------------------------------------------

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "Naive Bayes":
        GaussianNB(),

    "KNN":
        KNeighborsClassifier(n_neighbors=5)
}

# ---------------------------------------------------------
# TRAINING + EVALUATION
# ---------------------------------------------------------

results = []

for name, model in models.items():

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    # Store Results
    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print(f"\n================ {name} =================\n")

    print("Accuracy  :", round(accuracy * 100, 2))

    print("Precision :", round(precision * 100, 2))

    print("Recall    :", round(recall * 100, 2))

    print("F1 Score  :", round(f1 * 100, 2))

    print("\nClassification Report:\n")

    print(classification_report(y_test, y_pred))

    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"{name} Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.show()

# ---------------------------------------------------------
# PERFORMANCE ANALYSIS TABLE
# ---------------------------------------------------------

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

comparison["Accuracy"] *= 100
comparison["Precision"] *= 100
comparison["Recall"] *= 100
comparison["F1 Score"] *= 100

print("\n================ MODEL COMPARISON =================\n")

print(comparison)

# ---------------------------------------------------------
# BEST MODEL
# ---------------------------------------------------------

best_model = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\n================ BEST MODEL =================\n")

print("Best Model :", best_model["Model"])

print("Best Accuracy :", round(
    best_model["Accuracy"], 2
))

# ---------------------------------------------------------
# MODEL COMPARISON GRAPH
# ---------------------------------------------------------

comparison.set_index("Model").plot(
    kind="bar",
    figsize=(10,6)
)

plt.title("ML Model Comparison")

plt.ylabel("Score (%)")

plt.xticks(rotation=0)

plt.grid(True)

plt.show()

# ---------------------------------------------------------
# FEATURE IMPORTANCE ANALYSIS
# ---------------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_scaled, y)

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({

    "Feature": X.columns,
    "Importance": importance

})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n================ FEATURE IMPORTANCE =================\n")

print(feature_importance)

# ---------------------------------------------------------
# FEATURE IMPORTANCE GRAPH
# ---------------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance
)

plt.title("Feature Importance")

plt.show()

# ---------------------------------------------------------
# CORRELATION ANALYSIS
# ---------------------------------------------------------

plt.figure(figsize=(12,8))

sns.heatmap(
    data.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# ---------------------------------------------------------
# PASS VS FAIL ANALYSIS
# ---------------------------------------------------------

plt.figure(figsize=(5,4))

sns.countplot(
    x='result',
    data=data
)

plt.title("Pass vs Fail Students")

plt.show()

# ---------------------------------------------------------
# GRADE DISTRIBUTION
# ---------------------------------------------------------

plt.figure(figsize=(6,5))

sns.countplot(
    x='grade',
    data=data
)

plt.title("Grade Distribution")

plt.show()

# ---------------------------------------------------------
# CLUSTERING ANALYSIS
# ---------------------------------------------------------

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

clusters = kmeans.fit_predict(X_scaled)

data["Cluster"] = clusters

plt.figure(figsize=(8,6))

plt.scatter(
    data["math score"],
    data["reading score"],
    c=data["Cluster"]
)

plt.xlabel("Math Score")

plt.ylabel("Reading Score")

plt.title("Student Clustering")

plt.show()

# ---------------------------------------------------------
# CUSTOM PREDICTION
# ---------------------------------------------------------

# gender
# race/ethnicity
# parental level of education
# lunch
# test preparation course
# math
# reading
# writing
# science
# social

sample = [[
    1,
    2,
    3,
    1,
    1,
    75,
    80,
    78,
    77,
    79
]]

# Scale Sample

sample_scaled = scaler.transform(sample)

# PCA Transform

sample_pca = pca.transform(sample_scaled)

prediction_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

prediction_model.fit(X_train, y_train)

prediction = prediction_model.predict(sample_pca)

print("\n================ CUSTOM PREDICTION =================\n")

if prediction[0] == 1:

    print("Student Will PASS")

else:

    print("Student Will FAIL")

# ---------------------------------------------------------
# FINAL CONCLUSION
# ---------------------------------------------------------

print("\n===================================================")

print("PROJECT COMPLETED SUCCESSFULLY")

print("Student Academic Performance Prediction Using ML")

print("\nAlgorithms Used:")

print("1. Logistic Regression")
print("2. Decision Tree")
print("3. Random Forest")
print("4. Naive Bayes")
print("5. KNN")

print("\nTechniques Included:")

print("✔ Feature Engineering")
print("✔ Feature Scaling")
print("✔ Filter Feature Selection")
print("✔ Wrapper Feature Selection")
print("✔ Subset Selection")
print("✔ PCA Dimensionality Reduction")
print("✔ Multiple ML Models")
print("✔ Evaluation Metrics")
print("✔ Visualization")
print("✔ Clustering")
print("✔ Correlation Analysis")
print("✔ Feature Importance")
print("✔ Custom Prediction")

print("===================================================")