# 1. Data manipulation and numerical operations
import pandas as pd
import numpy as np

# 2. Data visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# 3. Splitting the dataset
from sklearn.model_selection import train_test_split

# 4. Data preprocessing
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# 5. Combining preprocessing steps
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 6. Logistic Regression algorithm
from sklearn.linear_model import LogisticRegression

# 7. Model evaluation
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# 8. Saving and loading the trained model
import joblib

df =pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("\n FIRST FIVE ROWS")
print(df.head())
print("\n DATASET SHAPE")
print(df.shape)
print("\nDATASET INFORMATION")
df.info()
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())

df["TotalCharges"] =pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)
print("\nMISSING VALUES AFTER CONVERSION")
print(df.isnull().sum())

df = df.drop(columns=["customerID"])
print("\n DUPLICATE ROWS")
print(df.duplicated().sum())

print("\nROWS WITH MISSING TOTAL CHARGES")
missing_rows = df[df["TotalCharges"].isnull()]
print(missing_rows)
print("\nMISSING VALLUE INVESTIGATION")
print(
    missing_rows[
        ["tenure","MonthlyCharges","TotalCharges","Churn"]
    ]
)
df["TotalCharges"] = df["TotalCharges"].fillna(0)
print("\nMISSING VALUES AFTER CLEANING ")
print(df.isnull().sum())
print("\nDUPLICATE ROWS")
duplicate_rows =df[df.duplicated(keep=False)]
print(duplicate_rows)
print("\nDATASHAPE AFTER CLEANING")
print(df.shape)
print("\DUPLICATE COUNT")
print(df.duplicated().sum())

print("\nCATEGORICAL COLUMNS")
categorical_columns =df.select_dtypes(include="object").columns
print(categorical_columns)
print("\nSEPRATING FEATURES AND TARGET")
X =df.drop(columns=["Churn"])
y =df["Churn"]
print("Features shape:",X.shape)
print("Targets shape:",y.shape)

print("\nENCODING CATEGORICAL DATA")

X = pd.get_dummies(X, drop_first=True, dtype=int)

y = y.map({
    "No": 0,
    "Yes": 1
})

print("Features after encoding:", X.shape)
print("Target values:", y.unique())
print(X.head())

X_train,X_test,y_train,y_test=train_test_split(
    X,y, test_size=0.2, random_state=42
)
print("X_tarin shape:",X_train.shape)
print("X_test shape:",X_test.shape)
print("y_train shape:",y_train.shape)
print("y_test shape:",y_test.shape)
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))

scaler=StandardScaler()
X_train_scaled =scaler.fit_transform(X_train)
X_test_scaled =scaler.transform(X_test)
print("Training data after scaling:",X_train_scaled.shape)
print("Testing data after scaling:",X_test_scaled.shape)
model =LogisticRegression(max_iter=1000)
model.fit(X_train_scaled,y_train)
print("Model trained successfully!")
y_pred=model.predict(X_test_scaled)
print("First 20 actual values:")
print(y_test.head(20).values)
print("First 20 predicted values:")
print(y_pred[:20])
print(accuracy_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
balanced_model=LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
balanced_model.fit(X_train_scaled,y_train)
y_pred_balanced = balanced_model.predict(X_test_scaled)
print(accuracy_score(y_test,y_pred_balanced))
print(confusion_matrix(y_test,y_pred_balanced))
print(classification_report(y_test,y_pred_balanced))

joblib.dump(balanced_model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("All files saved successfully!")


