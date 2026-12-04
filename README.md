# Customer Churn Prediction

A Machine Learning project that predicts whether a telecom customer is likely to leave a company using Logistic Regression.

## Project Overview

Customer churn occurs when customers stop using a company's services. This project uses customer information such as tenure, contract type, internet service, monthly charges, and payment method to predict the likelihood of churn.

The project includes data preprocessing, exploratory data analysis, model training, evaluation, and an interactive Streamlit web application.

## Machine Learning Model

- **Algorithm:** Logistic Regression
- **Class balancing:** `class_weight="balanced"`
- **Feature scaling:** StandardScaler
- **Categorical encoding:** Pandas `get_dummies()`
- **Model evaluation:** Accuracy, Confusion Matrix, Precision, Recall, and F1-score

## Model Performance

Results from the current test set:

| Metric | Result |
|---|---:|
| Accuracy | 74.80% |
| Churn Recall | 82% |
| Churn Precision | 52% |

The balanced model improves the detection of customers who may churn, while producing more false-positive predictions.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Project Files

- `churn_prediction.py` — data preprocessing, model training and evaluation
- `app.py` — Streamlit web application
- `churn_model.pkl` — trained Logistic Regression model
- `scaler.pkl` — fitted feature scaler
- `feature_columns.pkl` — encoded training feature names and order
- `requirements.txt` — Python dependencies

## Run Locally

1. Clone this repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Open the project folder:

   ```bash
   cd CUSTOMER_CHURN_PREDICTION
   ```

3. Create and activate a virtual environment (optional but recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

## Dataset

This project uses the Telco Customer Churn dataset from Kaggle.

The dataset contains customer demographics, account information, subscribed services, billing details, and churn labels.

## Future Improvements

- Compare Logistic Regression with Random Forest and other classification models.
- Improve precision and recall through threshold tuning.
- Add visual analytics and customer churn insights.
- Explore more advanced model evaluation techniques.

## Author

Developed as a Machine Learning portfolio project.