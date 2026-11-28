# Customer Churn Prediction

## Goal
This project predicts whether a telecom customer is likely to leave the
company (churn) based on how long they have been a customer, their contract
type and their monthly charges. The aim is to help a business find at-risk
customers early so it can contact them before they go. I compared Logistic
Regression with Random Forest.

## Dataset
Telco Customer Churn (Kaggle), 7,043 rows and 21 columns.
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Data Cleaning
- `TotalCharges` loaded as text, so I converted it to numbers. 11 rows had
  blank values and were removed.
- Dropped `customerID`, because an ID does not help prediction.
- Converted the target `Churn` from Yes/No to 1/0.
- Scaled the numeric features (`tenure`, `MonthlyCharges`) and one-hot
  encoded `Contract`.
- About 27% of customers churned, so the data is imbalanced. I used
  `class_weight="balanced"` to handle this.

## Features Used
- `tenure`: months the customer has been with the company
- `Contract`: Month-to-month, One year or Two year
- `MonthlyCharges`: the customer's monthly bill

## Results (churn class)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.00 | 0.00 | 0.00 |
| Random Forest | 0.00 | 0.00 | 0.00 |

Confusion matrix (Logistic Regression):

|  | Predicted Stay | Predicted Leave |
|---|---|---|
| **Actually Stayed** | 0 | 0 |
| **Actually Left** | 0 | 0 |

**What this means in plain words:** The deployed Logistic Regression model
catches about __% of customers who actually leave (recall). When it flags a
customer as likely to leave, it is correct about __% of the time
(precision). Recall is the key metric here, because missing a customer who
is about to leave costs the business more than a false alarm.

## Live App
https://churn-app-1.streamlit.app

## How the App Works
Enter the customer's tenure, contract type and monthly charges, then click
**Predict**. The app shows "Likely to leave" or "Likely to stay" with the
probability of leaving.

## Files
- `churn.ipynb`: notebook (exploration, cleaning, training, evaluation)
- `streamlit_app.py`: the web app
- `churn_model.pkl`: saved Logistic Regression model
- `requirements.txt`: packages needed to run the app
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: dataset

## Run Locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
