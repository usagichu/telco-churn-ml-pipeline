import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_and_clean_data(file_path):
    df = pd.read_csv(file_path)

    df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    df.drop('customerID', axis=1, inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    logging.info(f"Data loaded. Shape: {df.shape}")
    return df


def preprocess_data(df):
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    return X, y


def train_model(X_train, y_train):
    logging.info("Training RandomForest model...")
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    logging.info("Model evaluation metrics:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'telco_churn.csv')
    model_dir = os.path.join(current_dir, '..', 'models')

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    df = load_and_clean_data(data_path)
    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)

    model_path = os.path.join(model_dir, 'churn_model.pkl')
    joblib.dump(model, model_path)
    logging.info(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()