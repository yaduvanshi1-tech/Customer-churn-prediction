import joblib
import pandas as pd
from data_preprocessing import preprocess_data
from Feature_engineering import add_features
from sklearn.metrics import classification_report, roc_auc_score

# Preprocess
X_train, X_test, y_train, y_test, feature_names = preprocess_data("../data/Bank Customer Churn Prediction.csv")
X_train_df = pd.DataFrame(X_train, columns=feature_names)
X_test_df = pd.DataFrame(X_test, columns=feature_names)

X_train_df = add_features(X_train_df)
X_test_df = add_features(X_test_df)

# Models to evaluate
model_names = ["RandomForest", "GradientBoosting", "LogisticRegression", "XGBoost"]

for name in model_names:
    print(f"\nEvaluating {name}...")
    model = joblib.load(f"../models/{name}.pkl")
    y_pred = model.predict(X_test_df)
    y_prob = model.predict_proba(X_test_df)[:, 1]
    
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
