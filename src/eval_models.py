import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from data_preprocessing import preprocess_data
from Feature_engineering import add_features

# Preprocess + Feature Engineering 
X_train, X_test, y_train, y_test, feature_names = preprocess_data("../data/Bank Customer Churn Prediction.csv")
X_test_df = pd.DataFrame(X_test, columns=feature_names)
X_test_df = add_features(X_test_df)

# Models to evaluate
model_names = ["RandomForest", "GradientBoosting", "LogisticRegression", "XGBoost"]

plt.figure(figsize=(10, 7))

for name in model_names:
    print(f"\nEvaluating {name}...")
    model = joblib.load(f"../models/{name}.pkl")
    
    # Predictions
    y_pred = model.predict(X_test_df)
    y_prob = model.predict_proba(X_test_df)[:, 1]
    
    # Metrics
    print(classification_report(y_test, y_pred))
    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC: {auc:.4f}")
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")

# Plot ROC Curves 
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for All Models")
plt.legend()
plt.grid(True)
plt.show()
