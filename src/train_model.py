from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import pandas as pd
from data_preprocessing import preprocess_data
from Feature_engineering import add_features

X_train, X_test, y_train, y_test, feature_names = preprocess_data("../data/Bank Customer Churn Prediction.csv")

#Apply feature engineering 
X_train_df = pd.DataFrame(X_train, columns=feature_names)
X_test_df = pd.DataFrame(X_test, columns=feature_names)

X_train_df = add_features(X_train_df)
X_test_df = add_features(X_test_df)

# Handle imbalance 
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_df, y_train)

# Training 4 models
models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight='balanced', random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42)
}

best_model_name = None
best_auc = 0

from sklearn.model_selection import StratifiedKFold, cross_val_score

for name, model in models.items():
    print(f"\nTraining {name}...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(model, X_train_res, y_train_res, cv=cv, scoring='roc_auc')
    print(f"Mean CV ROC-AUC: {auc_scores.mean():.4f}")
    
    model.fit(X_train_res, y_train_res)
    joblib.dump(model, f"../models/{name}.pkl")
    
    if auc_scores.mean() > best_auc:
        best_auc = auc_scores.mean()
        best_model_name = name

print(f"\n Best model: {best_model_name} (ROC-AUC={best_auc:.4f})")
