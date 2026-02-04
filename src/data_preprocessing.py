import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(csv_path):
    """
    Loads CSV, drops IDs, encodes categorical columns, splits train/test, scales numeric features
    """
    df = pd.read_csv(csv_path)
    
    df.drop(columns=["customer_id"], inplace=True)
    
    # Encode categorical
    df = pd.get_dummies(df, columns=["country", "gender"], drop_first=True)
    
    # Features and target
    X = df.drop("churn", axis=1)
    y = df["churn"]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X.columns
