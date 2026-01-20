from src.preprocessing import load_data,handle_skew,binary_encoding,one_hot_encoding,drop_columns,split_data,scale_features
from sklearn.linear_model import LogisticRegression
from src.evaluate import evaluate_model
import os
import joblib


def save_artifacts(model, scaler, model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(model, os.path.join(model_dir, "logistic_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))

    print(" Model and scaler saved successfully.")


def train_model(file_path):
    # Load data
    df=load_data(file_path)
    
    # Preprocess
    df=handle_skew(df)
    df=binary_encoding(df)
    df=one_hot_encoding(df)
    df=drop_columns(df)
    
    X_train,X_test,y_train,y_test = split_data(df)

    X_train_scaled,X_test_scaled,scaler = scale_features(X_train,X_test)

    # Train model

    lr = LogisticRegression(max_iter=1000,class_weight="balanced")
    lr.fit(X_train_scaled,y_train)

    evaluate_model(lr,X_test_scaled,y_test)


    save_artifacts(lr,scaler)
    
   
if __name__== "__main__":
    data_path = "data/HR-Employee-Attrition.csv"
    train_model(data_path)








    



