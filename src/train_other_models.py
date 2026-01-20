import os
import joblib
from src.preprocessing import load_data,handle_skew,binary_encoding,one_hot_encoding,drop_columns,split_data
from src.evaluate import evaluate_model
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier

df= load_data("data/HR-Employee-Attrition.csv")
df= handle_skew(df)
df= binary_encoding(df)
df= one_hot_encoding(df)
df= drop_columns(df)

X_train,X_test,y_train,y_test = split_data(df)

models ={
    "RandomForestClassifier": RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced"),
    "GradientBoosting":GradientBoostingClassifier(n_estimators=200,random_state=42)
}

os.makedirs("models", exist_ok=True)

for name,model in models.items():
    print(f"Training model{name}")
    model.fit(X_train,y_train)

    accuracy,roc_auc,report = evaluate_model(model,X_test,y_test)
    
    print(f"Accuracy: {accuracy}")
    print(f"Classification_report:\n {report}")
    print(f"roc_auc:{roc_auc}")

    model_path = f"models/{name}_model.pkl"
    joblib.dump(model, model_path)
    print(f"{name} saved at {model_path}")
    
          






