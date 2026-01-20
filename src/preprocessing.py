import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Load the file 
def load_data(file_path):
    df=pd.read_csv(file_path)
    return df

# Log transformation to handle skewed columns
def handle_skew(df):
    skewed_columns = ["JobLevel","MonthlyIncome","NumCompaniesWorked","TotalWorkingYears","YearsAtCompany","YearsSinceLastPromotion"]
    for col in skewed_columns:
        if col in df.columns:
           df[col] = np.log1p(df[col])
    return df

# Encoding for binary columns using map function
def binary_encoding(df):
    binary_cols = {
              "Attrition" : {"Yes": 1 , "No" : 0},
              "Gender"    : {"Male": 1, "Female" :0},
              "OverTime"  : {"Yes": 1, "No": 0}
    }
    for col,mapping in binary_cols.items():
        if col in df.columns:
          df[col] = df[col].map(mapping)
    return df

# Implementing One-hot encoding
def one_hot_encoding(df):
    encode_cols =[
        "BusinessTravel",
        "Department",
        "EducationField",
        "JobRole",
        "MaritalStatus"
    ]
    encode_cols =[col for col in encode_cols if col in df.columns]
    df = pd.get_dummies(df,columns=encode_cols,drop_first=True)
    return df

# Drop the columns
def drop_columns(df):
     cols_to_drop=[
         "Over18","YearsAtCompany","PercentSalaryHike"
     ]
     df = df.drop(columns=cols_to_drop,errors="ignore")
     return df

# Split train and test data
def split_data(df):
    X = df.drop(columns="Attrition")
    y = df["Attrition"]
    return train_test_split(X,y,test_size=0.2,random_state=42)

# Scaling for Logistic Regression
def scale_features(X_train,X_test):
    scaler = StandardScaler()
    numeric_cols= X_train.select_dtypes(include=np.number).columns
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return X_train_scaled,X_test_scaled,scaler