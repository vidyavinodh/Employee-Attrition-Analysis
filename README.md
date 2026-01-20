# Employee Attrition Prediction

This project predicts employee attrition using machine learning models.  
The goal is to help HR teams identify employees who are likely to leave and take proactive retention actions.
## 📁 Project Structure
Employee_Attrition_Analysis/
│
├── data/
│ └── HR-Employee-Attrition.csv
│
├── models/
│ ├── logistic_model.pkl
│ ├── RandomForestClassifier_model.pkl
│ └── GradientBoosting_model.pkl
│
├── notebooks/
│ └── eda.ipynb
│
├── src/
│ ├── init.py
│ ├── preprocessing.py
│ ├── evaluate.py
│ ├── train.py
│ └── train_other_models.py
│
├── requirements.txt
└── README.md

##  Project Overview

This project uses the **HR Employee Attrition** dataset to predict whether an employee will leave the company.

### Models used
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

### Key steps in pipeline
1. Data loading
2. Skew handling (log transformation)
3. Encoding (binary + one-hot)
4. Train-test split
5. Model training & evaluation
6. Save model artifacts (pickle files)