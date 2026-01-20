from sklearn.metrics import accuracy_score,classification_report,roc_auc_score,confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(lr,X_test,y_test):
     
     y_pred = lr.predict(X_test)
     y_prob = lr.predict_proba(X_test)[:,1]

     accuracy = accuracy_score(y_test,y_pred)
     report   = classification_report(y_test,y_pred)
     roc_auc  = roc_auc_score(y_test,y_prob)

     print("Accuracy:",accuracy)
     print("Classification Report \n:",report)
     print("ROC-AUC:",roc_auc)

     # Confusion Matrix
     cm = confusion_matrix(y_test, y_pred)
     sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
     plt.xlabel("Predicted")
     plt.ylabel("Actual")
     plt.title("Confusion Matrix")
     plt.show()

     return accuracy,roc_auc,report

