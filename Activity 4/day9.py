import pandas as pd 
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import TargetEncoder
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("penguins.csv")
data.info()
print(data.head(5))
data = data.drop_duplicates()
print(data.isna().sum()) 

num_cols = data.select_dtypes(include=np.number).columns
for col in num_cols:
  data[col] = SimpleImputer(strategy="median").fit_transform(data[[col]]).ravel()

for col in ["species", "island", "sex"]:
  data[col] = SimpleImputer(strategy="most_frequent").fit_transform(data[[col]]).ravel()
data.info()


y = data["sex"] #target   
x = data.drop(["sex"], axis=1) #features
plt.figure(figsize=(10,6))
sns.countplot(x="sex", data=data) #countplot to visualize target distribution.
plt.title("Distribution of Sex")
plt.xlabel("Sex")
plt.ylabel("Count")
plt.show()
print(x)
print(y)

print(x.shape,y.shape) #print
X_train,X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2,random_state=42) #test_size=0.2 means 20% of the data will be used for testing,random_state=42 is used to ensure that the split is reproducible. It sets the seed for the random number generator used in the splitting process.

label_encoder = LabelEncoder()
Y_train = label_encoder.fit_transform(Y_train)
Y_test = label_encoder.transform(Y_test)

cat_cols = X_train.select_dtypes(exclude=np.number).columns #selecting only categorical columns
for col in cat_cols:
  encoder = TargetEncoder(target_type="binary")
  X_train[col] = encoder.fit_transform(X_train[[col]], Y_train).ravel()
  X_test[col] = encoder.transform(X_test[[col]]).ravel()

plt.figure(figsize=(10,6))
sns.heatmap(X_train.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
rf = GridSearchCV(RandomForestClassifier(random_state=42), 
                    param_grid={
                        "n_estimators": [100, 200,40,50],
                        "max_depth": [None, 10, 20],
                        "min_samples_split": [2, 5],
                        "min_samples_leaf": [1, 2]
                          }, cv=5, n_jobs=-1)
rf.fit(X_train_scaled, Y_train)
print("Best Hyperparameters for Random Forest:", rf.best_params_)
best_rf = rf.best_estimator_
accuracy = best_rf.score(X_test_scaled, Y_test)
print("Test Accuracy of the Best Random Forest Model:", accuracy)

ada = GridSearchCV(
  AdaBoostClassifier(random_state=42),
  param_grid={
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.01, 0.1, 1.0]
  },
  cv=5,
  n_jobs=-1
)
ada.fit(X_train_scaled, Y_train)
print("Best Hyperparameters for AdaBoost:", ada.best_params_)
best_ada = ada.best_estimator_
ada_accuracy = best_ada.score(X_test_scaled, Y_test)
print("Test Accuracy of the Best AdaBoost Model:", ada_accuracy)
xgb = GridSearchCV(
  XGBClassifier(random_state=42, eval_metric='logloss'),
  param_grid={
    "n_estimators": [100, 200],
    "learning_rate": [0.01, 0.1],
    "max_depth": [3, 5]
  },
  cv=5,
  n_jobs=-1
)
xgb.fit(X_train_scaled, Y_train)
print("Best Hyperparameters for XGBoost:", xgb.best_params_)
best_xgb = xgb.best_estimator_
xgb_accuracy = best_xgb.score(X_test_scaled, Y_test)
print("Test Accuracy of the Best XGBoost Model:", xgb_accuracy)

rf_probs = best_rf.predict_proba(X_test_scaled)[:, 1]
ada_probs = best_ada.predict_proba(X_test_scaled)[:, 1]
xgb_probs = best_xgb.predict_proba(X_test_scaled)[:, 1]

rf_auc = roc_auc_score(Y_test, rf_probs)
ada_auc = roc_auc_score(Y_test, ada_probs)
xgb_auc = roc_auc_score(Y_test, xgb_probs)

print("Random Forest ROC-AUC:", rf_auc)
print("AdaBoost ROC-AUC:", ada_auc)
print("XGBoost ROC-AUC:", xgb_auc)

rf_fpr, rf_tpr, _ = roc_curve(Y_test, rf_probs)
ada_fpr, ada_tpr, _ = roc_curve(Y_test, ada_probs)
xgb_fpr, xgb_tpr, _ = roc_curve(Y_test, xgb_probs)

plt.figure(figsize=(10, 6))
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.3f})", linewidth=2)
plt.plot(ada_fpr, ada_tpr, label=f"AdaBoost (AUC = {ada_auc:.3f})", linewidth=2)
plt.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC = {xgb_auc:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", label="Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()

