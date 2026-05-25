import pandas as pd 
import numpy as np  
from sklearn.model_selection import train_test_split, GridSearchCV  
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler  
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/breast-cancer.csv", header=None)
data.columns = ['Age', 'Menopause', 'TumorSize', 'InvNodes', 'NodeCaps', 'DegMalig', 'Breast', 'BreastQuad', 'Irradiat', 'Class']
data = data.replace('?', np.nan)
for col in data.columns:
	data[col] = data[col].str.replace("'", "", regex=False).str.strip()
data.info() 
print(data.head(5))

# Remove duplicate rows and check missing values.
data1 = data.drop_duplicates() 
print(data1.isna().sum()) 

y = data1['Class']
y = y.map({'no-recurrence-events': 0, 'recurrence-events': 1})
x = data1.drop(['Class'], axis=1)

valid_rows = y.notna()
x = x[valid_rows]
y = y[valid_rows]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

x_train = pd.get_dummies(x_train, drop_first=True)
x_test = pd.get_dummies(x_test, drop_first=True)
x_train, x_test = x_train.align(x_test, join='left', axis=1, fill_value=0)

for col in x_train.columns:
	x_train[col] = pd.to_numeric(x_train[col], errors='coerce')
	x_test[col] = pd.to_numeric(x_test[col], errors='coerce')

print(x_train.isna().sum())
train_medians = x_train.median(numeric_only=True)
x_train = x_train.fillna(train_medians)
x_test = x_test.fillna(train_medians)
print(x_train.isna().sum())
print(x_test.isna().sum())

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

svc_grid = {
	'C': [0.1, 1, 10, 100],
	'kernel': ['linear', 'rbf'],
	'gamma': ['scale', 'auto'],
	'class_weight': [None, 'balanced']
}
svc_cv = GridSearchCV(SVC(random_state=42), svc_grid, cv=5, scoring='f1')
svc_cv.fit(x_train_scaled, y_train)
svc_best = svc_cv.best_estimator_
print("Best SVC model:", svc_best)
y_pred_svc = svc_best.predict(x_test_scaled)
acc_svc = accuracy_score(y_test, y_pred_svc)
print("SVC Accuracy:", acc_svc)
print("SVC Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_svc))
print("SVC Classification Report:")
print(classification_report(y_test, y_pred_svc))

linear_svc_grid = {
	'C': [0.01, 0.1, 1, 10, 100],
	'loss': ['hinge', 'squared_hinge'],
	'max_iter': [5000, 10000],
	'class_weight': [None, 'balanced']
}
linear_svc_cv = GridSearchCV(LinearSVC(random_state=42), linear_svc_grid, cv=5, scoring='f1')
linear_svc_cv.fit(x_train_scaled, y_train)
linear_svc_best = linear_svc_cv.best_estimator_
print("Best LinearSVC model:", linear_svc_best)
y_pred_linear_svc = linear_svc_best.predict(x_test_scaled)
acc_linear_svc = accuracy_score(y_test, y_pred_linear_svc)
print("LinearSVC Accuracy:", acc_linear_svc)
print("LinearSVC Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_linear_svc))
print("LinearSVC Classification Report:")
print(classification_report(y_test, y_pred_linear_svc))
