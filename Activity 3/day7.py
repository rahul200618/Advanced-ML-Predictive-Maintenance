import pandas as pd 
import numpy as np  
from sklearn.model_selection import train_test_split, GridSearchCV  
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler  
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("titanic.csv")
data.info() 
print(data.head(5))

# Remove duplicate rows and check missing values.
data1 = data.drop_duplicates() 
print(data1.isna().sum()) 

y = data1['Survived']  
x = data1.drop('Survived', axis=1)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

x_train["Name"]=x_train.Name.str.extract(r'([A-Za-z]+)\.')
x_test["Name"]=x_test.Name.str.extract(r'([A-Za-z]+)\.')

x_train["Title"]=x_train["Name"]
x_test["Title"]=x_test["Name"]

x_train["Title"] = x_train["Title"].replace(['Mlle', 'Ms', 'Mme', 'Lady', 'Dr', 'Major', 'Col', 'Rev', 'Capt', 'Countess', 'Jonkheer', 'Don', 'Sir', 'Dona'], 'Other')
x_test["Title"] = x_test["Title"].replace(['Mlle', 'Ms', 'Mme', 'Lady', 'Dr', 'Major', 'Col', 'Rev', 'Capt', 'Countess', 'Jonkheer', 'Don', 'Sir', 'Dona'], 'Other')

x_train["Title"] = x_train["Title"].map({'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Other': 4})
x_test["Title"] = x_test["Title"].map({'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Other': 4})
print(x_train["Name"])

x_train["sex"] = x_train["Sex"].map({"male": 0, "female": 1})
x_test["sex"] = x_test["Sex"].map({"male": 0, "female": 1})
print(x_train["sex"])
# Identify numeric and categorical columns.
num_cols = x_train.select_dtypes(include=np.number).columns  
cat_cols = x_train.select_dtypes(exclude=np.number).columns  

median_age = x_train['Age'].median()
x_train['Age'] = x_train['Age'].fillna(median_age)
x_test['Age'] = x_test['Age'].fillna(median_age)

x_train['Embarked'] = x_train['Embarked'].fillna("S")
x_test['Embarked'] = x_test['Embarked'].fillna("S")

x_train['Embarked'] = x_train['Embarked'].map({"S": 0, "C": 1, "Q": 2})
x_test['Embarked'] = x_test['Embarked'].map({"S": 0, "C": 1, "Q": 2})

x_train['family'] = x_train['SibSp'] + x_train['Parch']
x_test['family'] = x_test['SibSp'] + x_test['Parch']

x_train['age_group'] = pd.cut(x_train['Age'], bins=[0, 12, 18, 35, 60, np.inf], labels=[0, 1, 2, 3, 4])
x_test['age_group'] = pd.cut(x_test['Age'], bins=[0, 12, 18, 35, 60, np.inf], labels=[0, 1, 2, 3, 4])

x_train['Title'] = x_train['Title'].fillna(4)
x_test['Title'] = x_test['Title'].fillna(4)
x_train['sex'] = x_train['sex'].fillna(0)
x_test['sex'] = x_test['sex'].fillna(0)
x_train['Embarked'] = x_train['Embarked'].fillna(0)
x_test['Embarked'] = x_test['Embarked'].fillna(0)

x_train['age_group'] = x_train['age_group'].astype(int)
x_test['age_group'] = x_test['age_group'].astype(int)

x_train = x_train[['Title', 'sex', 'family', 'age_group', 'Embarked']]
x_test = x_test[['Title', 'sex', 'family', 'age_group', 'Embarked']]

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

svc_grid = {
	'C': [0.1, 1, 10, 100],
	'kernel': ['linear', 'rbf'],
	'gamma': ['scale', 'auto']
}
svc_cv = GridSearchCV(SVC(random_state=42), svc_grid, cv=5, scoring='accuracy')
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
	'max_iter': [5000, 10000]
}
linear_svc_cv = GridSearchCV(LinearSVC(random_state=42), linear_svc_grid, cv=5, scoring='accuracy')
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
