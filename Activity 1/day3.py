import pandas as pd 
import numpy as np  
from sklearn.model_selection import train_test_split, GridSearchCV  
from sklearn.linear_model import Ridge, Lasso, ElasticNet 
from sklearn.preprocessing import StandardScaler  
from sklearn.metrics import mean_squared_error, r2_score  
from sklearn.impute import SimpleImputer 
from sklearn.tree import DecisionTreeRegressor 

# === Data Loading & Cleaning ===
url = "https://raw.githubusercontent.com/selva86/datasets/master/Auto.csv"
data = pd.read_csv(url)
data = data.replace('?', np.nan)

if 'horsepower' in data.columns:
	data['horsepower'] = pd.to_numeric(data['horsepower'], errors='coerce')
if 'car name' in data.columns:
	data = data.drop(columns=['car name'])

data = data.dropna()
data.info() 
print(data.head(5))
data1 = data.drop_duplicates() 
print(data1.isna().sum()) 

# === Feature/Target Split Train/Test Split ===
y = data1['mpg']  
x = data1.drop('mpg', axis=1)  
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(x_train.shape)  
print(x_test.shape)  
print(y_train.shape) 
print(y_test.shape)   

# === Missing Value Imputation ===
num_cols = x_train.select_dtypes(include=np.number).columns  
cat_cols = x_train.select_dtypes(exclude=np.number).columns  
num_imputer = SimpleImputer(strategy='median') 
cat_imputer = SimpleImputer(strategy='most_frequent') 
x_train[num_cols] = num_imputer.fit_transform(x_train[num_cols])
x_train[cat_cols] = cat_imputer.fit_transform(x_train[cat_cols])
x_test[num_cols] = num_imputer.transform(x_test[num_cols])
x_test[cat_cols] = cat_imputer.transform(x_test[cat_cols])
print(x_train.isna().sum()) 
print(x_test.isna().sum())  

# === Categorical Encoding ===
x_train = pd.get_dummies(x_train, drop_first=True)
x_test = pd.get_dummies(x_test, drop_first=True)
x_train, x_test = x_train.align(x_test, join='left', axis=1, fill_value=0)

# === Feature Scaling ===
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# === Ridge Regression with Cross-Validation ===
ridge_grid = {'alpha': [0.1, 1, 10, 20, 50, 100]}
ridge_cv = GridSearchCV(Ridge(), ridge_grid, cv=5)
ridge_cv.fit(x_train, y_train)
ridge_best = ridge_cv.best_estimator_
print("Best Ridge model:", ridge_best)
y_pred_ridge = ridge_best.predict(x_test)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
print("Ridge Regression MSE:", mse_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)
print("Ridge Regression R^2 Score:", r2_ridge)

# === Lasso Regression with Cross-Validation ===
lasso_grid = {'alpha': [0.1, 1, 10, 20, 50, 100]}
lasso_cv = GridSearchCV(Lasso(), lasso_grid, cv=5)
lasso_cv.fit(x_train, y_train)
lasso_best = lasso_cv.best_estimator_
print("Best Lasso model:", lasso_best)
y_pred_lasso = lasso_best.predict(x_test)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
print("Lasso Regression MSE:", mse_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)
print("Lasso Regression R^2 Score:", r2_lasso)

# === Decision Tree Regression ===

dt = GridSearchCV(DecisionTreeRegressor(),{
"max_depth": [4, 6, 8, 10, 12, 15, 20, None],
"min_samples_split": [2, 5, 10, 20],
"min_samples_leaf": [1, 2, 4, 8],
"max_features": [None, "sqrt", "log2"]},cv=5) 
dt_best = dt.fit(x_train, y_train) 
dt_best = dt.best_estimator_ 
print(dt_best) #print the best model

y_pred_dt = dt_best.predict(x_test) #predict is used to make predictions on the test data using the best model found by GridSearchCV.

mse_dt = mean_squared_error(y_test, y_pred_dt) #mean_squared_error is used to calculate the mean squared error between the true values and the predicted values.
print("Mean Squared Error:",mse_dt)

r2_dt = r2_score(y_test, y_pred_dt) #r2_score is used to calculate the R-squared score between the true values and the predicted values.
print("R-squared Score:",r2_dt)
