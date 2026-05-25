import pandas as pd 
import numpy as np  
from sklearn.model_selection import train_test_split, GridSearchCV  
from sklearn.linear_model import Ridge, Lasso, ElasticNet 
from sklearn.preprocessing import StandardScaler  
from sklearn.metrics import mean_squared_error, r2_score  
from sklearn.impute import SimpleImputer 


# === Data Loading & Cleaning ===
# Read raw dataset and inspect basic structure.
data = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv")
data.info() 
print(data.head(5))

# Remove duplicate rows and check missing values.
data1 = data.drop_duplicates() 
print(data1.isna().sum()) 


# Split features and target.
y = data1['price']  
x = data1.drop('price', axis=1)

# Train-test split.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
x_train = x_train.copy()
x_test = x_test.copy()
print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)


# Identify numeric and categorical columns.
num_cols = x_train.select_dtypes(include=np.number).columns  
cat_cols = x_train.select_dtypes(exclude=np.number).columns  


# Impute missing values.
num_imputer = SimpleImputer(strategy='median') 
cat_imputer = SimpleImputer(strategy='most_frequent')

x_train[num_cols] = num_imputer.fit_transform(x_train[num_cols])
x_train[cat_cols] = cat_imputer.fit_transform(x_train[cat_cols])
x_test[num_cols] = num_imputer.transform(x_test[num_cols])
x_test[cat_cols] = cat_imputer.transform(x_test[cat_cols])


# Convert categorical columns to numeric and align train/test feature spaces.
x_train = pd.get_dummies(x_train, columns=cat_cols, drop_first=True)
x_test = pd.get_dummies(x_test, columns=cat_cols, drop_first=True)
x_train, x_test = x_train.align(x_test, join='left', axis=1, fill_value=0)



# Scale numeric features for regularized linear models.
scaler = StandardScaler()
x_train[num_cols] = scaler.fit_transform(x_train[num_cols])
x_test[num_cols] = scaler.transform(x_test[num_cols])
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


# Log-transform target to reduce skew.
y_train = np.log1p(y_train)
y_test = np.log1p(y_test)


# Plot target distribution.
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))
sns.histplot(y_train, kde=True)
plt.title('Distribution of Sale Price')
plt.xlabel('Sale Price')
plt.ylabel('Frequency')
plt.show()


# Models and hyperparameter grids.
models = {
    'Ridge': (Ridge(random_state=42), {'alpha': [1.0, 10, 50, 100]}),
    'Lasso': (Lasso(random_state=42), {'alpha': [0.1, 1.0, 10.0]}),
    'ElasticNet': (ElasticNet(random_state=42),
                   {'alpha': [0.1, 1.0, 10.0],
                    'l1_ratio': [0.5, 0.7, 0.8]})
}
for name, (model, params) in models.items():
    # Run Grid Search
    grid = GridSearchCV(model, params, cv=5, scoring='r2')
    grid.fit(x_train_scaled, y_train)
    
    # Get the best model and predict
    best_mod = grid.best_estimator_
    pred_test = best_mod.predict(x_test_scaled)
    
    # Calculate scores
    te_r2 = r2_score(y_test, pred_test)
    te_mse = mean_squared_error(y_test, pred_test)
    
    print(f"{name} ")
    print(f"Test R2 Score: {te_r2:.3f}")
    print(f"Test MSE: {te_mse:.2e}")

 

#PCA for dimensionality reduction
from sklearn.decomposition import PCA

pca = PCA(n_components=0.95)  # Retain 95% of variance
x_train_pca = pca.fit_transform(x_train_scaled)
x_test_pca = pca.transform(x_test_scaled)

print(f"Original number of features: {x_train_scaled.shape[1]}")
print(f"Reduced number of features after PCA: {x_train_pca.shape[1]}")


# Re-run the same model tuning on PCA-transformed features.
models = {
    'Ridge': (Ridge(random_state=42), {'alpha': [1.0, 10, 50, 100]}),
    'Lasso': (Lasso(random_state=42), {'alpha': [0.1, 1.0, 10.0]}),
    'ElasticNet': (ElasticNet(random_state=42),
                   {'alpha': [0.1, 1.0, 10.0],
                    'l1_ratio': [0.5, 0.7, 0.8]})
}
for name, (model, params) in models.items():
    # Run Grid Search
    grid = GridSearchCV(model, params, cv=5, scoring='r2')
    grid.fit(x_train_pca, y_train)
    
    # Get the best model and predict
    best_mod = grid.best_estimator_
    pred_test = best_mod.predict(x_test_pca)
    
    # Calculate scores
    te_r2 = r2_score(y_test, pred_test)
    te_mse = mean_squared_error(y_test, pred_test)
    
    print(f"{name} ")
    print(f"Test R2 Score: {te_r2:.3f}")
    print(f"Test MSE: {te_mse:.2e}")
