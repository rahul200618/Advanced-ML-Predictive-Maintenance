# Advanced Machine Learning: Activities & Predictive Maintenance Project

🛡️ **ML Showcase Repository**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-%231E8CBE.svg?logo=xgboost&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Welcome to the **Advanced Machine Learning** showcase repository. This repository features a collection of advanced ML coursework activities alongside a comprehensive capstone project focused on **Predictive Maintenance** (Predictive Machine Failure Analysis).

---

## 📂 Project Structure

```directory
.
├── Activity 1/
│   ├── day3.py          # Auto MPG regression modeling (Ridge, Lasso, Decision Tree Regressors)
│   └── day3.zip         # Compressed activity archive
│
├── Activity 2/
│   ├── day5.py          # Diamond price prediction with target log-transform & PCA regression analysis
│   └── diamonds.csv     # Seaborn diamonds dataset (optional/external)
│
├── Activity 3/
│   ├── day7.py          # Titanic survival classification using SVC & LinearSVC
│   ├── day8.py          # Breast cancer recurrence classification using SVC & LinearSVC
│   ├── day8.zip         # Compressed activity archive
│   └── titanic.csv      # Passenger features and survival outcomes dataset
│
├── Activity 4/
│   ├── day9.py          # Penguin sex prediction (Target Encoding, Random Forest, AdaBoost, XGBoost, ROC-AUC)
│   ├── day9.zip         # Compressed activity archive
│   └── penguins.csv     # Palmer Archipelago penguins dataset
│
├── Advml project/
│   ├── project.py       # Capstone predictive maintenance ML pipeline (Classification, Regression, Unsupervised, Stacked Ensembles)
│   ├── ai4i2020.csv     # Predictive Maintenance Dataset (10,000 synthetic machine tool records)
│   └── outputs_project/ # Saved metrics, evaluation tables, and visualization plots
│
└── README.md            # Repository documentation (this file)
```

---

## 🛠️ Main Project: Predictive Maintenance System (`Advml project/`)

The core showcase of this repository is a comprehensive pipeline designed for machine failure prediction and tool wear analysis, using the **AI4I 2020 Predictive Maintenance Dataset** (representing 10,000 instances of manufacturing machine cycles with 14 features).

### Key Components Implemented:
1. **Exploratory Data Analysis (EDA) & Feature Engineering**:
   - Rename and clean raw features (RPM, Torque, Temperatures, Tool Wear).
   - Engineered advanced physics-based features:
     - `power` (Torque × Rotational Speed converted to Watts).
     - `temp_diff` (Process Temperature - Air Temperature).
     - `wear_torque` (Tool Wear × Torque interaction).
   - Generates 5 key exploratory plots (distribution histograms, correlation heatmaps, target boxplots, failure rates by machine quality type, and RPM vs. Torque scatters).

2. **Supervised Regression (Predicting Tool Wear)**:
   - Compares **Ridge**, **Lasso**, **ElasticNet**, **Random Forest Regressor**, and **Gradient Boosting Regressor**.
   - Performs hyperparameter optimization with 5-Fold Cross-Validation (`GridSearchCV`).
   - Analyzes coefficient regularization paths (L1 sparsity vs. L2 shrinkage).

3. **Principal Component Analysis (PCA)**:
   - Scale-invariant PCA dimensionality reduction.
   - Scree plot generation and cumulative variance tracking (identifies components needed for 95% variance retention).
   - 2D projection and biplot highlighting feature loading vectors.

4. **Supervised Classification (Predicting Machine Failure)**:
   - Evaluates **Support Vector Machines (SVM)**, **Pruned/Unpruned Decision Trees**, **Random Forests**, **XGBoost**, and a **Stacked Ensemble Classifier** (using Random Forest, SVM, and XGBoost feeds into a Logistic Regression meta-learner).
   - Corrects for class imbalance using balanced class weighting and stratified splitting.
   - Plots validation ROC curves comparing all classifiers.

5. **Unsupervised Anomaly Detection & Clustering**:
   - **K-Means Clustering**: Determines optimal $K$ using the elbow method and visualizes clusters in PCA space.
   - **Isolation Forest**: Unsupervised failure detection compared against supervised baselines (quantifying the value of labels).
   - **DBSCAN**: Density-based spatial clustering to detect noise and abnormal machine cycles.

6. **Sub-Failure Mode Diagnostics**:
   - Independent classifiers target specific failure modes: Tool Wear Failure (**TWF**), Heat Dissipation Failure (**HDF**), Power Failure (**PWF**), Overstrain Failure (**OSF**), and Random Failures (**RNF**).
   - Validates physical rules of sub-failures (e.g., verifying HDF rules against temperature-speed thresholds).

### 🧠 Demonstration of ML & Mathematical Concepts:
*   **Linear Algebra Proof (Dot Product Prediction)**: Includes a validation demonstrating that predictions made via manual dot products of the scaling coefficients ($\mathbf{w} \cdot \mathbf{x} + b$) match Scikit-Learn’s `model.predict()` output exactly (to $10^{-10}$ precision).
*   **PCA Eigendecomposition Validation**: Manually computes eigenvalues and covariance matrices to match Sklearn's output, proving mathematical understanding of principal component projection.
*   **Bias-Variance Tradeoff Analysis**: Explores model complexity boundaries by plotting Decision Tree train vs. validation F1-scores across varying depths (pre-pruning) and cost-complexity alpha values (post-pruning).
*   **Regularization Shrinkage Paths**: Plots the shrinkage behavior of weights across L1 (Lasso) and L2 (Ridge) coefficients.

---

## 📊 Project Showcase & Model Performance

Below are the actual performance metrics and key visualizations generated by the predictive maintenance pipeline.

### 📈 Machine Failure Classification Results (Validation Set)

| Model | F1-Score | AUC-ROC | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Stacking (Ensemble)** | **0.6222** | **0.8309** | **0.7179** | **0.5490** |
| Random Forest | 0.6154 | 0.8180 | 0.7000 | 0.5490 |
| XGBoost | 0.6105 | 0.8112 | 0.6591 | 0.5686 |
| Decision Tree | 0.4681 | 0.8035 | 0.3667 | 0.6471 |
| SVM Linear | 0.2305 | 0.8299 | 0.1370 | 0.7255 |

*Note: Stacking Ensemble utilizes Random Forest, SVM Linear, and XGBoost models combined via a Logistic Regression meta-learner, producing the highest validation F1-score.*

### 🎯 Final Held-Out Test Set Performance
*   **Classification (Stacking Ensemble)**:
    *   **F1-Score**: `0.7586`
    *   **AUC-ROC**: `0.9401`
    *   **Precision**: `0.9167`
    *   **Recall**: `0.6471`
*   **Regression (RF Regressor - Tool Wear Prediction)**:
    *   **RMSE**: `60.745` minutes
    *   **$R^2$**: `0.0951`

---

### 🎨 Visual Diagnostics

Here are some key visual insights generated during execution:

#### 1. Classifier ROC Comparison
The Stacking Classifier and XGBoost show excellent AUC-ROC separation on validation data.
![ROC Curves Comparison](Advml%20project/outputs_project/showcase/roc_curves_comparison.png)

#### 2. Feature Interaction Heatmap
Engineered features like `wear_torque` and `temp_diff` show strong correlations with machine failure.
![Correlation Matrix Heatmap](Advml%20project/outputs_project/showcase/correlation_matrix.png)

#### 3. PCA Biplot (Feature Loadings)
Examines the first two principal components showing the directional vectors of engineered features like `power` and `temp_diff`.
![PCA Biplot](Advml%20project/outputs_project/showcase/pca_biplot.png)

#### 4. Final Test Set Confusion Matrix
Shows how clean the predictions are on completely unseen machinery tool states.
![Test Confusion Matrix](Advml%20project/outputs_project/showcase/test_confusion_matrix.png)

---

## 🧪 Activity Lab Summaries

### 🚗 Activity 1: Auto MPG Regression (`Activity 1/day3.py`)
- **Dataset**: Auto MPG dataset.
- **Concepts**: Handling missing values, median/mode imputation, dummy encoding, standard scaling, and training **Ridge**, **Lasso**, and **Decision Tree** models with cross-validation.

### 💎 Activity 2: Diamond Price Prediction with PCA (`Activity 2/day5.py`)
- **Dataset**: Seaborn Diamonds dataset.
- **Concepts**: Price skewness correction (log-transform target), L1/L2 regularized regressions, applying **PCA** to find the 95% variance threshold, and evaluating how regression performance changes on the PCA projection space.

### 🚢 Activity 3: Classification with SVMs (`Activity 3/day7.py` & `day8.py`)
- **Datasets**: Titanic Survival and Breast Cancer Recurrence datasets.
- **Concepts**: Regular expression feature extraction (extracting titles from passenger names), categorical mapping, training **LinearSVC** and **Kernelized SVC (RBF)** with grid search, and managing class imbalance via cost-sensitive learning.

### 🐧 Activity 4: Ensemble Learning (`Activity 4/day9.py`)
- **Dataset**: Palmer Penguins dataset.
- **Concepts**: Target Encoding (binary category representation), multi-model benchmarking (Random Forest vs. AdaBoost vs. XGBoost), and ROC-AUC curve diagnostic plot comparison.

---

## 💻 Tech Stack & Requirements

The scripts are written in Python 3 and utilize modern machine learning libraries:
- **Core Processing**: `numpy`, `pandas`, `scipy`
- **Machine Learning**: `scikit-learn`, `xgboost`, `imbalanced-learn`
- **Visualization**: `matplotlib`, `seaborn`

To install all dependencies, run:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn
```

---

## 🚀 How to Run the Project

To run the main Predictive Maintenance showcase project:
```bash
cd "Advml project"
python project.py
```
This will run the full pipeline, print metrics to the console, and automatically output plots and summary reports inside the `outputs_project/` folder.
