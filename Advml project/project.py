# ── CELL 0: Install & Imports ──────────────────────────────────────────────
import numpy as np
import pandas as pd
import os
from datetime import datetime
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Preprocessing
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, learning_curve, KFold)
from sklearn.pipeline import Pipeline

# Regression models
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Classification models
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               StackingClassifier, IsolationForest)
from xgboost import XGBClassifier

# Dimensionality reduction
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN

# Metrics
from sklearn.metrics import (mean_squared_error, r2_score,
                              classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve,
                              f1_score, ConfusionMatrixDisplay, auc, log_loss)

# Imbalanced learning
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Scipy
from scipy.stats import randint, uniform

print("✓ All libraries loaded successfully")

# ── Output saving setup ──
run_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_dir = os.path.join('outputs_project', f'run_{run_stamp}')
os.makedirs(output_dir, exist_ok=True)
print(f"✓ Outputs will be saved to: {output_dir}")

_plot_counter = 0
_orig_show = plt.show

def _show_and_save(*args, **kwargs):
    global _plot_counter
    _plot_counter += 1
    fig = plt.gcf()
    fig_path = os.path.join(output_dir, f'plot_{_plot_counter:02d}.png')
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    _orig_show(*args, **kwargs)

plt.show = _show_and_save


# ── CELL 1: Load & Inspect Data ────────────────────────────────────────────
# If running in Colab, upload the CSV first or mount Google Drive:
# from google.colab import files; files.upload()

df = pd.read_csv('ai4i2020.csv')   # adjust filename if needed

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\n── Target: Machine failure distribution ──")
print(df['Machine failure'].value_counts())
print(f"Failure rate: {df['Machine failure'].mean()*100:.2f}%")

print("\n── Sub-failure mode counts ──")
sub_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
for m in sub_modes:
    print(f"  {m}: {df[m].sum()} cases ({df[m].mean()*100:.2f}%)")


# ── CELL 2: EDA ────────────────────────────────────────────────────────────
# Rename columns for convenience
df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('[', '').str.replace(']', '')
df.rename(columns={
    'Air_temperature_K': 'air_temp',
    'Process_temperature_K': 'proc_temp',
    'Rotational_speed_rpm': 'rpm',
    'Torque_Nm': 'torque',
    'Tool_wear_min': 'tool_wear',
    'Machine_failure': 'failure',
    'Type': 'type'
}, inplace=True)

# ── Feature engineering ──
df['power'] = df['torque'] * (df['rpm'] * 2 * np.pi / 60)   # Watts
df['temp_diff'] = df['proc_temp'] - df['air_temp']            # K
df['wear_torque'] = df['tool_wear'] * df['torque']            # OSF feature

print("Engineered features: power, temp_diff, wear_torque")
print(df[['power', 'temp_diff', 'wear_torque']].describe())

# ── Plot 1: Feature distributions ──
cont_feats = ['air_temp', 'proc_temp', 'rpm', 'torque', 'tool_wear', 'power']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feat in zip(axes.flatten(), cont_feats):
    ax.hist(df[feat], bins=50, edgecolor='white', linewidth=0.3, color='steelblue', alpha=0.8)
    ax.set_title(feat, fontsize=12)
    ax.set_xlabel(feat); ax.set_ylabel('Count')
plt.suptitle('Feature distributions', fontsize=14, y=1.01)
plt.tight_layout(); plt.show()

# ── Plot 2: Correlation heatmap ──
num_cols = ['air_temp','proc_temp','rpm','torque','tool_wear','power','temp_diff','wear_torque','failure']
plt.figure(figsize=(10, 8))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, cbar_kws={'shrink':0.8})
plt.title('Correlation matrix — notice air_temp ↔ proc_temp and wear_torque ↔ failure', fontsize=12)
plt.tight_layout(); plt.show()

# ── Plot 3: Boxplots by failure ──
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feat in zip(axes.flatten(), cont_feats):
    df.boxplot(column=feat, by='failure', ax=ax)
    ax.set_title(feat); ax.set_xlabel('Machine failure (0=No, 1=Yes)')
plt.suptitle('Sensor readings by failure label', fontsize=14)
plt.tight_layout(); plt.show()

# ── Plot 4: Failure rate by product type ──
fig, ax = plt.subplots(figsize=(6, 4))
fail_by_type = df.groupby('type')['failure'].agg(['sum', 'count'])
fail_by_type['rate'] = fail_by_type['sum'] / fail_by_type['count'] * 100
fail_by_type['rate'].plot(kind='bar', ax=ax, color=['#4878D0','#EE854A','#6ACC65'], edgecolor='white')
ax.set_title('Failure rate by product type (L / M / H)'); ax.set_ylabel('Failure rate (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout(); plt.show()

# ── Plot 5: Torque vs RPM colored by failure ──
plt.figure(figsize=(8, 5))
colors = df['failure'].map({0: 'steelblue', 1: 'crimson'})
plt.scatter(df['rpm'], df['torque'], c=colors, alpha=0.3, s=10)
plt.xlabel('Rotational speed [rpm]'); plt.ylabel('Torque [Nm]')
plt.title('RPM vs Torque — red = failure')
from matplotlib.patches import Patch
plt.legend(handles=[Patch(color='steelblue', label='No failure'),
                     Patch(color='crimson', label='Failure')])
plt.tight_layout(); plt.show()

# ── CELL 3: Data Prep For Modeling ────────────────────────────────────────
df_model = df.copy()
df_model = pd.get_dummies(df_model, columns=['type'], drop_first=False)

drop_cols = ['failure', 'tool_wear', 'wear_torque', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'UDI', 'Product_ID']
feature_cols = [c for c in df_model.columns if c not in drop_cols]

X = df_model[feature_cols]
y_clf = df_model['failure'].astype(int)
y_reg = df_model['tool_wear']

X_tmp, X_test, y_clf_tmp, y_clf_test, y_reg_tmp, y_reg_test = train_test_split(
    X, y_clf, y_reg, test_size=0.15, random_state=42, stratify=y_clf
)
X_train, X_val, y_clf_train, y_clf_val, y_reg_train, y_reg_val = train_test_split(
    X_tmp, y_clf_tmp, y_reg_tmp, test_size=0.15 / 0.85, random_state=42, stratify=y_clf_tmp
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print('Data prep complete:', X_train_s.shape, X_val_s.shape, X_test_s.shape)

# ── CELL 4: Ridge / Lasso / ElasticNet Regression ─────────────────────────
cv5 = KFold(n_splits=5, shuffle=True, random_state=42)

alphas = [0.001, 0.01, 0.1, 1, 10, 50, 100, 500]

# ── Ridge ──
ridge_cv = GridSearchCV(Ridge(), {'alpha': alphas}, cv=cv5,
                         scoring='neg_mean_squared_error', n_jobs=-1)
ridge_cv.fit(X_train_s, y_reg_train)
best_ridge = ridge_cv.best_estimator_
print(f"Ridge best α: {ridge_cv.best_params_['alpha']}")

# ── Lasso ──
lasso_cv = GridSearchCV(Lasso(max_iter=10000), {'alpha': alphas}, cv=cv5,
                         scoring='neg_mean_squared_error', n_jobs=-1)
lasso_cv.fit(X_train_s, y_reg_train)
best_lasso = lasso_cv.best_estimator_
print(f"Lasso best α: {lasso_cv.best_params_['alpha']}")

# ── ElasticNet ──
en_params = {'alpha': alphas, 'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]}
en_cv = GridSearchCV(ElasticNet(max_iter=10000), en_params, cv=cv5,
                      scoring='neg_mean_squared_error', n_jobs=-1)
en_cv.fit(X_train_s, y_reg_train)
best_en = en_cv.best_estimator_
print(f"ElasticNet best α: {en_cv.best_params_['alpha']}, l1_ratio: {en_cv.best_params_['l1_ratio']}")

# ── Evaluation ──
def reg_report(name, model, X, y):
    pred = model.predict(X)
    mse  = mean_squared_error(y, pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y, pred)
    print(f"{name:<15} MSE={mse:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")
    return rmse, r2

print("\n── Validation metrics ──")
rmse_r, r2_r = reg_report("Ridge",       best_ridge, X_val_s, y_reg_val)
rmse_l, r2_l = reg_report("Lasso",       best_lasso, X_val_s, y_reg_val)
rmse_e, r2_e = reg_report("ElasticNet",  best_en,    X_val_s, y_reg_val)

# ── Non-linear regression models ──
rf_reg = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
rf_reg.fit(X_train, y_reg_train)
rmse_rf, r2_rf = reg_report("RF Regressor", rf_reg, X_val, y_reg_val)

gbr_reg = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)
gbr_reg.fit(X_train, y_reg_train)
rmse_gbr, r2_gbr = reg_report("GB Regressor", gbr_reg, X_val, y_reg_val)

# ── Baseline (mean predictor) ──
baseline_pred = np.full_like(y_reg_val, y_reg_train.mean(), dtype=float)
baseline_mse = mean_squared_error(y_reg_val, baseline_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_r2 = r2_score(y_reg_val, baseline_pred)
print(f"Mean Baseline   MSE={baseline_mse:.2f}  RMSE={baseline_rmse:.2f}  R²={baseline_r2:.4f}")

reg_candidates = {
    'Ridge': (best_ridge, rmse_r, r2_r, True),
    'Lasso': (best_lasso, rmse_l, r2_l, True),
    'ElasticNet': (best_en, rmse_e, r2_e, True),
    'RF Regressor': (rf_reg, rmse_rf, r2_rf, False),
    'GB Regressor': (gbr_reg, rmse_gbr, r2_gbr, False),
}
best_reg_name, (best_reg_model, best_reg_rmse, best_reg_r2, best_reg_uses_scaled) = min(
    reg_candidates.items(), key=lambda kv: kv[1][1]
)
print(f"Best regression model on validation: {best_reg_name} (RMSE={best_reg_rmse:.2f}, R²={best_reg_r2:.4f})")

# ── Coefficient path plot ──
alphas_path = np.logspace(-3, 3, 100)
coef_ridge = np.array([Ridge(alpha=a).fit(X_train_s, y_reg_train).coef_ for a in alphas_path])
coef_lasso = np.array([Lasso(alpha=a, max_iter=10000).fit(X_train_s, y_reg_train).coef_ for a in alphas_path])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for i, name in enumerate(feature_cols[:6]):   # show first 6 features
    axes[0].plot(np.log10(alphas_path), coef_ridge[:, i], label=name)
    axes[1].plot(np.log10(alphas_path), coef_lasso[:, i], label=name)
axes[0].set_title('Ridge — coefficient paths'); axes[0].set_xlabel('log10(α)'); axes[0].legend(fontsize=8)
axes[1].set_title('Lasso — coefficient paths (sparsity)'); axes[1].set_xlabel('log10(α)'); axes[1].legend(fontsize=8)
for ax in axes: ax.axhline(0, color='gray', lw=0.5, ls='--')
plt.tight_layout(); plt.show()

# ── RMSE comparison ──
plt.figure(figsize=(7, 4))
reg_names = ['Baseline', 'Ridge', 'Lasso', 'ElasticNet', 'RF Reg', 'GB Reg']
reg_rmses = [baseline_rmse, rmse_r, rmse_l, rmse_e, rmse_rf, rmse_gbr]
reg_colors = ['#9E9E9E', '#4878D0', '#EE854A', '#6ACC65', '#D65F5F', '#956CB4']
plt.bar(reg_names, reg_rmses, color=reg_colors, edgecolor='white')
plt.ylabel('RMSE (tool wear minutes)'); plt.title('Regression model comparison')
plt.xticks(rotation=20)
plt.tight_layout(); plt.show()



# ── CELL 5: PCA ────────────────────────────────────────────────────────────
pca_full = PCA().fit(X_train_s)

# ── Scree + cumulative variance ──
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(range(1, len(pca_full.explained_variance_ratio_)+1),
            pca_full.explained_variance_ratio_, color='steelblue', edgecolor='white')
axes[0].set_xlabel('Principal component'); axes[0].set_ylabel('Explained variance ratio')
axes[0].set_title('Scree plot')

cumvar = np.cumsum(pca_full.explained_variance_ratio_)
axes[1].plot(range(1, len(cumvar)+1), cumvar*100, 'o-', color='steelblue')
axes[1].axhline(95, color='red', ls='--', label='95%')
axes[1].set_xlabel('n components'); axes[1].set_ylabel('Cumulative variance (%)')
axes[1].set_title('Cumulative explained variance'); axes[1].legend()
plt.tight_layout(); plt.show()

n95 = np.argmax(cumvar >= 0.95) + 1
print(f"Components to retain 95% variance: {n95}")

# ── 2D projection ──
pca2 = PCA(n_components=2).fit(X_train_s)
Z_train = pca2.transform(X_train_s)
Z_test  = pca2.transform(X_test_s)

plt.figure(figsize=(8, 5))
colors = ['steelblue' if y == 0 else 'crimson' for y in y_clf_train]
plt.scatter(Z_train[:, 0], Z_train[:, 1], c=colors, alpha=0.25, s=10)
plt.xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% var)')
plt.ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% var)')
plt.title('PCA 2D projection — blue=no failure, red=failure')
from matplotlib.patches import Patch
plt.legend(handles=[Patch(color='steelblue', label='No failure'),
                     Patch(color='crimson', label='Failure')])
plt.tight_layout(); plt.show()

# ── Biplot — feature loadings ──
loadings = pca2.components_.T
plt.figure(figsize=(8, 6))
for i, feat in enumerate(feature_cols):
    plt.arrow(0, 0, loadings[i, 0]*3, loadings[i, 1]*3,
              head_width=0.05, head_length=0.03, fc='darkred', ec='darkred')
    plt.text(loadings[i, 0]*3.2, loadings[i, 1]*3.2, feat, fontsize=9)
plt.xlim(-4, 4); plt.ylim(-4, 4)
plt.axhline(0, color='gray', lw=0.5); plt.axvline(0, color='gray', lw=0.5)
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title('PCA biplot — feature loadings')
plt.tight_layout(); plt.show()



# ── CELL 6: SVM Classification ─────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── SVM Linear ──
svm_lin_cv = GridSearchCV(
    SVC(kernel='linear', class_weight='balanced', probability=True),
    {'C': [0.01, 0.1, 1, 10, 100]},
    cv=skf, scoring='f1', n_jobs=-1, verbose=0)
svm_lin_cv.fit(X_train_s, y_clf_train)
svm_lin = svm_lin_cv.best_estimator_
print(f"SVM Linear best C: {svm_lin_cv.best_params_['C']}")

# ── Evaluation helper ──
def clf_report(name, model, X, y, ax=None):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    print(f"\n── {name} ──")
    print(classification_report(y, pred, target_names=['No failure', 'Failure']))
    auc_val = roc_auc_score(y, prob)
    f1 = f1_score(y, pred)
    print(f"AUC-ROC: {auc_val:.4f}  |  F1: {f1:.4f}")
    if ax:
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})')
    return auc_val, f1

fig, ax = plt.subplots(figsize=(7, 5))
auc_lin, f1_lin = clf_report("SVM Linear", svm_lin, X_val_s, y_clf_val, ax)
ax.plot([0,1],[0,1],'--',color='gray'); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title('ROC Curves — SVM'); ax.legend(); plt.tight_layout(); plt.show()

# ── Confusion matrices ──
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_estimator(svm_lin, X_val_s, y_clf_val,
                                       display_labels=['No failure','Failure'],
                                       cmap='Blues', ax=ax)
ax.set_title('SVM Linear')
plt.tight_layout(); plt.show()



# ── CELL 7: Decision Tree + Regularization ────────────────────────────────

# ── Unpruned (overfit) ──
dt_full = DecisionTreeClassifier(random_state=42, class_weight='balanced')
dt_full.fit(X_train_s, y_clf_train)
print(f"Unpruned tree depth: {dt_full.get_depth()}, leaves: {dt_full.get_n_leaves()}")
print(f"Train F1: {f1_score(y_clf_train, dt_full.predict(X_train_s)):.4f}")
print(f"Val   F1: {f1_score(y_clf_val,   dt_full.predict(X_val_s)):.4f}  ← overfitting!")

# ── Validation curve vs max_depth ──
depths = range(1, 20)
train_f1, val_f1 = [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, class_weight='balanced', random_state=42)
    dt.fit(X_train_s, y_clf_train)
    train_f1.append(f1_score(y_clf_train, dt.predict(X_train_s)))
    val_f1.append(f1_score(y_clf_val,   dt.predict(X_val_s)))

plt.figure(figsize=(8, 4))
plt.plot(depths, train_f1, 'o-', label='Train F1', color='steelblue')
plt.plot(depths, val_f1,   'o-', label='Val F1',   color='crimson')
plt.xlabel('max_depth'); plt.ylabel('F1 score')
plt.title('Validation curve — Decision Tree depth (bias-variance tradeoff)')
plt.legend(); plt.tight_layout(); plt.show()

# ── Pre-pruning with GridSearchCV ──
dt_cv = GridSearchCV(
    DecisionTreeClassifier(class_weight='balanced', random_state=42),
    {'max_depth': range(2, 12), 'min_samples_leaf': [5, 10, 20, 30]},
    cv=skf, scoring='f1', n_jobs=-1)
dt_cv.fit(X_train_s, y_clf_train)
best_dt = dt_cv.best_estimator_
print(f"\nBest DT: depth={dt_cv.best_params_['max_depth']}, leaf={dt_cv.best_params_['min_samples_leaf']}")
print(f"Val F1:  {f1_score(y_clf_val, best_dt.predict(X_val_s)):.4f}")

# ── Post-pruning with ccp_alpha ──
path = DecisionTreeClassifier(class_weight='balanced', random_state=42)\
       .cost_complexity_pruning_path(X_train_s, y_clf_train)
ccp_alphas = path.ccp_alphas[:-1]

ccp_train, ccp_val = [], []
for alpha in ccp_alphas:
    dt = DecisionTreeClassifier(ccp_alpha=alpha, class_weight='balanced', random_state=42)
    dt.fit(X_train_s, y_clf_train)
    ccp_train.append(f1_score(y_clf_train, dt.predict(X_train_s)))
    ccp_val.append(f1_score(y_clf_val,   dt.predict(X_val_s)))

plt.figure(figsize=(8, 4))
plt.plot(ccp_alphas, ccp_train, 'o-', label='Train F1', ms=3)
plt.plot(ccp_alphas, ccp_val,   'o-', label='Val F1',   ms=3)
plt.xlabel('ccp_alpha'); plt.ylabel('F1'); plt.title('Post-pruning — cost complexity')
plt.legend(); plt.tight_layout(); plt.show()

best_alpha = ccp_alphas[np.argmax(ccp_val)]
dt_pruned = DecisionTreeClassifier(ccp_alpha=best_alpha, class_weight='balanced', random_state=42)
dt_pruned.fit(X_train_s, y_clf_train)
print(f"Post-pruned DT best ccp_alpha: {best_alpha:.5f}")

# ── Feature importances ──
feat_imp = pd.Series(best_dt.feature_importances_, index=feature_cols).sort_values(ascending=False)
plt.figure(figsize=(8, 4))
feat_imp.plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Decision Tree — feature importances'); plt.ylabel('Importance')
plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.show()



# ── CELL 8: Ensemble Learning ──────────────────────────────────────────────
neg_pos_ratio = int((y_clf_train == 0).sum() / (y_clf_train == 1).sum())

# ── Random Forest ──
rf_cv = RandomizedSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42),
    {'n_estimators': randint(100, 400), 'max_depth': randint(3, 12),
     'min_samples_leaf': randint(2, 15)},
    n_iter=30, cv=skf, scoring='f1', n_jobs=-1, random_state=42)
rf_cv.fit(X_train_s, y_clf_train)
best_rf = rf_cv.best_estimator_
print("RF best params:", rf_cv.best_params_)

# ── XGBoost ──
xgb_cv = RandomizedSearchCV(
    XGBClassifier(scale_pos_weight=neg_pos_ratio, eval_metric='logloss',
                  use_label_encoder=False, random_state=42),
    {'n_estimators': randint(100, 400), 'max_depth': randint(3, 8),
     'learning_rate': uniform(0.01, 0.2), 'subsample': uniform(0.7, 0.3)},
    n_iter=30, cv=skf, scoring='f1', n_jobs=-1, random_state=42)
xgb_cv.fit(X_train_s, y_clf_train)
best_xgb = xgb_cv.best_estimator_
print("XGB best params:", xgb_cv.best_params_)

# ── Stacking ──
stack_clf = StackingClassifier(
    estimators=[('rf', best_rf), ('svm', svm_lin), ('xgb', best_xgb)],
    final_estimator=Ridge(),   # meta-learner
    cv=5, passthrough=False)
# Use logistic as meta since output is binary
from sklearn.linear_model import LogisticRegression
stack_clf = StackingClassifier(
    estimators=[('rf', best_rf), ('svm', svm_lin), ('xgb', best_xgb)],
    final_estimator=LogisticRegression(),
    cv=5)
stack_clf.fit(X_train_s, y_clf_train)

# ── All models summary ──
all_models = {
    'SVM Linear': svm_lin,
    'Decision Tree': best_dt, 'Random Forest': best_rf,
    'XGBoost': best_xgb, 'Stacking': stack_clf
}

results = []
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0,1],[0,1],'--',color='lightgray')

for name, model in all_models.items():
    pred = model.predict(X_val_s)
    prob = model.predict_proba(X_val_s)[:, 1]
    auc_val = roc_auc_score(y_clf_val, prob)
    f1 = f1_score(y_clf_val, pred)
    from sklearn.metrics import precision_score, recall_score
    prec = precision_score(y_clf_val, pred)
    rec  = recall_score(y_clf_val, pred)
    results.append({'Model': name, 'F1': round(f1,4), 'AUC-ROC': round(auc_val,4),
                    'Precision': round(prec,4), 'Recall': round(rec,4)})
    fpr, tpr, _ = roc_curve(y_clf_val, prob)
    ax.plot(fpr, tpr, label=f'{name} ({auc_val:.3f})')

ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title('ROC curves — all models')
ax.legend(fontsize=9); plt.tight_layout(); plt.show()

results_df = pd.DataFrame(results).sort_values('F1', ascending=False)
print("\n── Final Model Comparison (Validation Set) ──")
print(results_df)
results_df.to_csv(os.path.join(output_dir, 'validation_model_comparison.csv'), index=False)




# ── CELL 9: Unsupervised ML ────────────────────────────────────────────────

# ── K-Means elbow ──
inertia = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_train_s)
    inertia.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, 'o-', color='steelblue')
plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('K-Means elbow method')
plt.tight_layout(); plt.show()

# ── K=3 clusters — check failure rates ──
km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = km3.fit_predict(X_train_s)
cluster_df = pd.DataFrame({'cluster': clusters, 'failure': y_clf_train})
print("Failure rate per cluster:")
print(cluster_df.groupby('cluster')['failure'].agg(['sum','count','mean']))

# ── PCA 2D — colored by cluster ──
plt.figure(figsize=(8, 5))
cmap3 = ['#4878D0','#EE854A','#6ACC65']
for c in range(3):
    mask = clusters == c
    plt.scatter(Z_train[mask, 0], Z_train[mask, 1], c=cmap3[c],
                alpha=0.3, s=10, label=f'Cluster {c}')
plt.xlabel('PC1'); plt.ylabel('PC2')
plt.title('K-Means clusters in PCA space'); plt.legend()
plt.tight_layout(); plt.show()

# ── Isolation Forest ──
iso = IsolationForest(contamination=0.04, random_state=42, n_estimators=200)
iso.fit(X_train_s)
iso_pred_val = iso.predict(X_val_s)
iso_pred_val = np.where(iso_pred_val == -1, 1, 0)   # -1 → anomaly → failure
iso_f1 = f1_score(y_clf_val, iso_pred_val)
iso_auc = roc_auc_score(y_clf_val, -iso.score_samples(X_val_s))
print(f"\nIsolation Forest (unsupervised) → F1: {iso_f1:.4f}  AUC: {iso_auc:.4f}")
print(f"Best supervised model F1:           {results_df.iloc[0]['F1']}")
print(f"Value of labels (F1 delta):         {results_df.iloc[0]['F1'] - iso_f1:.4f}")

# ── DBSCAN ──
db = DBSCAN(eps=1.5, min_samples=5)
db_labels = db.fit_predict(X_val_s)
n_anomalies = (db_labels == -1).sum()
print(f"\nDBSCAN anomalies detected: {n_anomalies} out of {len(db_labels)}")
db_pred = np.where(db_labels == -1, 1, 0)
print(f"DBSCAN F1: {f1_score(y_clf_val, db_pred):.4f}")



# ── CELL 10: Sub-failure Mode Analysis (Bonus) ────────────────────────────
sub_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

print("── Sub-failure mode classification ──\n")
sub_results = []

for mode in sub_modes:
    if mode not in df_model.columns:
        print(f"{mode}: not found — skipping"); continue
    y_sub = df_model[mode].values
    # Use same train/test indices — rebuild
    _, y_sub_test = train_test_split(y_sub, test_size=0.15, random_state=42)
    y_sub_tmp, _ = train_test_split(y_sub, test_size=0.15, random_state=42)
    y_sub_train, y_sub_val = train_test_split(y_sub_tmp, test_size=0.15/0.85, random_state=42)

    pos = y_sub_train.sum()
    if pos < 5:
        print(f"{mode}: too few positives ({pos}) — skip"); continue

    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
    clf.fit(X_train_s, y_sub_train)
    f1 = f1_score(y_sub_val, clf.predict(X_val_s), zero_division=0)
    sub_results.append({'Mode': mode, 'Positives (train)': int(pos), 'F1 (val)': round(f1, 4)})
    print(f"{mode}: {pos} positives  |  F1={f1:.4f}")

print("\n── Verifying failure rules with engineered features ──")
print(f"HDF rule: ΔT<8.6 & rpm<1380  →  matches {(( df['temp_diff']<8.6) & (df['rpm']<1380)).sum()} rows  |  actual HDF: {df['HDF'].sum()}")
print(f"PWF rule: power<3500|>9000    →  matches {((df['power']<3500) | (df['power']>9000)).sum()} rows  |  actual PWF: {df['PWF'].sum()}")
osfL = ((df['type_L'] if 'type_L' in df.columns else (df['type']=='L')) & (df['wear_torque']>11000)).sum() if 'type' in df.columns else 0
print(f"OSF rule (L only): wear×torque>11000 → {osfL} rows")

if sub_results:
    print(pd.DataFrame(sub_results))
    

# ── CELL 11: Final Test Set Evaluation ────────────────────────────────────
print("=" * 55)
print("FINAL TEST SET RESULTS (held-out, never used during tuning)")
print("=" * 55)

# ── Regression — best model ──
X_test_reg = X_test_s if best_reg_uses_scaled else X_test
pred_reg = best_reg_model.predict(X_test_reg)
test_mse  = mean_squared_error(y_reg_test, pred_reg)
test_rmse = np.sqrt(test_mse)
test_r2   = r2_score(y_reg_test, pred_reg)

print(f"\nRegression ({best_reg_name}) — Tool wear prediction")
print(f"  RMSE : {test_rmse:.3f} minutes")
print(f"  R²   : {test_r2:.4f}")

# ── Classification — best model ──
best_clf_name = results_df.iloc[0]['Model']
best_clf_model = all_models[best_clf_name]

pred_clf = best_clf_model.predict(X_test_s)
prob_clf  = best_clf_model.predict_proba(X_test_s)[:, 1]

print(f"\nClassification ({best_clf_name}) — Machine failure")
print(f"  F1       : {f1_score(y_clf_test, pred_clf):.4f}")
print(f"  AUC-ROC  : {roc_auc_score(y_clf_test, prob_clf):.4f}")
print(f"  Precision: {precision_score(y_clf_test, pred_clf):.4f}")
print(f"  Recall   : {recall_score(y_clf_test, pred_clf):.4f}")
print()
print(classification_report(y_clf_test, pred_clf, target_names=['No failure','Failure']))

# ── Final confusion matrix ──
ConfusionMatrixDisplay.from_predictions(y_clf_test, pred_clf,
    display_labels=['No failure','Failure'], cmap='Blues')
plt.title(f'Test set confusion matrix — {best_clf_name}')
plt.tight_layout(); plt.show()


# ── CELL 12: Concept Coverage Summary (for report/demo) ───────────────────
print("\n" + "=" * 70)
print("CONCEPT COVERAGE SUMMARY")
print("=" * 70)

# Parameters vs hyperparameters
print("\n1) Parameters vs Hyperparameters")
print(f"Ridge learned parameters: {len(best_ridge.coef_)} coefficients + intercept")
print(f"Ridge best hyperparameter alpha: {ridge_cv.best_params_['alpha']}")
print(f"Lasso best hyperparameter alpha: {lasso_cv.best_params_['alpha']}")
print(f"ElasticNet best hyperparameters: {en_cv.best_params_}")
print(f"SVM Linear best hyperparameter C: {svm_lin_cv.best_params_['C']}")

# Loss functions in supervised learning
print("\n2) Loss Functions")
X_val_reg = X_val_s if best_reg_uses_scaled else X_val
val_mse = mean_squared_error(y_reg_val, best_reg_model.predict(X_val_reg))
val_rmse = np.sqrt(val_mse)
val_logloss = log_loss(y_clf_val, best_rf.predict_proba(X_val_s)[:, 1])
print(f"Regression loss (MSE, {best_reg_name}): {val_mse:.3f}, RMSE: {val_rmse:.3f}")
print(f"Classification loss (Log Loss, Random Forest): {val_logloss:.4f}")

# Bias-variance tradeoff from decision tree depth curve
print("\n3) Bias-Variance Tradeoff (Decision Tree)")
best_depth = list(depths)[int(np.argmax(val_f1))]
best_val_f1 = float(np.max(val_f1))
overfit_depth = list(depths)[int(np.argmax(np.array(train_f1) - np.array(val_f1)))]
print(f"Best validation depth: {best_depth} (Val F1={best_val_f1:.4f})")
print(f"Largest train-val gap (overfitting signal) at depth: {overfit_depth}")
print("Interpretation: shallow trees underfit (high bias), deep trees overfit (high variance).")

# Regularization concepts already implemented
print("\n4) Regularization")
print("Linear models: Ridge (L2), Lasso (L1), ElasticNet (L1+L2)")
print("Decision Tree: pre-pruning (max_depth, min_samples_leaf) + post-pruning (ccp_alpha)")

# Hyperparameter tuning in supervised learning
print("\n5) Hyperparameter Tuning")
print("Used GridSearchCV for Ridge/Lasso/ElasticNet, SVM, Decision Tree")
print("Used RandomizedSearchCV for Random Forest and XGBoost")

# Linear algebra and dot product demonstration
print("\n6) Linear Algebra and Dot Product")
x0 = X_val_s[0]
y_hat_dot = float(np.dot(x0, best_ridge.coef_) + best_ridge.intercept_)
y_hat_model = float(best_ridge.predict(X_val_s[:1])[0])
print(f"Ridge prediction via dot product: {y_hat_dot:.6f}")
print(f"Ridge prediction via model.predict: {y_hat_model:.6f}")
print(f"Absolute difference: {abs(y_hat_dot - y_hat_model):.10f}")

# PCA as linear algebra (eigendecomposition/SVD view)
print("\n7) PCA")
cov = np.cov(X_train_s, rowvar=False)
eigvals = np.linalg.eigvalsh(cov)[::-1]
eig_ratio = eigvals / eigvals.sum()
print(f"Top-1 variance ratio from eigendecomposition: {eig_ratio[0]:.4f}")
print(f"Top-1 variance ratio from sklearn PCA:       {pca_full.explained_variance_ratio_[0]:.4f}")
print(f"Components needed for 95% variance: {n95}")

# SVM and ensemble takeaway
print("\n8) SVM and Ensemble Learning")
print(f"SVM Linear (validation): F1={f1_lin:.4f}, AUC={auc_lin:.4f}")
print(f"Best ensemble on validation: {results_df.iloc[0]['Model']} (F1={results_df.iloc[0]['F1']:.4f}, AUC={results_df.iloc[0]['AUC-ROC']:.4f})")
print("Ensemble methods improved performance by combining non-linear learners.")

print("\nAll requested topics are now implemented and connected to measurable outputs.")

# ── Save concise final report ──
best_val = results_df.iloc[0]
report_lines = [
    "FINAL SAVED SUMMARY",
    "=" * 50,
    f"Regression model: {best_reg_name}",
    f"Regression test RMSE: {test_rmse:.3f}",
    f"Regression test R2: {test_r2:.4f}",
    "",
    f"Classification model: {best_clf_name}",
    f"Classification test F1: {f1_score(y_clf_test, pred_clf):.4f}",
    f"Classification test AUC-ROC: {roc_auc_score(y_clf_test, prob_clf):.4f}",
    f"Classification test Precision: {precision_score(y_clf_test, pred_clf):.4f}",
    f"Classification test Recall: {recall_score(y_clf_test, pred_clf):.4f}",
    "",
    f"Best validation model: {best_val['Model']}",
    f"Best validation F1: {best_val['F1']:.4f}",
    f"Best validation AUC-ROC: {best_val['AUC-ROC']:.4f}",
]

with open(os.path.join(output_dir, 'final_summary.txt'), 'w', encoding='utf-8') as f:
    f.write("\n".join(report_lines))

print(f"\n✓ Saved table: {os.path.join(output_dir, 'validation_model_comparison.csv')}")
print(f"✓ Saved summary: {os.path.join(output_dir, 'final_summary.txt')}")
print(f"✓ Total plots saved: {_plot_counter}")


