# F.ML
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import shap

from scipy import stats

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.preprocessing import RobustScaler

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc,
    mean_squared_error,
    r2_score
)

# ==========================================
# إعدادات عامة
# ==========================================

warnings.filterwarnings("ignore")
sns.set_theme(style="ticks")

# ==========================================
# 1. قراءة البيانات
# ==========================================

try:
    df = pd.read_csv('OnlineNewsPopularity.csv')
    print("✅ تم تحميل الملف بنجاح!")

except FileNotFoundError:
    print("❌ خطأ: لم يتم العثور على الملف.")

# ==========================================
# 2. تنظيف البيانات
# ==========================================

df.columns = [c.strip() for c in df.columns]

df.drop(
    columns=['url', 'timedelta'],
    inplace=True,
    errors='ignore'
)

# ==========================================
# 3. هندسة الميزات
# ==========================================

df['is_weekend'] = df[
    ['weekday_is_saturday', 'weekday_is_sunday']
].sum(axis=1)

df['total_media'] = (
    df['num_imgs'] + df['num_videos']
)

df['text_complexity'] = (
    df['n_tokens_content'] *
    df['n_unique_tokens']
)

# ==========================================
# 4. EDA
# ==========================================

print("\nمعلومات البيانات:")
print(df.info())

print("\nأول 5 صفوف:")
print(df.head())

print("\nالقيم المفقودة:")
print(df.isnull().sum())

# توزيع عدد المشاركات
plt.figure(figsize=(8,4))
sns.histplot(df['shares'], bins=50, kde=True)
plt.title("Shares Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(14,10))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# 5. إعداد Classification Target
# ==========================================

threshold = df['shares'].median()

df['popular_label'] = (
    df['shares'] > threshold
).astype(int)

X = df.drop(
    ['shares', 'popular_label'],
    axis=1
)

y = df['popular_label']

# ==========================================
# 6. تقسيم البيانات
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# 7. Scaling
# ==========================================

scaler = RobustScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

# ==========================================
# 8. تدريب النماذج
# ==========================================

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(
    X_train_scaled,
    y_train
)

# Decision Tree
dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

# ==========================================
# 9. النتائج
# ==========================================

print("\n========== Random Forest ==========")

rf_preds = rf_model.predict(X_test)

print(
    classification_report(
        y_test,
        rf_preds
    )
)

print(
    "Accuracy:",
    accuracy_score(y_test, rf_preds)
)

# ==========================================
# 10. Confusion Matrix
# ==========================================

plt.figure(figsize=(5,4))

sns.heatmap(
    confusion_matrix(y_test, rf_preds),
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================================
# 11. ROC Curve
# ==========================================

y_probs = rf_model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(
    y_test,
    y_probs
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,4))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.2f}"
)

plt.plot([0,1], [0,1], '--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.show()

# ==========================================
# 12. Feature Importance
# ==========================================

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10,6))

importance.head(10).plot(kind='barh')

plt.title("Top Important Features")

plt.show()

# ==========================================
# 13. Cross Validation
# ==========================================

scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print("\nCross Validation Accuracy:")
print(scores.mean())

# ==========================================
# 14. Hyperparameter Tuning
# ==========================================

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3
)

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

# ==========================================
# 15. SHAP Explainability
# ==========================================

explainer = shap.TreeExplainer(rf_model)

X_sample = X_test.iloc[:50, :]

shap_values = explainer(X_sample)

shap.summary_plot(
    shap_values.values[:,:,1]
    if len(shap_values.values.shape) == 3
    else shap_values.values,
    X_sample
)

# ==========================================
# 16. Robustness Testing
# ==========================================

X_test_noisy = X_test + np.random.normal(
    0,
    0.1,
    X_test.shape
)

noise_accuracy = accuracy_score(
    y_test,
    rf_model.predict(X_test_noisy)
)

print(
    f"\nAccuracy under Noise: {noise_accuracy:.4f}"
)

# ==========================================
# 17. Regression Task
# ==========================================

print("\n========== Regression Task ==========")

X_reg = df.drop(
    ['shares', 'popular_label'],
    axis=1
)

y_reg = np.log1p(df['shares'])

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

reg_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

reg_model.fit(
    Xr_train,
    yr_train
)

reg_preds = reg_model.predict(Xr_test)

rmse = np.sqrt(
    mean_squared_error(
        yr_test,
        reg_preds
    )
)

r2 = r2_score(
    yr_test,
    reg_preds
)

print("RMSE:", rmse)
print("R2 Score:", r2)

# ==========================================
# 18. Actual vs Predicted Plot
# ==========================================

plt.figure(figsize=(6,6))

plt.scatter(
    yr_test,
    reg_preds,
    alpha=0.5
)

plt.xlabel("Actual")
plt.ylabel("Predicted")

plt.title("Actual vs Predicted")

plt.show()

print("\n✅ انتهى تنفيذ المشروع بنجاح!")

