# ============================================================
#   Loan Eligibility Prediction — Model Training Script
#   Algorithm : Random Forest Classifier
#   Dataset   : Kaggle Loan Prediction Dataset (train.csv)
# ============================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)

# ─────────────────────────────────────────
# STEP 1 : Load Dataset
# ─────────────────────────────────────────
print("=" * 50)
print("  LOAN PREDICTION — MODEL TRAINING")
print("=" * 50)

df = pd.read_csv('data/loan_data.csv')
print(f"\n✅ Dataset loaded   : {df.shape[0]} rows, {df.shape[1]} columns")
print(f"   Columns          : {list(df.columns)}\n")

# ─────────────────────────────────────────
# STEP 2 : Drop Loan_ID (not needed)
# ─────────────────────────────────────────
if 'Loan_ID' in df.columns:
    df.drop('Loan_ID', axis=1, inplace=True)

# ─────────────────────────────────────────
# STEP 3 : Handle Missing Values
# ─────────────────────────────────────────
print("📋 Missing values before cleaning:")
print(df.isnull().sum())

# Numerical columns → fill with mean
df['LoanAmount'].fillna(df['LoanAmount'].mean(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

# Categorical columns → fill with mode
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

print("\n✅ Missing values after cleaning:")
print(df.isnull().sum())

# ─────────────────────────────────────────
# STEP 4 : Encode Categorical Columns
# ─────────────────────────────────────────
le = LabelEncoder()

categorical_cols = ['Gender', 'Married', 'Education',
                    'Self_Employed', 'Property_Area',
                    'Dependents', 'Loan_Status']

for col in categorical_cols:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))

print("\n✅ Encoding done!")
print(df.head())

# ─────────────────────────────────────────
# STEP 5 : Feature Engineering
# ─────────────────────────────────────────
# Total Income
df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']

# EMI to Income Ratio (DTI)
df['EMI_Income_Ratio'] = df['LoanAmount'] / (df['Total_Income'] + 1)

# Log transform (reduce outlier effect)
df['Log_LoanAmount']  = np.log1p(df['LoanAmount'])
df['Log_Total_Income'] = np.log1p(df['Total_Income'])

print("\n✅ Feature engineering done!")
print(f"   Total features now: {df.shape[1]}")

# ─────────────────────────────────────────
# STEP 6 : Split Data
# ─────────────────────────────────────────
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✅ Data split done!")
print(f"   Training samples : {X_train.shape[0]}")
print(f"   Testing  samples : {X_test.shape[0]}")

# ─────────────────────────────────────────
# STEP 7 : Compare Models
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("  MODEL COMPARISON")
print("=" * 50)

models = {
    'Decision Tree'      : DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest'      : RandomForestClassifier(n_estimators=200,
                                                   max_depth=10,
                                                   random_state=42),
}

best_acc   = 0
best_model = None
best_name  = ''

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cv     = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
    print(f"\n  {name}")
    print(f"    Test  Accuracy : {acc*100:.2f}%")
    print(f"    CV    Accuracy : {cv*100:.2f}%")
    if acc > best_acc:
        best_acc   = acc
        best_model = model
        best_name  = name

print(f"\n🏆 Best Model : {best_name}  ({best_acc*100:.2f}%)")

# ─────────────────────────────────────────
# STEP 8 : Evaluate Best Model
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("  BEST MODEL EVALUATION")
print("=" * 50)

y_pred = best_model.predict(X_test)

print(f"\n  Accuracy  : {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"\n  Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Not Approved', 'Approved']))

# Feature Importance (Random Forest)
if hasattr(best_model, 'feature_importances_'):
    print("\n  Top Feature Importances:")
    fi = pd.Series(best_model.feature_importances_, index=X.columns)
    fi = fi.sort_values(ascending=False)
    for feat, imp in fi.head(8).items():
        bar = '█' * int(imp * 40)
        print(f"    {feat:<22} {bar}  {imp:.4f}")

# ─────────────────────────────────────────
# STEP 9 : Save Model & Feature Names
# ─────────────────────────────────────────
joblib.dump(best_model,      'loan_model.pkl')
joblib.dump(list(X.columns), 'feature_names.pkl')

print("\n" + "=" * 50)
print("✅ loan_model.pkl    saved!")
print("✅ feature_names.pkl saved!")
print("=" * 50)
print("\n  Run Flask app with : python app.py")
print("  Then open         : http://127.0.0.1:5000\n")