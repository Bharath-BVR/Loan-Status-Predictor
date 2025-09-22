# train.py
# Install required packages if not already installed
#pip install pandas numpy scikit-learn imbalanced-learn optuna flask joblib

print("start")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import optuna
import os

# -------------------------------
# Load Dataset
# -------------------------------
def Loan_details_data():
    try:
        if os.path.exists('loan_prediction_dataset.csv'):
            df = pd.read_csv('loan_prediction_dataset.csv')
            print("✅ Dataset loaded from loan_prediction_dataset.csv")
            return df
        else:
            print("❌ Dataset not found: loan_prediction_dataset.csv")
            return None
    except Exception as e:
        print(f"❌ Error loading dataset: {str(e)}")
        return None

# -------------------------------
# Initialize global variable
# -------------------------------
label_encoders = {}
scaler = StandardScaler()
imputer = SimpleImputer(strategy='most_frequent')

# -------------------------------
# Hyperparameter optimization
# -------------------------------
def optimize_hyperparameters(X_train, y_train):
    X_train_full = X_train.copy()
    y_train_full = y_train.copy()

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_samples_split': trial.suggest_int('min_samples_split', 20, 50),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 10, 30),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'bootstrap': True,
            'class_weight': trial.suggest_categorical('class_weight', [
                {0: 1, 1: 2}, {0: 1, 1: 3}, {0: 1, 1: 4}, 'balanced'
            ])
        }
        clf = RandomForestClassifier(**params, random_state=42, oob_score=True)
        clf.fit(X_train_split, y_train_split)

        y_val_pred = clf.predict(X_val)
        val_cm = confusion_matrix(y_val, y_val_pred)
        val_fp = val_cm[0, 1]
        val_tn = val_cm[0, 0]
        val_fp_rate = val_fp / (val_fp + val_tn) if (val_fp + val_tn) > 0 else 1.0
        val_score = accuracy_score(y_val, y_val_pred)

        y_train_pred = clf.predict(X_train_split)
        overfitting_gap = accuracy_score(y_train_split, y_train_pred) - val_score

        trial.set_user_attr('val_fp_rate', val_fp_rate)
        trial.set_user_attr('val_score', val_score)
        trial.set_user_attr('overfitting_gap', overfitting_gap)

        cv_scores = cross_val_score(clf, X_train_full, y_train_full, cv=5, scoring='f1_weighted')
        f1_score_weighted = np.mean(cv_scores)

        fp_penalty = 0.0
        if val_fp_rate > 0.18:
            fp_penalty = (val_fp_rate - 0.18) * 2.0
        elif val_fp_rate > 0.15:
            fp_penalty = (val_fp_rate - 0.15) * 1.0

        objective_score = 0.6 * f1_score_weighted + 0.4 * (1 - val_fp_rate) - fp_penalty
        return objective_score

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    return study.best_params

# -------------------------------
# Train Model
# -------------------------------
def train_model():
    global label_encoders, scaler, imputer

    print("Creating sample data...")
    data = Loan_details_data()
    class_distribution = data['Loan_Status'].value_counts()
    class_ratio = class_distribution[1] / class_distribution[0] if class_distribution[0] > 0 else 1

    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']

    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

    print("Encoding categorical variables...")
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    if X.isnull().sum().sum() > 0:
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    if len(numerical_cols) > 0:
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    print("Splitting train and test data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Applying SMOTE oversampling...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print("Optimizing hyperparameters for banking risk...")
    best_params = optimize_hyperparameters(X_train_res, y_train_res)

    print("Training final model with optimized parameters...")
    model = RandomForestClassifier(**best_params, random_state=42)
    model.fit(X_train_res, y_train_res)

    y_train_pred = model.predict(X_train_res)
    y_test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train_res, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    overfitting_gap = train_accuracy - test_accuracy

    train_cm = confusion_matrix(y_train_res, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)

    # Save artifacts
    joblib.dump(model, 'loan_model.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(imputer, 'imputer.pkl')
    joblib.dump(X.columns.tolist(), 'feature_names.pkl')

    # Console output
    print("\n" + "="*60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📊 Original Class Distribution:")
    print(f"   Class 0 (Rejected): {class_distribution[0]}")
    print(f"   Class 1 (Approved): {class_distribution[1]}")
    print(f"   Ratio (1/0): {class_ratio:.3f}")
    print(f"\n🎯 Performance Metrics:")
    print(f"   Train Accuracy: {train_accuracy:.4f}")
    print(f"   Test Accuracy:  {test_accuracy:.4f}")
    print(f"   Overfitting Gap: {overfitting_gap:+.4f}")
    print(f"\n📋 Confusion Matrices:")
    print(f"   Training Set: {train_cm.tolist()}")
    print(f"   Test Set:     {test_cm.tolist()}")
    print(f"\n⚙️  Optimized Hyperparameters:")
    for key, value in best_params.items():
        print(f"   {key}: {value}")
    print("="*60)

if __name__ == "__main__":
    train_model()


print("start")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import optuna
import os

# -------------------------------
# Load Dataset
# -------------------------------
def Loan_details_data():
    try:
        if os.path.exists('loan_prediction_dataset.csv'):
            df = pd.read_csv('loan_prediction_dataset.csv')
            print("✅ Dataset loaded from loan_prediction_dataset.csv")
            return df
        else:
            print("❌ Dataset not found: loan_prediction_dataset.csv")
            return None
    except Exception as e:
        print(f"❌ Error loading dataset: {str(e)}")
        return None

# -------------------------------
# Initialize global variable
# -------------------------------
label_encoders = {}
scaler = StandardScaler()
imputer = SimpleImputer(strategy='most_frequent')

# -------------------------------
# Hyperparameter optimization
# -------------------------------
def optimize_hyperparameters(X_train, y_train):
    X_train_full = X_train.copy()
    y_train_full = y_train.copy()

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_samples_split': trial.suggest_int('min_samples_split', 20, 50),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 10, 30),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'bootstrap': True,
            'class_weight': trial.suggest_categorical('class_weight', [
                {0: 1, 1: 2}, {0: 1, 1: 3}, {0: 1, 1: 4}, 'balanced'
            ])
        }
        clf = RandomForestClassifier(**params, random_state=42, oob_score=True)
        clf.fit(X_train_split, y_train_split)

        y_val_pred = clf.predict(X_val)
        val_cm = confusion_matrix(y_val, y_val_pred)
        val_fp = val_cm[0, 1]
        val_tn = val_cm[0, 0]
        val_fp_rate = val_fp / (val_fp + val_tn) if (val_fp + val_tn) > 0 else 1.0
        val_score = accuracy_score(y_val, y_val_pred)

        y_train_pred = clf.predict(X_train_split)
        overfitting_gap = accuracy_score(y_train_split, y_train_pred) - val_score

        trial.set_user_attr('val_fp_rate', val_fp_rate)
        trial.set_user_attr('val_score', val_score)
        trial.set_user_attr('overfitting_gap', overfitting_gap)

        cv_scores = cross_val_score(clf, X_train_full, y_train_full, cv=5, scoring='f1_weighted')
        f1_score_weighted = np.mean(cv_scores)

        fp_penalty = 0.0
        if val_fp_rate > 0.18:
            fp_penalty = (val_fp_rate - 0.18) * 2.0
        elif val_fp_rate > 0.15:
            fp_penalty = (val_fp_rate - 0.15) * 1.0

        objective_score = 0.6 * f1_score_weighted + 0.4 * (1 - val_fp_rate) - fp_penalty
        return objective_score

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    return study.best_params

# -------------------------------
# Train Model
# -------------------------------
def train_model():
    global label_encoders, scaler, imputer

    print("Creating sample data...")
    data = Loan_details_data()
    class_distribution = data['Loan_Status'].value_counts()
    class_ratio = class_distribution[1] / class_distribution[0] if class_distribution[0] > 0 else 1

    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']

    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

    print("Encoding categorical variables...")
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    if X.isnull().sum().sum() > 0:
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    if len(numerical_cols) > 0:
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    print("Splitting train and test data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Applying SMOTE oversampling...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print("Optimizing hyperparameters for banking risk...")
    best_params = optimize_hyperparameters(X_train_res, y_train_res)

    print("Training final model with optimized parameters...")
    model = RandomForestClassifier(**best_params, random_state=42)
    model.fit(X_train_res, y_train_res)

    y_train_pred = model.predict(X_train_res)
    y_test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train_res, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    overfitting_gap = train_accuracy - test_accuracy

    train_cm = confusion_matrix(y_train_res, y_train_pred)
    test_cm = confusion_matrix(y_test, y_test_pred)

    # Save artifacts
    joblib.dump(model, 'loan_model.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(imputer, 'imputer.pkl')
    joblib.dump(X.columns.tolist(), 'feature_names.pkl')

    # Console output
    print("\n" + "="*60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📊 Original Class Distribution:")
    print(f"   Class 0 (Rejected): {class_distribution[0]}")
    print(f"   Class 1 (Approved): {class_distribution[1]}")
    print(f"   Ratio (1/0): {class_ratio:.3f}")
    print(f"\n🎯 Performance Metrics:")
    print(f"   Train Accuracy: {train_accuracy:.4f}")
    print(f"   Test Accuracy:  {test_accuracy:.4f}")
    print(f"   Overfitting Gap: {overfitting_gap:+.4f}")
    print(f"\n📋 Confusion Matrices:")
    print(f"   Training Set: {train_cm.tolist()}")
    print(f"   Test Set:     {test_cm.tolist()}")
    print(f"\n⚙️  Optimized Hyperparameters:")
    for key, value in best_params.items():
        print(f"   {key}: {value}")
    print("="*60)

if __name__ == "__main__":
    train_model()
