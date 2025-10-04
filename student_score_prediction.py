# Task1_student_score_prediction.py
# Requirements: pandas, numpy, matplotlib, scikit-learn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

RANDOM_STATE = 42

# === LOAD DATA ===
# Replace path with your student dataset CSV (columns: 'Hours' or similar, 'Score' or similar)
df = pd.read_csv("student_scores.csv")  # e.g., dataset with columns: 'study_hours', 'score'
df = df.rename(columns={c: c.strip().lower() for c in df.columns})

# Example expected columns: 'study_hours' and 'score' or 'hours' and 'final_score'
# Adjust accordingly:
if 'study_hours' not in df.columns:
    # try common alternatives
    for alt in ['hours','hours_studied','studyhour','study_hours']:
        if alt in df.columns:
            df.rename(columns={alt:'study_hours'}, inplace=True)
            break

if 'score' not in df.columns:
    for alt in ['final_score','marks','grade','score']:
        if alt in df.columns:
            df.rename(columns={alt:'score'}, inplace=True)
            break

df = df[['study_hours','score']].dropna()

# === VISUALIZE ===
plt.scatter(df['study_hours'], df['score'])
plt.xlabel('Study hours')
plt.ylabel('Score')
plt.title('Study Hours vs Score')
plt.show()

# === PREP ===
X = df[['study_hours']].values
y = df['score'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

# --- Linear regression ---
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("Linear RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("Linear R2:", r2_score(y_test, y_pred_lr))

# --- Polynomial regression (degree=2 or 3) ---
for deg in [2,3]:
    poly = PolynomialFeatures(degree=deg, include_bias=False)
    X_train_p = poly.fit_transform(X_train)
    X_test_p = poly.transform(X_test)
    pr = LinearRegression()
    pr.fit(X_train_p, y_train)
    y_pred = pr.predict(X_test_p)
    print(f"Poly deg={deg} RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print(f"Poly deg={deg} R2:", r2_score(y_test, y_pred))

# === Plot predictions vs actual for best model (choose linear here) ===
plt.scatter(X_test, y_test, label='Actual')
plt.scatter(X_test, y_pred_lr, label='Predicted (Linear)', alpha=0.7)
plt.legend()
plt.xlabel('Study hours'); plt.ylabel('Score'); plt.show()

# Save model if desired (joblib)
import joblib
joblib.dump(lr, 'student_score_lr.joblib')
