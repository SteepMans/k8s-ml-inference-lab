"""Обучение модели варианта A: выживет ли пассажир «Титаника».

python train.py  ->  app/model.pkl
Признаки: Pclass, Sex, Age, SibSp, Parch, Fare. Пропуски Age заполняются медианой,
Sex кодируется pd.get_dummies. Модель: LogisticRegression.
"""
import pathlib
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = pathlib.Path(__file__).parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def prepare(df: pd.DataFrame, age_median: float) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["Age"] = X["Age"].fillna(age_median)
    X = pd.get_dummies(X, columns=["Sex"], drop_first=True, dtype=int)  # -> Sex_male
    return X


df = pd.read_csv(HERE / "data" / "titanic.csv")
y = df["Survived"]
train_df, test_df, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42, stratify=y)

# Оценка качества на отложенной выборке (медиана Age только по train, чтобы не подглядывать в test).
age_median = float(train_df["Age"].median())
X_train, X_test = prepare(train_df, age_median), prepare(test_df, age_median)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print(f"rows={len(df)} train={len(train_df)} test={len(test_df)} age_median(train)={age_median}")
print(f"features={list(X_train.columns)}")
print(f"holdout accuracy={accuracy_score(y_test, proba >= 0.5):.3f} roc_auc={roc_auc_score(y_test, proba):.3f}")

# Финальная модель на всех данных.
age_median = float(df["Age"].median())
X = prepare(df, age_median)
model = LogisticRegression(max_iter=1000).fit(X, y)
print("coef:", {c: round(float(w), 3) for c, w in zip(X.columns, model.coef_[0])})
artifact = {"model": model, "columns": list(X.columns), "age_median": age_median}
with open(HERE / "app" / "model.pkl", "wb") as f:
    pickle.dump(artifact, f)
print("saved app/model.pkl, age_median(all) =", age_median)
