
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)


# --------------------------------------------------
# 1. 기본 설정 및 데이터 수집
# --------------------------------------------------

RANDOM_STATE = 42
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("California Housing 가격 예측 모델 학습")
print("=" * 60)

housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

print(f"\n전체 데이터: {len(df):,}개")
print(f"입력 특성: {list(X.columns)}")


# --------------------------------------------------
# 2. 학습 데이터와 테스트 데이터 분리
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE
)

print(f"\n학습 데이터: {len(X_train):,}개")
print(f"테스트 데이터: {len(X_test):,}개")


# --------------------------------------------------
# 3. 여러 회귀 알고리즘 정의
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=200,
        random_state=RANDOM_STATE
    ),
}


# --------------------------------------------------
# 4. 공통 전처리 파이프라인 및 모델 비교
# --------------------------------------------------

results = []
trained_models = {}

for name, model in models.items():
    print(f"\n[{name}] 학습 중...")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results.append({
        "Model": name,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse
    })

    trained_models[name] = pipeline

    print(f"R2   : {r2:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")


# --------------------------------------------------
# 5. Extra Trees 하이퍼파라미터 튜닝
# --------------------------------------------------

print("\n" + "=" * 60)
print("Extra Trees 하이퍼파라미터 튜닝")
print("=" * 60)

tuning_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", ExtraTreesRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

param_distributions = {
    "model__n_estimators": [200, 300, 400],
    "model__max_depth": [None, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [1.0, 0.8, 0.6]
}

search = RandomizedSearchCV(
    estimator=tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=15,
    cv=3,
    scoring="r2",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

best_tuned_model = search.best_estimator_
tuned_predictions = best_tuned_model.predict(X_test)

tuned_r2 = r2_score(y_test, tuned_predictions)
tuned_mae = mean_absolute_error(y_test, tuned_predictions)
tuned_rmse = np.sqrt(
    mean_squared_error(y_test, tuned_predictions)
)

results.append({
    "Model": "Tuned Extra Trees",
    "R2": tuned_r2,
    "MAE": tuned_mae,
    "RMSE": tuned_rmse
})

trained_models["Tuned Extra Trees"] = best_tuned_model

print("\n최적 하이퍼파라미터:")
print(search.best_params_)
print(f"교차검증 최고 평균 R2: {search.best_score_:.4f}")


# --------------------------------------------------
# 6. 성능 비교 결과 출력 및 저장
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="R2",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("최종 모델 성능 비교")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv(
    DATA_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# 가장 높은 R2를 기록한 모델 선택
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

model_path = MODEL_DIR / "best_house_price_model.joblib"
joblib.dump(best_model, model_path)

# 모델 평가 정보 저장
metrics = {
    "best_model": best_model_name,
    "test_r2": float(results_df.iloc[0]["R2"]),
    "test_mae": float(results_df.iloc[0]["MAE"]),
    "test_rmse": float(results_df.iloc[0]["RMSE"]),
    "tuning_best_params": search.best_params_,
    "cv_best_r2": float(search.best_score_),
    "random_state": RANDOM_STATE,
    "test_size": 0.2
}

with open(
    MODEL_DIR / "model_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("\n" + "=" * 60)
print(f"선택된 최종 모델: {best_model_name}")
print(f"테스트 R2: {metrics['test_r2']:.4f}")
print(f"모델 저장 위치: {model_path}")
print("모델 학습 및 저장 완료!")
print("=" * 60)

