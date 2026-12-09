
"""
STEP 3: 데이터 전처리 및 심화 탐색적 분석
California Housing Dataset
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# ==========================================
# 1. 경로 설정 및 데이터 불러오기
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_PATH = DATA_DIR / "california_housing.csv"


def load_data():

    print("\n[STEP 1] 데이터 불러오기")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "CSV 파일이 없습니다. 먼저 explore_data.py를 실행하세요."
        )

    df = pd.read_csv(DATA_PATH)

    print("데이터 불러오기 완료")
    print("데이터 크기:", df.shape)

    return df


# ==========================================
# 2. 데이터 품질 확인
# ==========================================

def check_data_quality(df):

    print("\n[STEP 3] 학습 데이터 품질 확인")

    print("\n자료형 확인")
    print(df.dtypes)

    print("\n결측치 확인")
    missing = df.isnull().sum()
    print(missing)

    print("\n중복 데이터 확인")
    duplicates = df.duplicated().sum()
    print("중복 행 개수:", duplicates)

    print("\n무한대 값 확인")
    numeric = df.select_dtypes(include=np.number)
    infinite_count = np.isinf(numeric).sum()
    print(infinite_count)

    summary = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": missing / len(df) * 100,
        "dtype": df.dtypes.astype(str)
    })

    summary.to_csv(
        DATA_DIR / "data_quality_report.csv",
        encoding="utf-8-sig"
    )

    return summary


# ==========================================
# 3. 이상치 분석 (IQR 방법)
# ==========================================

def analyze_outliers(df):

    print("\n[STEP 4] 이상치 분석")
    print("이상치 기준은 학습 데이터에서만 계산합니다.")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    results = []

    for column in numeric_columns:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower) |
            (df[column] > upper)
        ]

        results.append({
            "column": column,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": len(outliers),
            "outlier_percent": len(outliers) / len(df) * 100
        })

        print(
            f"{column}: "
            f"{len(outliers)}개 "
            f"({len(outliers) / len(df) * 100:.2f}%)"
        )

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        DATA_DIR / "outlier_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result_df


# ==========================================
# 4. 데이터 분포 및 왜도 분석
# ==========================================

def analyze_distribution(df):

    print("\n[STEP 5] 데이터 분포 분석")

    skewness = df.skew(numeric_only=True)

    print("\n각 변수의 왜도")
    print(skewness.round(3))

    skewness.to_csv(
        DATA_DIR / "skewness_report.csv",
        encoding="utf-8-sig"
    )

    # 입력 변수별 히스토그램
    df.hist(
        figsize=(14, 10),
        bins=40,
        edgecolor="black"
    )

    plt.suptitle("California Housing Feature Distributions")
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "feature_distributions.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 5. 상관관계 및 변수 관계 분석
# ==========================================

def analyze_correlation(df):

    print("\n[STEP 6] 상관관계 분석")

    correlation = df.corr(numeric_only=True)

    print(
        correlation["MedHouseVal"]
        .sort_values(ascending=False)
        .round(3)
    )

    correlation.to_csv(
        DATA_DIR / "correlation_matrix.csv",
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(11, 8))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "correlation_heatmap.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 6. 학습 및 테스트 데이터 분리
# ==========================================

def split_data(df):

    print("\n[STEP 2] 학습 데이터 분리")

    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("전체 데이터:", len(df))
    print("학습 데이터:", len(X_train))
    print("테스트 데이터:", len(X_test))

    print(
        "학습 데이터 비율:",
        round(len(X_train) / len(df) * 100, 2),
        "%"
    )

    print(
        "테스트 데이터 비율:",
        round(len(X_test) / len(df) * 100, 2),
        "%"
    )

    return X_train, X_test, y_train, y_test


# ==========================================
# 7. 전체 실행
# ==========================================

def main():

    print("=" * 55)
    print(" CALIFORNIA HOUSING DATA PREPROCESSING ")
    print("=" * 55)

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)
    train_df = X_train.join(y_train)

    check_data_quality(train_df)

    analyze_outliers(train_df)

    analyze_distribution(train_df)

    analyze_correlation(train_df)

    print("\n모든 데이터 분석 및 전처리 진단 완료!")

    print("분석 결과는 data 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
