
"""
STEP 2: California Housing 데이터 수집 및 탐색
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing


# 프로젝트 폴더 경로 설정
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def collect_data():
    """공개 California Housing 데이터셋 수집"""

    print("\n[STEP 1] 데이터 수집 시작")

    housing = fetch_california_housing(as_frame=True)

    # 입력 변수와 예측 대상 결합
    df = housing.frame

    # CSV 파일 저장
    csv_path = DATA_DIR / "california_housing.csv"
    df.to_csv(csv_path, index=False)

    print("데이터 수집 완료!")
    print(f"저장 위치: {csv_path}")

    return df


def analyze_data_quality(df: pd.DataFrame) -> None:
    """결측치, 중복 행, IQR 기준 이상치 후보를 출력한다."""

    print("\n[데이터 품질 진단]")

    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    print("\n결측치:")
    if missing_counts.empty:
        print("결측치 없음")
    else:
        print(missing_counts.to_string())

    duplicate_count = int(df.duplicated().sum())
    print(f"\n중복 행 수 (첫 번째 행 제외): {duplicate_count}")

    numeric_df = df.select_dtypes(include="number")
    if df.empty:
        print("\n데이터가 비어 있어 이상치 후보 분석을 건너뜁니다.")
        return
    if numeric_df.empty:
        print("\n수치형 열이 없어 이상치 후보 분석을 건너뜁니다.")
        return

    print("\n이상치 후보 (열별 1.5 × IQR 기준, 삭제하지 않음):")
    for column in numeric_df.columns:
        values = numeric_df[column].dropna()
        if values.empty:
            print(f"- {column}: 유효한 값이 없어 분석할 수 없음")
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_values = values[(values < lower_bound) | (values > upper_bound)]
        outlier_count = len(outlier_values)
        outlier_rate = outlier_count / len(values) * 100

        print(
            f"- {column}: {outlier_count}개 ({outlier_rate:.2f}%), "
            f"IQR 범위 [{lower_bound:.3f}, {upper_bound:.3f}]"
        )
        if outlier_count:
            examples = list(outlier_values.head(5).items())
            print(f"  예시 (행 인덱스, 값; 최대 5개): {examples}")


def explore_data(df):
    """데이터의 기본 구조 및 통계 분석"""

    print("\n[STEP 2] 데이터 기본 정보")

    print("\n데이터 크기:")
    print(df.shape)

    print("\n데이터 상위 5개:")
    print(df.head())

    print("\n데이터 자료형:")
    print(df.dtypes)

    print("\n기술 통계:")
    print(df.describe().round(2))

    analyze_data_quality(df)

    print("\n[STEP 3] 주택 가격 분석")

    print(df["MedHouseVal"].describe().round(3))

    print("\n[STEP 4] 변수와 주택 가격의 상관관계")

    correlation = df.corr(numeric_only=True)["MedHouseVal"]
    correlation = correlation.sort_values(ascending=False)

    print(correlation.round(3))

    return correlation


def visualize_data(df, correlation):
    """데이터 분포 및 상관관계 시각화"""

    print("\n[STEP 5] 데이터 시각화")

    # 주택 가격 분포
    plt.figure(figsize=(8, 5))
    plt.hist(df["MedHouseVal"], bins=40)
    plt.title("Distribution of House Prices")
    plt.xlabel("Median House Value (100,000 USD)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(DATA_DIR / "house_price_distribution.png")
    plt.show()

    # 주택 가격과 각 변수의 상관관계
    plt.figure(figsize=(9, 5))
    correlation.drop("MedHouseVal").sort_values().plot(kind="barh")
    plt.title("Correlation with House Price")
    plt.xlabel("Correlation")
    plt.tight_layout()
    plt.savefig(DATA_DIR / "house_price_correlation.png")
    plt.show()

    print("그래프 저장 완료!")


def main():

    print("=" * 50)
    print(" CALIFORNIA HOUSING DATA ANALYSIS ")
    print("=" * 50)

    df = collect_data()

    correlation = explore_data(df)

    visualize_data(df, correlation)

    print("\n데이터 수집 및 탐색 완료!")


if __name__ == "__main__":
    main()
