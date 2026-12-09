
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# 모델 파일 불러오기
ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "best_house_price_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}\n"
        "먼저 python train.py를 실행해 주세요."
    )

model = joblib.load(MODEL_PATH)


def get_house_input():
    """사용자로부터 주택 특성 8개를 입력받는다."""

    print("\n주택 정보를 입력해 주세요.")

    features = {
        "MedInc": float(input("1. 지역 중간 소득(MedInc): ")),
        "HouseAge": float(input("2. 주택 평균 연식(HouseAge): ")),
        "AveRooms": float(input("3. 평균 방 개수(AveRooms): ")),
        "AveBedrms": float(input("4. 평균 침실 개수(AveBedrms): ")),
        "Population": float(input("5. 지역 인구(Population): ")),
        "AveOccup": float(input("6. 평균 거주 인원(AveOccup): ")),
        "Latitude": float(input("7. 위도(Latitude): ")),
        "Longitude": float(input("8. 경도(Longitude): "))
    }

    return pd.DataFrame([features])


def predict_price(house):
    """주택 가격을 예측한다."""

    prediction = model.predict(house)[0]

    # California Housing의 목표값은 10만 달러 단위
    price_usd = prediction * 100000

    return prediction, price_usd


def feature_a():
    """기능 A: 주택 가격 예측"""

    print("\n[기능 A] 주택 가격 예측")

    house = get_house_input()
    prediction, price = predict_price(house)

    print("\n예측 결과")
    print(f"예측 가격: {prediction:.4f}")
    print(f"환산 가격: ${price:,.2f}")


def feature_b():
    """기능 B: 두 주택 가격 비교"""

    print("\n[기능 B] 두 주택 가격 비교")

    print("\n첫 번째 주택")
    house1 = get_house_input()

    print("\n두 번째 주택")
    house2 = get_house_input()

    _, price1 = predict_price(house1)
    _, price2 = predict_price(house2)

    print("\n주택 가격 비교 결과")
    print(f"첫 번째 주택: ${price1:,.2f}")
    print(f"두 번째 주택: ${price2:,.2f}")

    difference = abs(price1 - price2)
    print(f"가격 차이: ${difference:,.2f}")

    if price1 > price2:
        print("첫 번째 주택의 예측 가격이 더 높습니다.")
    elif price2 > price1:
        print("두 번째 주택의 예측 가격이 더 높습니다.")
    else:
        print("두 주택의 예측 가격이 같습니다.")


def feature_c():
    """기능 C: 예산과 주택 가격 비교"""

    print("\n[기능 C] 예산과 주택 가격 비교")

    house = get_house_input()
    _, price = predict_price(house)

    budget = float(input("\n사용 가능한 예산(달러): "))

    print("\n예산 비교 결과")
    print(f"예측 주택 가격: ${price:,.2f}")
    print(f"사용 가능 예산: ${budget:,.2f}")

    difference = budget - price

    if difference >= 0:
        print(f"예산 잔액: ${difference:,.2f}")
        print("예산 범위 내에서 구매 가능한 예측 가격입니다.")
    else:
        print(f"예산 부족액: ${abs(difference):,.2f}")
        print("현재 예산보다 예측 가격이 높습니다.")


def main():
    while True:
        print("\n" + "=" * 45)
        print("       House Price Predictor")
        print("=" * 45)
        print("1. 주택 가격 예측")
        print("2. 두 주택 가격 비교")
        print("3. 예산과 주택 가격 비교")
        print("0. 프로그램 종료")

        choice = input("\n원하는 기능을 선택하세요: ")

        try:
            if choice == "1":
                feature_a()
            elif choice == "2":
                feature_b()
            elif choice == "3":
                feature_c()
            elif choice == "0":
                print("프로그램을 종료합니다.")
                break
            else:
                print("올바른 번호를 입력해 주세요.")

        except ValueError:
            print("숫자 형식으로 올바르게 입력해 주세요.")
        except Exception as e:
            print(f"오류가 발생했습니다: {e}")


if __name__ == "__main__":
    main()

