# House Price Predictor

California Housing 공개 데이터로 주택 중위 가격을 예측하는 Python CLI 프로젝트입니다.

## 기능
1. 주택 가격 예측
2. 두 주택 조건의 예상 가격 비교
3. 구매 예산과 예상 가격 비교

## 실행 환경
- Python 3.10 이상 권장
- VS Code
- GitHub Copilot

## 설치 및 실행
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
python train.py
python app.py
```

첫 `train.py` 실행 시 scikit-learn이 공개 데이터셋을 내려받기 위해 인터넷 연결이 필요할 수 있습니다.

## 데이터와 변수
`sklearn.datasets.fetch_california_housing`의 California Housing 데이터셋을 사용합니다.
입력 변수는 MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude이며
타깃 MedHouseVal은 100,000 미국 달러 단위입니다.

## 평가
회귀 문제이므로 분류 정확도가 아닌 R², MAE, RMSE로 평가합니다.
과제의 80% 목표는 R² 0.80 이상을 목표 기준으로 해석해 확인합니다.
실제 측정 결과를 보고서에 기록하고, 목표에 미달하면 성능을 과장하지 말고 개선 과정을 기록합니다.

## 주의
이 모델은 캘리포니아 지역 데이터로 학습되었으며 한국 주택 가격 예측에 사용할 수 없습니다.
예산 기능은 단순 비교이며 세금·대출·거래비용을 계산하지 않습니다.
