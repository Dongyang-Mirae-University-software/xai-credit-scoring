<div align="center">

# XAI 기반 대안신용평가 시스템

**금융 기록이 얇은 사람도, 이유를 듣고 공정하게 심사받도록**

동양미래대학교 코디세이 WebApp PBL · 팀 신용불량단 · 2026.09 \~ 2026.12

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32)
![SHAP](https://img.shields.io/badge/SHAP-FF4B4B)
![Fairlearn](https://img.shields.io/badge/Fairlearn-4B8BBE)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white)

![고객 심사 결과 화면: 씬파일러 남궁 씨 승인, 신용 점수 702점, A등급, 연체 확률 5.8%, 승인에 도움이 된 정보 3가지](docs/images/screening_approved.png)

</div>

> 본 시스템은 교육 목적으로 개발되었으며, 실제 금융 의사결정에 사용할 수 없습니다.

## 목차

1. [프로젝트 소개](#1-프로젝트-소개)
2. [주요 기능](#2-주요-기능)
3. [사용 기술](#3-사용-기술)
4. [실행 방법](#4-실행-방법)
5. [결과 화면](#5-결과-화면)
6. [팀원별 역할](#6-팀원별-역할)
7. [참고: 폴더 구조 · 문서 · 한계](#7-참고-폴더-구조--문서--한계)

---

## 1. 프로젝트 소개

### 배경

국내에는 대출 · 카드 기록이 거의 없는 **금융이력부족자(씬파일러)가 약 1,107만 명**입니다 (금융위원회, 2018). 기존 신용평가는 금융 기록으로 점수를 매기기 때문에, 성실하게 살아온 사회초년생 · 주부 · 프리랜서도 판단할 근거가 없어 거절되기 쉽습니다.

AI로 심사할 때는 두 가지도 지켜야 합니다.

- **이유를 설명해야 한다** - AI 심사 결과에 대해 고객은 설명을 요구할 수 있습니다 (신용정보법 제36조의2).
- **차별하면 안 된다** - 성별 · 나이로 대출 조건을 차별할 수 없습니다 (금융소비자보호법 제15조, 금융분야 AI 가이드라인).

### 목표

<table>
<tr><th nowrap>목표</th><th>방법</th></tr>
<tr><td nowrap>금융 기록 밖의 정보로 평가</td><td>금융 정보 10개에 <b>대안 데이터 5개</b>(통신비 정상납부율 · 공과금 납부율 · 소비 일관성 · 정기결제 건수 · 앱 로그인 빈도)를 더해 연체 확률 예측</td></tr>
<tr><td nowrap>결과의 이유를 설명</td><td><b>SHAP</b>으로 고객마다 결과에 영향을 준 정보와 승인 조건을 제시</td></tr>
<tr><td nowrap>차별하지 않았음을 증명</td><td><b>DI Ratio · Equalized Odds</b>로 성별 · 연령대를 점검하고, 기준을 넘으면 보정</td></tr>
<tr><td nowrap>결과를 믿을 수 있게 검증</td><td>Test AUC · KS · PSI, <b>ANOVA · Tukey HSD</b>로 성능 차이가 우연이 아님을 확인</td></tr>
</table>

### 데이터와 모델

- **데이터**: Kaggle GMSC(Give Me Some Credit) 150,000명. 정답은 "2년 안 90일 이상 연체"(6.68%)이고, 대안 데이터는 시뮬레이터로 만들었습니다.
- **모델**: 데이터 3종(전통 · 대안 · 통합) × 알고리즘 3종(Logistic Regression · XGBoost · LightGBM) × 불균형 처리 2종 = **18개 모델을 5-Fold 교차검증**으로 비교해, 통합 데이터 · LightGBM(`is_unbalance`)을 최종 모델로 골랐습니다.
- **분할**: Train / Validation / Test = 70 : 15 : 15. Test는 최종 모델로 한 번만 평가했습니다.

### 성과

| 항목 | 목표 | 결과 |
| --- | :---: | :---: |
| Test AUC-ROC | 0.78 이상 | **0.889** |
| Test KS | 0.28 이상 | **0.613** |
| PSI (Train vs Test) | 0.1 미만 | **0.0004** |
| 씬파일러 AUC 향상 (대안 데이터 추가) | +0.03 이상 | **+0.066** |
| 공정성 DI Ratio (보정 후) | 0.8 \~ 1.25 | **0.99** (연령대, 보정 전 1.254) |
| Equalized Odds 차이 (보정 후) | 0.10 이하 | **TPR 0.04 · FPR 0.06** |
| ANOVA | 1개 이상 p < 0.05 | **두 검증 모두 p < 0.001** |
| `/predict` 응답 시간 | 2초 이내 | **0.1초 이하** (서버 재기동 후 첫 호출 0.06초) |
| pytest | 10개 이상 | **225개 통과** |

같은 승인율(76.8%)에서 금융 정보만 쓴 기존 방식보다 **연체율을 2.07%에서 1.72%로 16.5% 줄였습니다** (보너스 과제: 비교 실험 모의 시행).

---

## 2. 주요 기능

대출 심사 담당자가 쓰는 대시보드 5개 화면과, 화면에 결과를 주는 API로 이루어져 있습니다.

<table>
<tr><th nowrap>화면</th><th>기능</th></tr>
<tr><td nowrap><b>고객 심사</b></td><td>이름 · 주민등록번호로 은행 기록을 불러오고(1/3), 소득 · 부양가족을 확인하고(2/3), 신용정보 · 대안정보를 확인한 뒤(3/3) 심사를 실행합니다. 승인 · 거절, 신용 점수(0 ~ 1000), A ~ E 등급, 연체 확률과 함께 거절 사유 또는 승인에 도움이 된 정보 3가지를 보여 줍니다.</td></tr>
<tr><td nowrap><b>XAI 분석</b></td><td>SHAP으로 위험을 높인 정보 · 낮춘 정보 Top 5를 동일 연령대 평균과 비교해 설명합니다. 평균 고객에서 이 고객의 연체 확률까지 정보 하나씩 더해 가는 Waterfall과, 전체 고객 기준 변수 중요도도 봅니다. 거절 고객은 <b>승인되려면</b> 탭에서 바꿀 수 있는 정보만 움직여 승인 조건을 제안받습니다(Counterfactual).</td></tr>
<tr><td nowrap><b>공정성</b></td><td>성별 · 연령대별 승인율로 DI Ratio와 Equalized Odds(TPR · FPR 차이)를 계산하고, 집단별 승인 기준선 조정(Threshold Adjustment) 전후를 비교합니다.</td></tr>
<tr><td nowrap><b>모델 성능</b></td><td>AUC · KS · PSI · 씬파일러 AUC 향상 목표 달성 여부, ROC · Precision-Recall 곡선, 혼동행렬을 봅니다. 경기 악화 등 시나리오별 점수 PSI와 변수별 CSI로 데이터 변화를 감지합니다.</td></tr>
<tr><td nowrap><b>통계 검증</b></td><td>One-way ANOVA 두 가지(데이터 종류별 · 알고리즘별)와 Tukey HSD 짝 비교, 95% 신뢰구간, 고객 유형 × 모델 구성 Two-way ANOVA(보너스 과제)를 봅니다.</td></tr>
</table>

### 시스템 구조

![시스템 구조: 대출 심사 담당자는 Streamlit 대시보드를 쓰고, 대시보드는 HTTP로만 FastAPI 심사 API에 묻는다. API는 모델 파일과 검증 결과를 읽고, 오프라인 학습 파이프라인이 모델과 검증 결과를 만들어 MLflow에 기록한다](docs/images/architecture.png)

- 대시보드는 모델 파일을 직접 읽지 않고 **API로만** 결과를 받습니다.
- 주요 API: `POST /customers/lookup` · `/predict` · `/explain` · `/counterfactual`, `GET /fairness` · `/metrics` · `/anova` · `/drift` · `/screenings`. 모든 응답은 Pydantic 스키마를 따르고, Swagger UI(`/docs`)에서 확인할 수 있습니다.
- 학습한 모델 18개와 최종 모델은 MLflow에 기록합니다.

### 신용 점수와 등급

신용 점수는 연체 확률을 PDO 스코어카드 식(기준 500점 @ odds 1:1, PDO 50)으로 바꾼 0 \~ 1000점입니다. 연체 확률 50% 미만, 곧 500점 이상이면 승인합니다.

| 등급 | 점수 | 결과 |
| :---: | :---: | :---: |
| A | 600 이상 | 승인 |
| B | 545 \~ 599 | 승인 |
| C | 500 \~ 544 | 승인 |
| D | 439 \~ 499 | 거절 |
| E | 439 미만 | 거절 |

---

## 3. 사용 기술

<table>
<tr><th nowrap>분류</th><th>기술</th><th>쓰임</th></tr>
<tr><td nowrap>언어</td><td><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"></td><td>전체</td></tr>
<tr><td nowrap>데이터 · 모델</td><td><img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" alt="pandas"> <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy"> <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn"> <img src="https://img.shields.io/badge/XGBoost-189FDD" alt="XGBoost"> <img src="https://img.shields.io/badge/LightGBM-9ACD32" alt="LightGBM"> <img src="https://img.shields.io/badge/imbalanced--learn-5A6C7D" alt="imbalanced-learn"></td><td>전처리, 18개 모델 학습 · 교차검증, SMOTE</td></tr>
<tr><td nowrap>설명 (XAI)</td><td><img src="https://img.shields.io/badge/SHAP-FF4B4B" alt="SHAP"> <img src="https://img.shields.io/badge/LIME-7CB342" alt="LIME"></td><td>고객별 · 전체 설명, SHAP과 LIME 비교 (보너스 과제)</td></tr>
<tr><td nowrap>공정성 · 통계</td><td><img src="https://img.shields.io/badge/Fairlearn-4B8BBE" alt="Fairlearn"> <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white" alt="SciPy"></td><td>DI Ratio · Equalized Odds 교차 확인, ANOVA · Tukey HSD</td></tr>
<tr><td nowrap>API</td><td><img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI"> <img src="https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white" alt="Pydantic"> <img src="https://img.shields.io/badge/Uvicorn-2F3E46" alt="Uvicorn"></td><td>고객 조회 · 심사 · 설명 · 검증 결과 API</td></tr>
<tr><td nowrap>화면</td><td><img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"> <img src="https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white" alt="Plotly"></td><td>대시보드 5개 화면</td></tr>
<tr><td nowrap>실험 관리</td><td><img src="https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white" alt="MLflow"></td><td>모델 18개 기록, 최종 모델 Staging 등록</td></tr>
<tr><td nowrap>실행 · 테스트</td><td><img src="https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white" alt="Docker Compose"> <img src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest"></td><td>API · 대시보드 · MLflow 한 번에 실행, 단위 테스트</td></tr>
</table>

정확한 버전은 [`requirements.txt`](requirements.txt)에 있습니다.

---

## 4. 실행 방법

### Docker Compose (권장)

Docker만 있으면 됩니다. `.env` 없이도 실행되고, 학습된 모델과 검증 결과가 저장소에 들어 있어 바로 심사할 수 있습니다.

```bash
git clone https://github.com/Dongyang-Mirae-University-software/xai-credit-scoring.git
cd xai-credit-scoring
docker compose up --build
```

| 서비스 | 주소 |
| --- | --- |
| 대시보드 | http://localhost:8501 |
| API 문서 (Swagger UI) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

대시보드 고객 심사 1/3 화면에서 아래 시연용 고객으로 시작해 보세요. 모두 가짜 이름 · 번호입니다.

| 이름 | 주민등록번호 | 결과 |
| --- | --- | --- |
| 남궁 | 940307-1111111 | 씬파일러 · 승인 (A등급 702점) |
| 명진 | 940307-2222222 | 일반 고객 · 거절 (E등급 162점) |

### 로컬 실행 (Python 3.12)

```bash
pip install -r requirements.txt

# 터미널 1 - API
uvicorn src.api.main:app --port 8000

# 터미널 2 - 대시보드
streamlit run src/dashboard/app.py
```

### 학습 파이프라인 다시 돌리기

```bash
python main_step1.py   # 데이터 로드 · 대안 데이터 생성 · 전처리 · 분할
python main_step2.py   # 모델 18개 학습 · 5-Fold 교차검증 · 최종 모델 선택
python main_step3.py --model models/lightgbm_is_unbalance_integrated_v1.0.joblib \
    --baseline-model models/lightgbm_is_unbalance_financial_only_v1.0.joblib   # 성능 · SHAP
python main_step4.py --model models/lightgbm_is_unbalance_integrated_v1.0.joblib --reweighting   # 공정성
python main_step5.py   # ANOVA · Tukey HSD
python main_step6.py   # 검증 결과 요약
```

보너스 과제는 `main_bonus_*.py`(LIME 비교 · 승인 조건 · Two-way ANOVA · 데이터 변화 · 비교 실험)로 실행합니다.

### 테스트

```bash
pytest
```

### 환경 변수

`.env.example`을 `.env`로 복사해 씁니다. 모든 값에 기본값이 있어 없어도 실행됩니다. `.env`는 git에 올리지 않습니다.

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `API_PORT` · `DASHBOARD_PORT` · `MLFLOW_PORT` | 8000 · 8501 · 5000 | Docker Compose에서 열 포트 |
| `MLFLOW_TRACKING_URI` | 없음 (로컬 `./mlruns`) | 실험을 기록할 MLflow 서버 주소 |
| `MLFLOW_TRACKING_USERNAME` · `MLFLOW_TRACKING_PASSWORD` | 없음 | MLflow 서버 로그인 정보 (`.env`에만 적기) |
| `API_BASE_URL` | `http://localhost:8000` | 대시보드가 부를 API 주소 |
| `APPROVAL_THRESHOLD` | 0.5 | 연체 확률이 이 값 미만이면 승인 |

---

## 5. 결과 화면

모두 실제 대시보드에서 캡처했습니다.

### 고객 심사

| 승인 - 씬파일러 남궁 (A등급 · 702점) | 거절 - 일반 고객 명진 (E등급 · 162점) |
| --- | --- |
| ![승인 결과: 신용 점수 702점, A등급, 연체 확률 5.8%, 승인에 도움이 된 정보 3가지](docs/images/screening_approved.png) | ![거절 결과: 신용 점수 162점, E등급, 연체 확률 99.1%, 거절 사유 3가지(정기결제 9건, 90일 이상 연체 3회, 앱 로그인 16/30일)와 동일 연령대 평균](docs/images/screening_rejected.png) |

### XAI 분석

| 왜 거절됐나 - SHAP 요약 | 무엇을 바꾸면 승인되나 - 승인 조건 |
| --- | --- |
| ![XAI 분석 요약: 정기결제와 90일 이상 연체 횟수가 거절의 가장 큰 이유, 위험을 높인 정보 11개와 낮춘 정보 4개](docs/images/xai.png) | ![승인 조건: 정기결제 9건에서 12건, 월 소득 497만원에서 621만원 등 5가지를 함께 바꾸면 연체 확률 99.1%에서 49.3%, 신용 점수 162점에서 502점으로 승인](docs/images/counterfactual.png) |

### 공정성

![공정성: 연령대 DI 0.99 통과(보정 전 1.254), 성별 DI 0.99, 보정 전후 승인율, TPR 차이 0.15에서 0.04, FPR 차이 0.18에서 0.06](docs/images/fairness.png)

### 모델 성능

![모델 성능: AUC 0.889, KS 0.613, 씬파일러 AUC 향상 +0.066, PSI 0.001 미만 모두 달성, ROC · Precision-Recall 곡선, 혼동행렬](docs/images/performance.png)

### 통계 검증

![통계 검증: One-way ANOVA 검증 1 F=39.2, 검증 2 F=51.2 모두 차이 있음, 95% 신뢰구간, Tukey HSD 짝 비교](docs/images/statistical_test.png)

---

## 6. 팀원별 역할

<table>
<tr><th nowrap>이름</th><th nowrap>역할</th><th>맡은 일</th></tr>
<tr><td nowrap>이윤아</td><td nowrap>팀장 · 프론트엔드</td><td>화면 설계, Streamlit 대시보드 5개 화면, 보너스 과제 결과 화면(승인 조건 · 데이터 변화 · 비교 실험 · Two-way ANOVA), GitHub 저장소 · Docker 초기 구성</td></tr>
<tr><td nowrap>이재희</td><td nowrap>데이터 · 모델</td><td>데이터 로드, 대안 데이터 시뮬레이터, 전처리 · 분할(<code>main_step1</code>), 모델 18개 학습 · 5-Fold 교차검증 · 최종 모델 선택(<code>main_step2</code>)</td></tr>
<tr><td nowrap>이하늘</td><td nowrap>백엔드 · 인프라</td><td>API · DB 설계, FastAPI · Pydantic 스키마, 심사 이력 · 데이터 변화 API, 신용 점수 산식, Docker Compose, 팀 MLflow 서버</td></tr>
<tr><td nowrap>남궁명진</td><td nowrap>모델 분석 · XAI · 공정성</td><td>성능 평가, SHAP 해석 · 거절 사유, 공정성 · 편향 완화, ANOVA(<code>main_step3~6</code>), 보너스 과제 5종(<code>main_bonus_*</code>), 승인 조건 API, 실험 리포트</td></tr>
</table>

통합 테스트 · 버그 수정, 문서, 발표는 모두 함께 했습니다.

---

## 7. 참고: 폴더 구조 · 문서 · 한계

```
xai-credit-scoring/
├── main_step1.py ~ main_step6.py   # 학습 파이프라인 단계
├── main_bonus_*.py                 # 보너스 과제 5종
├── src/
│   ├── data/          # 로드 · 대안 데이터 시뮬레이터 · 전처리
│   ├── models/        # 18개 모델 학습 · 교차검증 · 최종 선택
│   ├── explainer/     # 성능 지표 · SHAP · 거절 사유 문장
│   ├── fairness/      # DI Ratio · Equalized Odds · 편향 완화
│   ├── statistics/    # ANOVA · Tukey HSD
│   ├── api/           # FastAPI
│   └── dashboard/     # Streamlit 대시보드
├── models/            # 최종 모델 · 스케일러
├── outputs/           # 검증 결과 (API가 읽는 JSON)
├── data/              # GMSC 원본 · 시연용 고객
├── docs/              # 실험 리포트 · 문서 · 그림
├── tests/             # pytest
└── docker-compose.yml # api · dashboard · mlflow
```

| 문서 | 내용 |
| --- | --- |
| [실험 리포트](docs/report_draft.md) ([PDF](docs/experiment_report.pdf)) | 문제 정의 · EDA · 시뮬레이터 · 모델 비교 · XAI · 공정성 · ANOVA · 결론 |
| [변수 이름 · 단위](docs/column_spec.md) | 입력 15개의 이름 · 단위 · 월소득 환산 |
| [대안 데이터 시뮬레이션](docs/alt_data_simulation.md) | 시뮬레이터 설계와 보정 실험 |
| [모델 기록](models/README.md) | 최종 모델 · 스케일러 변경 이력 |
| [Git 규칙](docs/git_conventions.md) | 브랜치 · 커밋 · PR 규칙 |

### 한계

- 대안 데이터는 실제 납부 기록이 아니라 시뮬레이터로 만든 값입니다. 실제 통신 · 공과금 기록으로 다시 검증해야 합니다.
- 불균형 처리 때문에 연체 확률이 실제 연체율보다 높게 나옵니다 (순위 성능은 AUC로 확인). 확률 보정 후 등급 구간을 다시 정해야 합니다.
- GMSC에 카드 이용 기간이 없어, 씬파일러를 "연체 기록 결측 2개 이상" 또는 "보유 대출 · 신용 한도 1개 이하이면서 담보대출 0개 · 연체 0회"로 정의했습니다.
