"""
FastAPI 신용평가 API.

대시보드(Streamlit) 5개 화면이 쓰는 엔드포인트를 화면 순서대로 태그로 묶었다.
- /predict, /explain 은 models/ 의 최종 모델로 바로 계산한다.
- 나머지는 파이프라인(main_step3~5) 산출물 JSON 을 그대로 내보내며, 파일이 없으면 내장 예시를 돌려준다 (/health 의 reports 참고).

실행: uvicorn src.api.main:app --reload  →  http://localhost:8000/docs
"""
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import model
from src.api.routers import ab_test, anova, counterfactual, customers, drift, explain, fairness, health, metrics, predict, screenings

DESCRIPTION = """
XAI 기반 대안신용평가 시스템 API. 대시보드는 모델 파일을 직접 열지 않고 이 API 로만 통신한다.
"""

TAGS = [
    {'name': '시스템', 'description': '상태 확인'},
    {'name': '01 고객 심사', 'description': '고객 입력 → 신용점수·등급·승인 여부'},
    {'name': '02 XAI 분석', 'description': 'SHAP 전역 중요도, 개별 고객 Waterfall, 거절 사유 Top 5'},
    {'name': '03 공정성', 'description': 'DI Ratio · Equalized Odds, Bias Mitigation 전/후'},
    {'name': '04 모델 성능', 'description': 'AUC·KS·PSI, 혼동행렬, ROC/PR 곡선, 후보 모델 비교, A/B 테스트 (기존 CB 모델 비교)'},
    {'name': '05 통계 검증', 'description': 'One-way ANOVA · Tukey HSD, Two-way ANOVA (세그먼트 × 모델 구성)'},
    {'name': '06 모니터링', 'description': '데이터 드리프트 (PSI · CSI)'},
]

@asynccontextmanager
async def lifespan(_app):
    # 기동은 바로 끝내고(/health 즉시 응답), 모델은 백그라운드에서 미리 불러 첫 /predict 가 5초를 넘지 않게 한다.
    # API_WARMUP=0 이면 끈다 (첫 요청 때 불러옴)
    if os.getenv('API_WARMUP', '1') != '0':
        threading.Thread(target=model.warm, name='model-warmup', daemon=True).start()
    yield


app = FastAPI(title='XAI 기반 대안신용평가 API', version='1.0.0', description=DESCRIPTION, openapi_tags=TAGS,
              lifespan=lifespan)
for module in (health, predict, screenings, customers, explain, counterfactual, fairness, metrics, ab_test, anova, drift):
    app.include_router(module.router)


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
