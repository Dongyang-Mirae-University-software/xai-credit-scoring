"""서버 기동 때 모델 미리 불러오기 (첫 /predict 가 대시보드 대기 5초를 넘던 문제)."""
import pytest
from fastapi.testclient import TestClient

from src.api import main, model


@pytest.mark.skipif(not model.ready(), reason='models/ 에 모델 파일이 없음')
def test_warm_loads_model_and_explainer():
    model._load_artifacts.cache_clear()
    model._load_explainer.cache_clear()
    model.warm()
    assert model._load_artifacts.cache_info().currsize == 1
    assert model._load_explainer.cache_info().currsize == 1


def test_warm_failure_does_not_raise(monkeypatch):
    monkeypatch.setattr(model, 'ready', lambda: True)
    monkeypatch.setattr(model, '_artifacts', lambda: (_ for _ in ()).throw(OSError('broken file')))
    model.warm()  # 예외 없이 끝나야 한다 (서버를 멈추지 않음)


@pytest.mark.parametrize('flag, expected', [(None, 1), ('0', 0)])
def test_lifespan_starts_warmup_unless_disabled(monkeypatch, flag, expected):
    calls = []
    monkeypatch.setattr(model, 'warm', lambda: calls.append(1))
    if flag is None:
        monkeypatch.delenv('API_WARMUP', raising=False)
    else:
        monkeypatch.setenv('API_WARMUP', flag)
    with TestClient(main.app) as client:
        assert client.get('/health').status_code == 200
    for t in __import__('threading').enumerate():
        if t.name == 'model-warmup':
            t.join(timeout=5)
    assert len(calls) == expected
