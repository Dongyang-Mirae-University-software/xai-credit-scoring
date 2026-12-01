"""대시보드 거절 사유 문장: 모든 칸을 화면 이름 · 해요체로 (#200)"""
import pytest

from src.dashboard.features import reason_sentence

API = '{} 대비 높습니다'  # API 문장은 쓰지 않는지 확인용


@pytest.mark.parametrize('feature, current, reference, expected', [
    # 금융 칸: 카드 제목과 같은 이름, 해요체 (전에는 API 문장 「한도 사용 비율이 … 높습니다」 그대로)
    ('RevolvingUtilizationOfUnsecuredLines', 0.89, 0.48,
     '신용한도 사용률이 89%로, 동일 연령대 평균(48%) 대비 높아요'),
    ('DebtRatio', 0.58, 0.35, '부채비율이 58%로, 동일 연령대 평균(35%) 대비 높아요'),
    ('MonthlyIncome', 2_100_000, 5_420_886, '월 소득이 210만원으로, 동일 연령대 평균(542만원) 대비 낮아요'),
    ('NumberOfTime30-59DaysPastDueNotWorse', 1, 0.3,
     '30-59일 연체 횟수가 1회로, 동일 연령대 평균(0.3회) 대비 많아요'),
    # 대안정보: 원천 기록 모양 (기존 동작 유지)
    ('telecom_payment_rate', 0.79, 0.88, '통신요금이 19 / 24개월로, 동일 연령대 평균(21 / 24개월) 대비 적어요'),
    ('spending_consistency', 45, 89, '소비 일관성이 45점으로, 동일 연령대 평균(89점) 대비 낮아요'),
])
def test_sentence_uses_screen_name_and_haeyo(feature, current, reference, expected):
    text = reason_sentence(feature, current, reference, API)
    assert text == expected
    assert '습니다' not in text


def test_whole_population_reference_kept():
    # API 가 연령대를 몰라 전체 평균과 비교한 문장이면 '전체 평균' 을 그대로 쓴다
    text = reason_sentence('DebtRatio', 0.58, 0.35, '부채 비율이 58%로, 전체 평균(35%) 대비 높습니다')
    assert text == '부채비율이 58%로, 전체 평균(35%) 대비 높아요'


def test_without_reference_and_without_value():
    assert reason_sentence('DebtRatio', 0.58, None, 'x') == '부채비율이 58%예요'
    assert reason_sentence('NumberOfTimes90DaysLate', 3, None, 'x') == '90일 이상 연체 횟수가 3회예요'
    assert reason_sentence('DebtRatio', None, 0.35, 'API 문장') == 'API 문장'
