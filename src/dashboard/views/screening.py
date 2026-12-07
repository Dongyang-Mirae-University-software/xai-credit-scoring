"""고객 심사 페이지 (은행 창구 기준, 한 화면씩 넘긴다)

흐름 (components/customer_form)
- 1/3 본인 확인: 이름 + 주민등록번호 → 정보 조회
- 2/3 신청 정보: 월소득 · 부양가족 수 → 동의(개인 · 신용 · 대안정보) → 불러오기 연출
- 3/3 전체 확인: 모든 정보 → 틀린 항목만 고치고 심사 실행 (결과는 서버 이력에 바로 남는다)
- 결과 화면: 정보 수정 → 3/3, 상담 마치기 → 1/3
고객 번호(customer_id)는 화면에 보이지 않는다. 고객 구분 · 서버 이력 · XAI 목록 같은 내부 구분에만 쓴다.
- 로고 · 사이드바 '고객 심사' → 언제나 1/3
"""
import math
from html import escape
from pathlib import Path

import streamlit as st

import api_client
import features as F
from components import connection
from components import customer_form as CF
from components import ui
from components.api_error import api_error_html

CSS_PATH = Path(__file__).with_suffix(".css")
# 결과 화면의 거절 사유 개수. 과제 노션 「신용 거절 시 최소 3가지 이상 주요 사유를 제시」.
# 고객에게 안내할 주요 사유만 두고, Top 5 · SHAP 기여도는 XAI 분석에서 본다 (#213)
REASON_LIMIT = 3

# 등급 → 위험도 (A·B 저위험 / C 중위험 / D·E 고위험) → 색 (ok / mid / fail)
GRADE_RISK = {"A": "low", "B": "low", "C": "mid", "D": "high", "E": "high"}
RISK_LABELS = {"low": "저위험", "mid": "중위험", "high": "고위험"}
RISK_TONE = {"low": "ok", "mid": "mid", "high": "fail"}


# ---------------------------------------------------------------------------
# 첫 화면 (디자인 01)
# ---------------------------------------------------------------------------
def _start_view():
    """1/3 본인 확인 카드."""
    CF.render_identify(disabled=connection.is_down())  # API 가 꺼져 있으면 조회 · 진행 버튼을 끈다 (시안 #api-down)


# ---------------------------------------------------------------------------
# 결과 화면 (#213): 고객 정보 카드 → 계기판 · 판정 / 연체 확률 → 거절 사유 3가지(승인이면 승인에 도움이 된 정보 3가지) → 승인되려면 · 판단 근거 자세히
# ---------------------------------------------------------------------------
def _info_html(profile, result):
    """고객 정보 카드: 고객 · 나이 · 성별 · 월소득 · 부채비율 · 연체 기록 · 고객 유형."""
    counts = [profile[f] for f, _ in CF.DELINQUENCY_FIELDS if profile[f] is not None]  # None = 기록 없음
    late = sum(int(c) for c in counts)
    age_gender = " · ".join(str(p) for p in (f'{profile["age"]}세', profile.get("gender")) if p)
    cells = [("고객", profile.get("name") or "-"), ("나이 · 성별", age_gender),
             ("월소득", f'{profile["MonthlyIncome"] / 10_000:,.0f}만원'), ("부채비율", f'{profile["DebtRatio"]:.0f}%'),
             ("연체 기록", f"{late}회" if late else ("기록 없음" if not counts else "없음"))]
    html = "".join(f'<div class="scr-info-cell"><span>{k}</span><b>{escape(str(v))}</b></div>' for k, v in cells)
    thin = result.get("is_thin_filer")
    html += (f'<div class="scr-info-cell"><span>고객 유형</span>'
             f'<b class="{"accent" if thin else ""}">{"씬파일러" if thin else "일반 고객"}</b></div>')
    return f'<section class="scr-card scr-info">{html}</section>'


def _health():
    try:
        return api_client.health()
    except Exception:
        return {}


def _approval_score(result):
    """승인 기준 점수: 그 결과를 낸 /predict 응답의 approval_score, 없으면 /health 의 것. 둘 다 없으면 None (점선 없음)."""
    return result.get("approval_score", _health().get("approval_score"))


def _grade_range(grade, scale, low, high):
    """등급의 점수 구간 (예: E → (0, 438)). grade_scale 이 없거나 등급이 없으면 None."""
    lower = low
    for g, upper in scale or ():
        if g == grade:
            return lower, min(upper - 1, high)
        lower = upper
    return None


# 계기판 (SVG 400 × 240): 가운데 (200, 206), 반지름 160, 띠 두께 34.
# st.html 은 <svg> 를 지우므로(HTML 만 허용) data URI <img> 로 넣는다 → 색은 페이지 토큰 대신 같은 값을 직접 쓴다
GAUGE_C, GAUGE_R, GAUGE_W = (200, 206), 160, 34
GRADE_COLORS = {"E": "#F04452", "D": "#FF8E8E", "C": "#FFC342", "B": "#7DD3A8", "A": "#03A94D"}
TONE_COLORS = {"ok": "#038740", "mid": "#A36500", "fail": "#D22030"}
INK, INK_2, INK_3 = "#191F28", "#4E5968", "#8B95A1"
GAUGE_FONT = "Pretendard, 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif"


def _gauge_point(score, low, high, radius):
    """점수 → 반원 위 좌표 (왼쪽 끝 = low, 오른쪽 끝 = high, 점수에 비례)."""
    t = min(max((score - low) / (high - low), 0), 1)
    angle = math.pi * (1 - t)
    return GAUGE_C[0] + radius * math.cos(angle), GAUGE_C[1] - radius * math.sin(angle)


def _arc(a, b, low, high, color):
    r = GAUGE_R
    (x1, y1), (x2, y2) = _gauge_point(a, low, high, r), _gauge_point(b, low, high, r)
    return f'<path d="M{x1:.1f} {y1:.1f} A{r} {r} 0 0 1 {x2:.1f} {y2:.1f}" stroke="{color}"/>'


def _text(x, y, label, size=15, weight=700, color=INK_3):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}">{escape(label)}</text>')


def _gauge(score, grade, approval_score):
    """반원 계기판: 등급 구간 색(구간은 API /health 의 grade_scale), 승인 기준 점선, 바늘 = 신용 점수.
    구간 이름은 양 끝 등급과 가운데 묶음(예: E · D~B · A)만 적는다 (가운데 구간이 45~60점으로 좁다)."""
    health = _health()
    scale, (low, high) = health.get("grade_scale") or [], health.get("score_range") or (0, 1000)
    r, (cx, cy) = GAUGE_R, GAUGE_C
    bounds, lower = [], low
    for g, upper in scale:
        bounds.append((g, lower, min(upper, high)))
        lower = min(upper, high)
    arcs = "".join(_arc(a, b, low, high, GRADE_COLORS.get(g, "#D1D6DB")) for g, a, b in bounds) \
        or _arc(low, high, low, high, "#E5E8EB")  # 구간을 못 받으면 회색 띠 하나
    parts = [f'<g fill="none" stroke-width="{GAUGE_W}">{arcs}</g>']

    if len(bounds) >= 3:
        tone = TONE_COLORS[RISK_TONE[GRADE_RISK.get(grade, "high")]]
        groups = [(bounds[0][0], bounds[0][1], bounds[0][2], [bounds[0][0]]),
                  (f"{bounds[1][0]}~{bounds[-2][0]}", bounds[1][1], bounds[-2][2], [b[0] for b in bounds[1:-1]]),
                  (bounds[-1][0], bounds[-1][1], bounds[-1][2], [bounds[-1][0]])]
        for label, a, b, members in groups:
            x, y = _gauge_point((a + b) / 2, low, high, r + GAUGE_W / 2 + 18)
            parts.append(_text(x, y + 5, label, color=tone if grade in members else INK_3))

    if approval_score is not None:
        x1, y1 = _gauge_point(approval_score, low, high, r - GAUGE_W / 2 - 4)
        x2, y2 = _gauge_point(approval_score, low, high, r + GAUGE_W / 2 + 4)
        tx, ty = _gauge_point(approval_score, low, high, r - GAUGE_W / 2 - 32)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK}" '
                     f'stroke-width="2.5" stroke-dasharray="3 3"/>')
        parts.append(_text(tx, ty + 5, f"승인 {approval_score}", 14, 500, INK_2))

    nx, ny = _gauge_point(score, low, high, r - GAUGE_W / 2 - 34)
    parts.append(f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{INK}" stroke-width="6" '
                 f'stroke-linecap="round"/><circle cx="{cx}" cy="{cy}" r="11" fill="{INK}"/>')
    parts.append(_text(cx - r, cy + 30, str(low), 14, 400))
    parts.append(_text(cx + r, cy + 30, str(high), 14, 400))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="240" viewBox="0 0 400 240" '
           f'font-family="{GAUGE_FONT}">{"".join(parts)}</svg>')
    return (f'<img class="scr-gauge" src="{ui.data_uri(svg)}" width="400" height="240" '
            f'alt="신용 점수 {score}점 ({low}~{high}점)">')


def _decision_html(result, explain):
    """위 두 칸: 왼쪽 계기판 + 판정 · 신용 점수 · 승인 기준과의 차이 · 리스크 등급, 오른쪽 연체 확률."""
    approved = result["approval_status"] == "APPROVED"
    tone = "ok" if approved else "fail"
    grade, score, prob = result["risk_grade"], result["credit_score"], result["default_probability"]
    health = _health()
    low, high = health.get("score_range") or (0, 1000)
    cut = _approval_score(result)

    gap = ""
    if cut is not None:
        diff = score - cut
        gap = (f'<p>승인 기준 {cut}점보다 <b class="{tone}">{abs(diff)}점 {"높아요" if diff > 0 else "낮아요"}</b></p>'
               if diff else f"<p>승인 기준 {cut}점과 같아요</p>")
    risk = GRADE_RISK.get(grade, "high")
    span = _grade_range(grade, health.get("grade_scale"), low, high)
    grade_line = (f'<p>리스크 등급 <b class="{RISK_TONE[risk]}">{escape(grade)} ({RISK_LABELS[risk]})</b>'
                  + (f" · {span[0]}~{span[1]}점" if span else "") + "</p>")

    avg = ""
    base = explain.get("base_value")
    if base is not None:
        avg = f"평균 고객 {100 / (1 + math.exp(-base)):.0f}%"
    threshold = result.get("approval_threshold")
    if threshold is not None:
        avg += (" · " if avg else "") + f"승인 기준 {threshold * 100:.0f}% 미만"
    count = round(prob * 100)
    return f"""
    <div class="scr-top">
      <section class="scr-card scr-judge">
        {_gauge(score, grade, cut)}
        <div class="scr-judge-text">
          <strong class="scr-verdict {tone}"><span class="scr-label">판정</span>{'승인' if approved else '거절'}<small>{'APPROVED' if approved else 'REJECTED'}</small></strong>
          <span class="scr-label">신용 점수</span>
          <strong class="scr-big {tone}">{score}<small>/ {high}</small></strong>
          {gap}{grade_line}
        </div>
      </section>
      <section class="scr-card scr-prob">
        <span class="scr-label">연체 확률</span>
        <strong class="scr-prob-big {'' if approved else 'fail'}">{prob * 100:.1f}%</strong>
        <p class="scr-prob-avg">{avg}</p>
        <p>비슷한 고객 100명 중 약 {count}명이 2년 안에 연체할 수준이에요</p>
      </section>
    </div>"""


def _bar(label, value, top, feature, cls):
    """사유 카드의 비교 막대 한 줄 (이 고객 / 동일 연령대 평균). 두 값 중 큰 쪽이 100%."""
    width = max(abs(float(value)) / top * 100, 2)
    return (f'<div class="scr-rc-bar {cls}"><span>{label}</span><i><b style="width:{width:.1f}%"></b></i>'
            f'<em>{escape(F.fmt_value(feature, value))}</em></div>')


def _reasons_html(explain):
    """거절 사유 3가지 카드: 사유 순위 · 묶음 / 항목 이름 / 이 고객 값 / 평균과 비교 막대 / 고객 안내 문장."""
    cards = []
    for i, r in enumerate((explain.get("rejection_reasons") or [])[:REASON_LIMIT], 1):
        feature, current, reference = r["feature"], r.get("current_value"), r.get("reference_value")
        bars = ""
        if current is not None and reference is not None:
            top = max(abs(float(current)), abs(float(reference))) or 1
            bars = (f'<div class="scr-rc-bars">{_bar("이 고객", current, top, feature, "me")}'
                    f'{_bar("동일 연령대 평균", reference, top, feature, "avg")}</div>')
        cards.append(
            f'<article class="scr-card scr-rc"><span class="scr-rc-rank">사유 {i} · '
            f'{F.GROUP_LABELS[F.group_of(feature)]}</span><h3>{escape(F.name(feature))}</h3>'
            f'<strong>{escape(F.fmt_value(feature, current))}</strong>{bars}'
            f'<p>{escape(F.reason_sentence_formal(feature, current, reference))}</p></article>')
    if not cards:
        return '<p class="scr-rc-empty">거절 사유를 받지 못했어요</p>'
    return f'<div class="scr-rcs">{"".join(cards)}</div>'


def _helps_html(explain, profile):
    """승인 고객: 연체 위험을 가장 많이 낮춘 정보 3가지 카드 (SHAP 음수 상위). 값은 심사 요청 단위(profile)."""
    shap = explain.get("shap_values") or {}
    downs = sorted(((f, v) for f, v in shap.items() if v < 0), key=lambda kv: kv[1])[:REASON_LIMIT]
    cards = []
    for i, (feature, _) in enumerate(downs, 1):
        label, value = F.name(feature), F.fmt_input(feature, profile.get(feature))
        sentence = f'{label}{F.josa(label, "이", "가")} {value}{F.euro(value)} 연체 위험을 낮췄습니다.'
        cards.append(
            f'<article class="scr-card scr-rc ok"><span class="scr-rc-rank">이유 {i} · '
            f'{F.GROUP_LABELS[F.group_of(feature)]}</span><h3>{escape(label)}</h3>'
            f'<strong>{escape(value)}</strong><p>{escape(sentence)}</p></article>')
    if not cards:
        return '<p class="scr-rc-empty">승인 이유를 받지 못했어요</p>'
    return f'<div class="scr-rcs">{"".join(cards)}</div>'


def _action(key, title, desc, tab):
    """아래 칸 하나: 카드 전체가 버튼 (누르면 이 고객의 XAI 분석 해당 탭으로)."""
    with st.container(key=key):
        st.html(f'<div class="scr-act"><b>{title}</b><span>{desc}</span><i aria-hidden="true">→</i></div>')
        if st.button(title, key=f"{key}-btn"):
            st.session_state["xai_tab"] = tab
            st.switch_page("views/xai.py")


def _result_view():
    current = st.session_state.scr_current
    profile, result = current["profile"], current["result"]
    approved = result["approval_status"] == "APPROVED"
    try:
        explain, explain_error = CF.get_explain(result["customer_id"]), None
    except Exception as e:
        explain, explain_error = {}, e

    # 머리: 제목 (왼쪽), 정보 수정 · 상담 마치기 (오른쪽). 위쪽 맞춤이라 제목이 다른 페이지와 같은 줄에 온다 (#218)
    with st.container(key="scr-result-head", horizontal=True, vertical_alignment="top"):
        st.html('<div class="ui-page-head"><div><h1>심사 결과</h1></div></div>')
        with st.container(key="scr-result-actions", horizontal=True, gap="small"):
            st.button("정보 수정", key="scr-edit", on_click=CF.edit, args=(profile,),
                      disabled=connection.is_down())
            st.button("상담 마치기", key="scr-end", on_click=CF.end_consult)

    st.html(_info_html(profile, result) + _decision_html(result, explain))

    # 거절: 거절 사유 3가지 (과제 노션 최소 3가지). 승인: 승인에 도움이 된 정보 3가지 (빈 화면이 되지 않게)
    if explain_error is not None:
        st.html(api_error_html("POST /explain", explain_error, "banner"))
    elif not approved:
        st.html(f'<h2 class="scr-sec">거절 사유 {REASON_LIMIT}가지</h2>{_reasons_html(explain)}')
    else:
        st.html(f'<h2 class="scr-sec">승인에 도움이 된 정보 {REASON_LIMIT}가지</h2>{_helps_html(explain, profile)}')

    with st.container(key="scr-next", horizontal=True, gap=None):
        if not approved:
            _action("scr-go-cf", "승인되려면", "바꿀 수 있는 정보와 바꾼 뒤의 점수", "승인되려면")
            _action("scr-go-xai", "판단 근거 자세히", "거절 사유 5가지 전체 · 사유별 영향 크기 · SHAP Waterfall",
                    "거절 사유 Top 5")
        else:
            _action("scr-go-xai", "판단 근거 자세히", "연체 확률이 정해진 과정 · SHAP Waterfall · 모델이 보는 정보",
                    "연체 확률이 정해진 과정")


# ---------------------------------------------------------------------------
# 페이지
# ---------------------------------------------------------------------------
st.html(f"<style>{CF.workspace_css()}{CSS_PATH.read_text(encoding='utf-8')}{CF.css()}"
        + ui.mask_css(".st-key-frm-back button::before", "chevron", 16)
        + ui.mask_css(".st-key-apl-back button::before", "chevron", 16)
        + ui.mask_css(".st-key-agr-back button::before", "chevron", 16)
        + "</style>")
CF.init_state()
CF.take_pending()
_toast = st.session_state.pop("consult_toast", None)
if _toast:
    st.toast(_toast, icon=":material/check_circle:")


if st.session_state.scr_current is not None:
    _result_view()
elif st.session_state.scr_step == "apply":
    CF.render_apply(disabled=connection.is_down())
elif st.session_state.scr_step == "agree":
    CF.render_agree(disabled=connection.is_down())
elif st.session_state.scr_step == "loading":
    CF.render_loading()
elif st.session_state.scr_step == "judging":
    CF.render_judging()
elif st.session_state.scr_step == "confirm":
    CF.render_confirm(disabled=connection.is_down())
else:
    _start_view()
