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
import re
from html import escape
from pathlib import Path

import streamlit as st

import api_client
import config
import features as F
from components import connection
from components import customer_form as CF
from components import ui
from components.api_error import api_error_html

CSS_PATH = Path(__file__).with_suffix(".css")
REASON_LIMIT = 5  # 판단 근거 첫 묶음 (거절 사유 · 승인 요인 Top 5)
OTHER_LIMIT = 2   # 판단 근거 둘째 묶음 (반대 방향 정보 중 영향이 큰 것)

# 등급 → 위험도 (A·B 저위험 / C 중위험 / D·E 고위험) → 색 (ok / mid / fail)
GRADE_RISK = {"A": "low", "B": "low", "C": "mid", "D": "high", "E": "high"}
RISK_LABELS = {"low": "저위험", "mid": "중위험", "high": "고위험"}
RISK_TONE = {"low": "ok", "mid": "mid", "high": "fail"}
CONTRIBUTION_SUFFIX = re.compile(r"\s*\(기여도:\s*[-+−]?[\d.]+\)\s*$")



# ---------------------------------------------------------------------------
# 첫 화면 (디자인 01)
# ---------------------------------------------------------------------------
def _start_view():
    """1/3 본인 확인 카드."""
    CF.render_identify(disabled=connection.is_down())  # API 가 꺼져 있으면 조회 · 진행 버튼을 끈다 (시안 #api-down)


# ---------------------------------------------------------------------------
# 결과 화면 (2안): 위 두 칸 (계기판 · 판정 / 부도 확률) + 판단 근거 한 장
# ---------------------------------------------------------------------------
def _summary_html(profile, result):
    """제목 아래 한 줄: 이름 · 나이 · 성별 · 월 소득 · 부채비율 · 연체 · 고객 유형."""
    counts = [profile[f] for f, _ in CF.DELINQUENCY_FIELDS if profile[f] is not None]  # None = 기록 없음
    late = sum(int(c) for c in counts)
    parts = [profile.get("name") or "고객", f'{profile["age"]}세', profile.get("gender"),
             f'월 소득 {profile["MonthlyIncome"] / 10_000:,.0f}만원', f'부채비율 {profile["DebtRatio"]:.0f}%',
             f"연체 {late}회" if late else ("연체 기록 없음" if not counts else "연체 없음")]
    kind = "씬파일러" if result.get("is_thin_filer") else "일반 고객"
    return ('<p class="scr-summary">' + " · ".join(escape(str(p)) for p in parts if p)
            + f' · <b>{kind}</b></p>')


def _health():
    try:
        return api_client.health()
    except Exception:
        return {}


def _approval_score(result):
    """승인 기준 점수: 그 결과를 낸 /predict 응답의 approval_score, 없으면 /health 의 것. 둘 다 없으면 None (점선 없음)."""
    return result.get("approval_score", _health().get("approval_score"))


def _grade_range(grade, scale, low, high):
    """등급의 점수 구간 (예: E → (300, 462)). grade_scale 이 없거나 등급이 없으면 None."""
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
    구간 이름은 양 끝 등급과 가운데 묶음(예: E · D~B · A)만 적는다 (가운데 구간이 20점 안팎으로 좁다)."""
    health = _health()
    scale, (low, high) = health.get("grade_scale") or [], health.get("score_range") or (300, 850)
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
    """위 두 칸: 왼쪽 계기판 + 판정 · 신용 점수 · 승인 기준과의 차이 · 리스크 등급, 오른쪽 부도 확률 + 점 100개."""
    approved = result["approval_status"] == "APPROVED"
    tone = "ok" if approved else "fail"
    grade, score, prob = result["risk_grade"], result["credit_score"], result["default_probability"]
    health = _health()
    low, high = health.get("score_range") or (300, 850)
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
    dots = "".join(f'<i class="{"on" if i < count else ""}"></i>' for i in range(100))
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
        <span class="scr-label">부도 확률</span>
        <div class="scr-prob-head"><strong class="scr-big {'' if approved else 'fail'}">{prob * 100:.1f}%</strong>
          <span>{avg}</span></div>
        <div class="scr-dots" role="img" aria-label="100명 중 {count}명">{dots}</div>
        <p>비슷한 고객 100명 중 약 {count}명이 2년 안에 연체할 수준이에요</p>
      </section>
    </div>"""


def _reason_text(reason):
    """거절 사유 문장 (대안정보는 XAI 분석 · 3/3 과 같은 원천 기록 모양으로). 안내문 복사에 쓴다."""
    return F.reason_sentence(reason["feature"], reason.get("current_value"), reason.get("reference_value"),
                             CONTRIBUTION_SUFFIX.sub("", reason.get("explanation") or ""))


# /predict 요청은 % 로 보내고 /explain 의 current_value 는 0~1 로 오는 칸
PERCENT_FIELDS = {"DebtRatio", "telecom_payment_rate", "utility_payment_rate"}


def _risk_shap(explain, reason):
    """부도 위험 기준 SHAP 기여도 (양수 = 위험 증가). shap_values 가 부도 쪽 값이라 그것을 쓰고,
    없으면 rejection_reasons 의 승인 쪽 값(shap_contribution)을 뒤집는다."""
    value = (explain.get("shap_values") or {}).get(reason["feature"])
    if value is None and reason.get("shap_contribution") is not None:
        value = -reason["shap_contribution"]
    return value


def _row_from_shap(explain, profile, feature):
    """shap_values 의 변수 한 줄: 값은 /explain 이 준 것(거절 사유 · 승인 요인)이 있으면 그것, 없으면 입력값."""
    for known in (explain.get("rejection_reasons") or []) + (explain.get("top_factors") or []):
        if known.get("feature") == feature:
            return known
    current = profile.get(feature)
    if current is not None and feature in PERCENT_FIELDS:
        current = current / 100
    return {"feature": feature, "current_value": current, "reference_value": None}


def _shap_side(explain, profile, up, limit):
    """shap_values 에서 위험을 높인(up) / 낮춘 변수 중 영향이 큰 것 limit 개."""
    items = [(f, v) for f, v in (explain.get("shap_values") or {}).items() if (v > 0 if up else v < 0)]
    items.sort(key=lambda x: -abs(x[1]))
    return [_row_from_shap(explain, profile, f) for f, _ in items[:limit]]


def _why_groups(explain, profile, approved):
    """판단 근거 두 묶음 [(kind, 제목, 덧말, 줄)]. 거절: 위험을 높인 정보(거절 사유 Top 5) → 낮춘 정보 2개.
    승인: 순서를 바꿔 낮춘 정보(Top 5) → 높인 정보 2개."""
    if approved:
        downs = explain.get("top_factors") or _shap_side(explain, profile, False, REASON_LIMIT)
        ups = (explain.get("rejection_reasons") or [])[:OTHER_LIMIT] or _shap_side(explain, profile, True, OTHER_LIMIT)
        return [("down", "위험을 낮춘 정보", f"승인 요인 Top {REASON_LIMIT}", downs[:REASON_LIMIT]),
                ("up", "위험을 높인 정보", "", ups)]
    ups = (explain.get("rejection_reasons") or [])[:REASON_LIMIT]
    return [("up", "위험을 높인 정보", f"거절 사유 Top {REASON_LIMIT}", ups),
            ("down", "위험을 낮춘 정보", "", _shap_side(explain, profile, False, OTHER_LIMIT))]


def _why_html(explain, profile, result, approved):
    """판단 근거 표: 묶음별 항목 / 이 고객 / 동일 연령대 평균 / 영향 (SHAP) 막대 + 값, 마지막 묶음 제목 줄에 나머지 합계."""
    groups = _why_groups(explain, profile, approved)
    values = {r["feature"]: _risk_shap(explain, r) for _, _, _, rows in groups for r in rows}
    peak = max((abs(v) for v in values.values() if v is not None), default=0) or 1
    rest = {f: v for f, v in (explain.get("shap_values") or {}).items() if f not in values}
    note = ""
    if rest:
        total = sum(rest.values())
        note = (f'<em class="scr-why-note">나머지 정보 {len(rest)}개는 영향이 작아요 '
                f'(합계 {"+" if total >= 0 else "-"}{abs(total):.2f})</em>')
    shown = [g for g in groups if g[3]]
    cols = '<span class="num">이 고객</span><span class="num">동일 연령대 평균</span><span>영향 (SHAP)</span>'
    body = ""
    for i, (kind, title, sub, rows) in enumerate(shown):
        sub_html = f"<small>· {sub}</small>" if sub else ""
        label = f'<i></i><b>{title}</b>{sub_html}'
        if i == 0:  # 첫 묶음 제목은 열 이름 줄의 '항목' 칸에 (따로 한 줄을 쓰지 않아 한 화면에 들어간다)
            body += f'<div class="scr-why-row scr-why-cols"><span class="scr-why-group {kind}">{label}</span>{cols}</div>'
        else:  # 나머지 합계는 마지막 묶음 제목 줄 오른쪽에
            body += f'<div class="scr-why-group {kind}">{label}{note if i == len(shown) - 1 else ""}</div>'
        for r in rows:
            v = values.get(r["feature"])
            bar = ""
            if v is not None:
                tone = "up" if v >= 0 else "down"
                bar = (f'<span class="scr-why-bar {tone}"><i style="width:{abs(v) / peak * 82:.1f}%"></i>'
                       f'<b>{"+" if v >= 0 else "-"}{abs(v):.2f}</b></span>')
            ref = r.get("reference_value")
            body += (f'<div class="scr-why-row"><span>{escape(F.name(r["feature"]))}</span>'
                     f'<b class="num">{F.fmt_value(r["feature"], r.get("current_value"))}</b>'
                     f'<span class="num ref">{F.fmt_value(r["feature"], ref) if ref is not None else ""}</span>'
                     f'{bar}</div>')
    if not body:
        body = '<p class="scr-why-empty">판단 근거를 받지 못했어요</p>'
    elif len(shown) == 1 and note:
        body += f'<div class="scr-why-group">{note}</div>'
    return f'<div class="scr-why-table" role="table" aria-label="판단 근거">{body}</div>'


def _why_intro(explain, result):
    base = explain.get("base_value")
    if base is None:
        return "부도 확률이 어떻게 정해졌는지 보여 줘요."
    avg, prob = 1 / (1 + math.exp(-base)), result["default_probability"]
    tone = "ok" if result["approval_status"] == "APPROVED" else "fail"
    return (f'부도 확률이 평균 고객 {avg * 100:.0f}%에서 이 고객 <b class="{tone}">{prob * 100:.0f}%</b>로 '
            f'{"올라간" if prob >= avg else "내려간"} 이유예요.')


def _notice(profile, explain):
    """안내문 복사 글: 거절 사유 Top 5."""
    reasons = (explain.get("rejection_reasons") or [])[:REASON_LIMIT]
    return "\n".join(
        [f"[대출 심사 결과 안내] {profile['name'] + ' ' if profile.get('name') else ''}고객님",
         "고객님의 대출 신청은 아래 사유로 승인되지 않았습니다.", ""]
        + [f"{i}. {F.name(r['feature'])}: {_reason_text(r)}" for i, r in enumerate(reasons, 1)]
        + ["", config.DISCLAIMER])


def _result_view():
    current = st.session_state.scr_current
    profile, result = current["profile"], current["result"]
    approved = result["approval_status"] == "APPROVED"
    try:
        explain, explain_error = CF.get_explain(result["customer_id"]), None
    except Exception as e:
        explain, explain_error = {}, e

    # 머리: 제목 + 고객 한 줄 요약 (왼쪽), 안내문 복사(거절) · 정보 수정 · 상담 마치기 (오른쪽)
    with st.container(key="scr-result-head", horizontal=True, vertical_alignment="bottom"):
        st.html(f'<div class="ui-page-head"><div><h1>심사 결과</h1>{_summary_html(profile, result)}</div></div>')
        with st.container(key="scr-result-actions", horizontal=True, gap="small"):
            if not approved and explain.get("rejection_reasons"):
                with st.container(key="scr-copy"):
                    ui.copy_button("안내문 복사", _notice(profile, explain), height=44, cls="lg")
            st.button("정보 수정", key="scr-edit", on_click=CF.edit, args=(profile,),
                      disabled=connection.is_down())
            st.button("상담 마치기", key="scr-end", on_click=CF.end_consult)

    st.html(_decision_html(result, explain))

    # 판단 근거: 거절 사유 표와 판단 근거 카드를 한 장으로. 오른쪽 위 링크는 이 고객의 XAI 분석
    with st.container(key="scr-why"):
        with st.container(key="scr-why-head", horizontal=True, vertical_alignment="top"):
            st.html(f'<div class="scr-why-title"><h2>판단 근거</h2><p>{_why_intro(explain, result)}</p></div>')
            go_xai = st.button("SHAP Waterfall 크게 보기 →", key="scr-why-xai")
        if explain_error is not None:
            st.html(api_error_html("POST /explain", explain_error, "banner"))
        else:
            st.html(_why_html(explain, profile, result, approved))
    if go_xai:
        st.switch_page("views/xai.py")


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
