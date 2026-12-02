"""공정성 페이지 (#182 모델 검증 2안, 시안 mock/val2.html)

대표 숫자 칸(DI Ratio) + 집단별 승인율 세로 막대 → 보정 전후 비교 · DI Ratio | Equalized Odds → 보정 방법.
데이터: GET /fairness, GET /fairness/mitigation (보정 전/후).

승인율 비율(DI)은 화면에서 다시 계산하지 않고 API 의 by_attribute.di_ratio · di_passed 를 그대로 쓴다.
정의는 src/fairness/metrics.py 와 같다: 보호 집단 승인율 ÷ 나머지 집단 승인율, criteria.di_min~di_max(0.8~1.25) 안이면 통과.
"""
import math
from datetime import datetime

import api_client
from components import validation_ui as V
from components.api_error import render_api_error
from components.empty_state import render_no_report
from components.fairness_rules import di_ok, eo_ok, fmt_value
from components.page_header import render_page_header

TITLE = "공정성"
SUBTITLE = "성별이나 나이 때문에 심사 결과가 불리하게 나오지 않는지 점검해요."
DATASET_LABEL = "테스트셋"  # 백엔드 main_step4.py 는 Test 데이터로 공정성 지표를 계산한다
DEFAULT_CRITERIA = {"di_min": 0.8, "di_max": 1.25, "eo_max": 0.1}
ATTRIBUTES = [("gender", "성별"), ("age_group", "연령대")]
GENDER_LABELS = {"male": "남성", "female": "여성"}
# 보정 방법 카드 제목: 대출 심사 담당자가 읽기 쉬운 말 (PR #185 리뷰 4번)
METHOD_TITLES = {"threshold_adjustment": "집단마다 승인 기준 따로 정하기",
                 "reweighting": "학습할 때 집단별 가중치 조정하기"}
LIMITS = {"threshold_adjustment": [("심사할 때 성별 · 연령대를 봐야 해요", "실제 대출 심사에서는 쓰기 어려워요"),
                                   ("성별은 실제 값이 아니에요", "원본 데이터에 성별이 없어 임의로 만들었어요")]}


def _group_label(group):
    if group in GENDER_LABELS:
        return GENDER_LABELS[group]
    if group.endswith("+"):
        return f"{group[:-1]}세 이상"
    return f"{group}세"


def _ordered(attr, rates):
    order = ["male", "female"] if attr == "gender" else list(rates)
    return [g for g in order if g in rates] + [g for g in rates if g not in order]


def _di_of(info, criteria):
    """속성 하나의 DI: (API 값 di_ratio, 통과 여부 di_passed)."""
    info = info or {}
    value, passed = info.get("di_ratio"), info.get("di_passed")
    return value, (passed if passed is not None else di_ok(value, criteria))


def _rule(criteria):
    return (f"{criteria['di_min']:.2f} ~ {criteria['di_max']:.2f}" if criteria.get("di_max") is not None
            else f"{criteria['di_min']:.2f} 이상")


def _lead_attr(block, criteria):
    """대표로 보여 줄 속성: 보정 전 DI 가 1에서 가장 먼 속성 (지금 데이터는 연령대)."""
    attrs = block.get("by_attribute", {})
    best, far = None, -1.0
    for attr, _ in ATTRIBUTES:
        di = (attrs.get(attr) or {}).get("di_ratio")
        if di and di > 0 and abs(math.log(di)) > far:
            best, far = attr, abs(math.log(di))
    return best or next((a for a, _ in ATTRIBUTES if a in attrs), "age_group")


def _eo_attr_label(block):
    """맨 위 Equalized Odds 값(가장 큰 집단 간 차이)이 어느 속성 값인지. 못 찾으면 None."""
    tpr = block.get("equalized_odds_tpr_diff")
    for attr, label in ATTRIBUTES:
        if tpr is not None and abs(((block.get("by_attribute", {}).get(attr) or {}).get("equalized_odds_tpr_diff") or -1) - tpr) < 1e-9:
            return label
    return None


def _label_of(attr):
    return dict(ATTRIBUTES).get(attr, attr)


# ---------------------------------------------------------------------------
# 대표 숫자 칸
# ---------------------------------------------------------------------------
PLAIN_ATTR = {"age_group": "나이", "gender": "성별"}


def _hero(before, after, mitigation, criteria, lead):
    """대표 숫자 칸 (A안, #224): 큰 이름은 쉬운 말('나이에 따른 승인율 차이'), DI Ratio 값 · 기준은 그대로 남긴다.
    가로 막대: 1 = 두 집단 승인율이 같음, 초록 칸 = 기준, 검은 눈금 = 지금, 회색 눈금 = 보정 전."""
    now = after or before
    attrs_now, attrs_b = now.get("by_attribute", {}), before.get("by_attribute", {})
    di_a, ok_a = _di_of(attrs_now.get(lead), criteria)
    di_b, ok_b = _di_of(attrs_b.get(lead), criteria) if after is not None else (None, None)
    lo, hi = 0.5, 1.5
    pos = lambda v: min(max((v - lo) / (hi - lo), 0), 1) * 100  # noqa: E731
    band_hi = criteria.get("di_max") or hi
    marks = (f'<i class="b" style="left:{pos(di_b):.1f}%" title="보정 전 {di_b:.2f}"></i>' if di_b is not None else "")
    marks += f'<i style="left:{pos(di_a):.1f}%" title="지금 {di_a:.2f}"></i>' if di_a is not None else ""
    scale = (f'<div class="scale"><div class="band" style="left:{pos(criteria["di_min"]):.1f}%;'
             f'right:{100 - pos(band_hi):.1f}%"></div>{marks}</div>'
             f'<div class="scale-l"><span>불리</span><span>1 = 같음</span><span>유리</span></div>')
    rows = f'<div class="kv" style="margin-top:14px"><span>DI Ratio 기준</span><b>{V.esc(_rule(criteria))}</b></div>'
    if di_b is not None:
        b_txt = V.esc(fmt_value(di_b, ok_b, criteria))
        rows += (f'<div class="kv"><span>보정 전 → 후</span><b>{f"<span class=red>{b_txt}</span>" if ok_b is False else b_txt}'
                 f' → {V.esc(fmt_value(di_a, ok_a, criteria))}</b></div>')
    term = V.term("DI Ratio · 1에 가까울수록 공평")
    return (f'<div class="num"><span class="k">{PLAIN_ATTR.get(lead, _label_of(lead))}별 승인율 차이</span>'
            f'<div class="v">{V.esc(fmt_value(di_a, ok_a, criteria))} {V.pass_badge(ok_a, "공평해요", "차이 있어요")}</div>'
            f'{scale}{rows}{term}</div>')


def _lead(before, after, criteria):
    """결론 한 문장 (A안, #224): 모든 속성 DI 와 Equalized Odds 가 기준 안인지 + 보정 후 집단 승인율 범위."""
    now = after or before
    attrs = now.get("by_attribute", {})
    di_all = [_di_of(attrs.get(a), criteria)[1] for a, _ in ATTRIBUTES if a in attrs]
    eo_all = [eo_ok(now.get(k), criteria) for k in ("equalized_odds_tpr_diff", "equalized_odds_fpr_diff")
              if now.get(k) is not None]
    rates = [v for a, _ in ATTRIBUTES for v in ((attrs.get(a) or {}).get("approval_rates") or {}).values()]
    if di_all and all(di_all) and all(eo_all):
        sentence, verdict = "성별 · 나이와 상관없이 공평해요", V.badge("통과", "ok")
    elif di_all and all(di_all):
        sentence, verdict = "승인율은 공평, 오판 차이는 남아요", V.badge("일부 미달", "no")
    else:
        sentence, verdict = "일부 집단 승인율 차이가 커요", V.badge("미달", "no")
    sub = (f"{'보정 후 ' if after is not None else ''}모든 집단 승인율 {min(rates) * 100:.1f} ~ {max(rates) * 100:.1f}%"
           if rates else "")
    return V.lead(sentence, verdict, sub)


# ---------------------------------------------------------------------------
# 집단별 승인율 (세로 막대)
# ---------------------------------------------------------------------------
def _bars(before, after):
    b_attrs, a_attrs = before.get("by_attribute", {}), (after or {}).get("by_attribute", {})
    groups, heads, values = [], [], []
    for attr, label in ATTRIBUTES:
        rb = (b_attrs.get(attr) or {}).get("approval_rates") or {}
        ra = (a_attrs.get(attr) or {}).get("approval_rates") or {}
        names = _ordered(attr, ra or rb)
        if not names:
            continue
        for g in names:
            a = ra.get(g) if after is not None else rb.get(g)
            b = rb.get(g) if after is not None else None
            if a is None:
                continue
            groups.append({"name": _group_label(g), "b": None if b is None else b * 100, "a": a * 100})
            values += [a * 100] + ([b * 100] if b is not None else [])
        heads.append({"label": label, "n": len(names)})
    overall = (after or before).get("approval_rate")
    lo = max(0, min(50, math.floor((min(values) - 5) / 10) * 10)) if values else 50
    chart = {"type": "colbars", "groups": groups, "attrs": heads, "lo": lo, "hi": 100,
             "line": overall * 100 if overall is not None else None}
    desc = (f"점선 = {'보정 후 ' if after is not None else ''}전체 승인율 {V.pct(overall)}" if overall is not None else "")
    right = V.legend(([("var(--bar-b)", "보정 전")] if after is not None else []) + [("var(--accent)", "보정 후" if after is not None else "승인율")])
    title = "집단별 승인율"
    term = V.term("집단별 승인율 막대 차트" + (" · Mitigation 전/후 비교" if after is not None else ""))
    return V.card(title, V.esc(desc), '<div id="colb" class="chart" style="height:300px"></div>' + term, right), chart


# ---------------------------------------------------------------------------
# 보정 전후 비교 · DI Ratio / Equalized Odds
# ---------------------------------------------------------------------------
def _di_compare(before, after, criteria, lead):
    b_attrs, a_attrs = before.get("by_attribute", {}), (after or {}).get("by_attribute", {})
    order = [lead] + [a for a, _ in ATTRIBUTES if a != lead]
    rows, vals = [], []
    for attr in order:
        if attr not in b_attrs:
            continue
        b, b_ok = _di_of(b_attrs.get(attr), criteria)
        a, a_ok = _di_of(a_attrs.get(attr), criteria) if after is not None else (b, b_ok)
        if a is None:
            continue
        rows.append({"label": _label_of(attr), "b": b if after is not None else None, "a": a,
                     "bt": fmt_value(b, b_ok, criteria), "at": fmt_value(a, a_ok, criteria), "bfail": b_ok is False})
        vals += [v for v in (a, b) if v is not None]
    di_min, di_max = criteria["di_min"], criteria.get("di_max") or max(vals + [1.25])
    lo = min(0.5, math.floor((min(vals + [di_min]) - 0.1) * 10) / 10)
    hi = max(1.5, math.ceil((max(vals + [di_max]) + 0.1) * 10) / 10)
    chart = {"type": "dirange", "rows": rows, "band": [di_min, di_max], "lo": lo, "hi": hi,
             "ticks": sorted({lo, di_min, 1, di_max, hi})}
    body = f'<div id="dirng" class="chart" style="height:{len(rows) * 92}px"></div>'
    return V.card("보정 전후 비교 · DI Ratio" if after is not None else "DI Ratio",
                  f"초록 칸 = 기준 {V.esc(_rule(criteria))}", body), chart


def _eo_compare(before, after, criteria):
    rows, vals = [], []
    for key, name in (("equalized_odds_tpr_diff", "TPR 차이"), ("equalized_odds_fpr_diff", "FPR 차이")):
        b = before.get(key) if after is not None else None
        a = (after or before).get(key)
        if a is None:
            continue
        rows.append({"label": name, "b": b, "a": a, "bt": fmt_value(b, eo_ok(b, criteria), criteria),
                     "at": fmt_value(a, eo_ok(a, criteria), criteria)})
        vals += [v for v in (a, b) if v is not None]
    eo_max = criteria["eo_max"]
    top = max(0.2, math.ceil(max(vals + [eo_max]) * 1.15 / 0.05) * 0.05)
    who = _eo_attr_label(after or before)
    desc = f"{who + ' 집단 간 차이' if who else '집단 간 가장 큰 차이'} · 기준 {eo_max:.2f} 이하"
    chart = {"type": "eo", "rows": rows, "max": eo_max, "top": top}
    cap = '<p class="cap">회색 보정 전 · 파랑 보정 후</p>' if after is not None else ""
    return V.card("보정 전후 비교 · Equalized Odds" if after is not None else "Equalized Odds", V.esc(desc),
                  f'<div id="eo" class="chart" style="height:130px"></div>{cap}'), chart


# ---------------------------------------------------------------------------
# 보정 방법
# ---------------------------------------------------------------------------
def _method(mitigation):
    """보정 방법: 처음에는 접혀 있고(한 화면에 담기), 펼치면 쉬운 말로 보여 준다 (PR #185 리뷰 4번)."""
    method = mitigation.get("method", "")
    title = METHOD_TITLES.get(method, method)
    thr, target = mitigation.get("threshold"), mitigation.get("target_approval_rate")
    parts = []
    if thr is not None:
        parts.append(f"보정 전에는 모든 고객을 연체 확률 {thr:.0%} 미만이면 승인했어요.")
    if target is not None:
        parts.append(f"보정 후에는 집단마다 기준을 따로 정해 승인율을 {target:.1%}로 맞췄어요."
                     if method == "threshold_adjustment" else f"보정 후 승인율은 {target:.1%}예요.")
    gt = mitigation.get("group_thresholds") or {}
    ages = sorted({k.split("|")[1] for k in gt if "|" in k}, key=lambda s: int(s.rstrip("+").split("-")[0]))
    cells = "".join(f'<div>{GENDER_LABELS.get(g, g)} {V.esc(_group_label(a))}<b>{gt[f"{g}|{a}"] * 100:.1f}%</b></div>'
                    for g in ("male", "female") for a in ages if f"{g}|{a}" in gt)
    body = f'<p class="ds" style="margin:0 0 14px">{V.esc(" ".join(parts))}</p>' if parts else ""
    if cells:
        body += f'<div class="k" style="margin-bottom:8px">집단별 승인 기준 · 연체 확률이 이 값보다 낮으면 승인</div><div class="thr">{cells}</div>'
    limits = "".join(f'<div class="kv"><span>{V.esc(t)}</span><b style="font-weight:500">{V.esc(d)}</b></div>'
                     for t, d in LIMITS.get(method, []))
    if limits:
        body += f'<div class="k" style="margin:16px 0 2px">한계</div>{limits}'
    return V.card(f"보정 방법 · {title}", "", body)


# ---------------------------------------------------------------------------
# 페이지
# ---------------------------------------------------------------------------
def _main():
    try:
        fairness = api_client.fairness()
        mitigation = api_client.fairness_mitigation()
    except Exception as e:
        render_page_header(TITLE, SUBTITLE)
        render_api_error("GET /fairness", e, "page")
        return
    if fairness is None and mitigation is None:
        render_page_header(TITLE, SUBTITLE)
        render_no_report("fairness")
        return

    criteria = {**DEFAULT_CRITERIA, **((fairness or {}).get("criteria") or {})}
    before = (mitigation or {}).get("before") or fairness
    after = (mitigation or {}).get("after")
    lead = _lead_attr(before, criteria)

    evaluated = (fairness or {}).get("evaluated_at") or (mitigation or {}).get("evaluated_at")
    try:
        evaluated = datetime.fromisoformat(evaluated).astimezone().strftime("%Y.%m.%d") if evaluated else None
    except ValueError:
        pass
    n = (fairness or {}).get("n")
    meta = " · ".join(p for p in (f"{DATASET_LABEL} {n:,}명" if n else None,
                                  f"{evaluated} 점검" if evaluated else None) if p)

    bars, colb = _bars(before, after)
    di_card, dir_chart = _di_compare(before, after, criteria, lead)
    eo_card, eo_chart = _eo_compare(before, after, criteria)
    # A안 (#224): 결론 한 문장 → 필수(DI Ratio 수치 · 집단별 승인율 보정 전/후) → 나머지는 '자세한 지표'에 접어 둔다
    detail = f'<div class="row2">{di_card}{eo_card}</div>' + (_method(mitigation) if after is not None else "")
    body = (V.head(TITLE, meta) + _lead(before, after, criteria)
            + f'<div class="hero">{_hero(before, after, mitigation, criteria, lead)}{bars}</div>'
            + V.fold("자세한 지표 · DI 보정 전후, Equalized Odds, 보정 방법", detail))
    if after is None:
        body += V.report_missing("fairness_mitigation")
    V.render("mv-fair", body, {"charts": {"colb": colb, "dirng": dir_chart, "eo": eo_chart}})


_main()
