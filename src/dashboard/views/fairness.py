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
METHOD_TITLES = {"threshold_adjustment": "Threshold Adjustment",
                 "reweighting": "Reweighting"}
LIMITS = {"threshold_adjustment": [("실제 심사 적용", "성별 · 나이를 봐야 해서 어려움"),
                                   ("성별 값", "원본에 없어 임의로 만듦")]}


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


def _label_of(attr):
    return dict(ATTRIBUTES).get(attr, attr)


# ---------------------------------------------------------------------------
# 대표 숫자 칸
# ---------------------------------------------------------------------------
PLAIN_ATTR = {"age_group": "나이", "gender": "성별"}


def _di_card(before, after, criteria):
    """DI Ratio 수치 (#226): 성별 | 나이 좌우 2칸. 큰 숫자 = 지금(보정 후), 아래에 통과 여부와 보정 전 값.
    눈금 막대 · 설명 줄은 두지 않는다 (사용자 의견: 한눈에 읽히게)."""
    now = after or before
    rows = []
    for attr, _ in ATTRIBUTES:
        if attr not in now.get("by_attribute", {}):
            continue
        di_a, ok_a = _di_of(now["by_attribute"].get(attr), criteria)
        pre = ""
        if after is not None:
            di_b, ok_b = _di_of(before.get("by_attribute", {}).get(attr), criteria)
            b_txt = V.esc(fmt_value(di_b, ok_b, criteria))
            pre = f'<span class="pre">보정 전 <b class="{"red" if ok_b is False else ""}">{b_txt}</b></span>'
        state = ("" if ok_a is None else
                 f'<span class="st {"ok" if ok_a else "red"}">{"통과" if ok_a else "미달"}</span>')
        # 좌우 2칸 (D안): 칸마다 가운데 정렬로 이름 → 큰 숫자 → 판정 → 보정 전
        rows.append(f'<div class="di-col"><span class="nm">{PLAIN_ATTR.get(attr, _label_of(attr))}</span>'
                    f'<b>{V.esc(fmt_value(di_a, ok_a, criteria))}</b>{state}{pre}</div>')
    right = f'<span class="k">기준 {V.esc(_rule(criteria))}</span>'
    tip = (f"한 집단의 승인율을 나머지 집단 승인율로 나눈 값이에요. 1이면 두 집단 승인율이 같고, "
           f"{_rule(criteria)} 사이면 공평하다고 봐요. 큰 숫자는 보정 후, 옆 숫자는 보정 전 값이에요.")
    return V.card("DI Ratio", "", f'<div class="di-pair">{"".join(rows)}</div>', right, cls="di", help=tip)


# ---------------------------------------------------------------------------
# 집단별 승인율 (세로 막대)
# ---------------------------------------------------------------------------
BAR_TITLES = {"gender": "성별 승인율", "age_group": "나이별 승인율"}


def _bars(before, after):
    """집단별 승인율 막대 (#226): 성별 · 나이를 카드 두 개로 나눈다. 회색 = 보정 전, 파랑 = 보정 후 (Mitigation 전/후).
    두 카드의 세로 눈금은 같은 범위로 맞춰 서로 비교할 수 있게 한다."""
    b_attrs, a_attrs = before.get("by_attribute", {}), (after or {}).get("by_attribute", {})
    per, values = [], []
    for attr, _ in ATTRIBUTES:
        rb = (b_attrs.get(attr) or {}).get("approval_rates") or {}
        ra = (a_attrs.get(attr) or {}).get("approval_rates") or {}
        groups = []
        for g in _ordered(attr, ra or rb):
            a = ra.get(g) if after is not None else rb.get(g)
            b = rb.get(g) if after is not None else None
            if a is None:
                continue
            groups.append({"name": _group_label(g), "b": None if b is None else b * 100, "a": a * 100})
            values += [a * 100] + ([b * 100] if b is not None else [])
        if groups:
            per.append((attr, groups))
    # 막대 길이가 값을 그대로 보여 주도록 세로축은 항상 0% 부터 (#253 이후 점검)
    lo = 0
    right = V.legend(([("var(--bar-b)", "보정 전")] if after is not None else [])
                     + [("var(--accent)", "보정 후" if after is not None else "승인율")])
    cards, charts = [], {}
    for attr, groups in per:
        cid = f"colb_{attr}"
        charts[cid] = {"type": "colbars", "groups": groups, "attrs": [{"label": "", "n": len(groups)}],
                       "lo": lo, "hi": 100, "line": None, "step": 20}
        tip = ("회색은 보정 전, 파랑은 보정 후 승인율이에요. 막대 높이가 비슷할수록 집단 사이가 공평해요. "
               "보정 후에는 집단마다 승인 기준을 달리 정해 승인율을 맞췄어요.")
        cards.append(V.card(BAR_TITLES.get(attr, _label_of(attr)), "",
                            f'<div id="{cid}" class="chart" style="height:220px"></div>', right, help=tip))
    return cards, charts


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
        rows.append({"label": PLAIN_ATTR.get(attr, _label_of(attr)), "b": b if after is not None else None, "a": a,
                     "bt": fmt_value(b, b_ok, criteria), "at": fmt_value(a, a_ok, criteria), "bfail": b_ok is False})
        vals += [v for v in (a, b) if v is not None]
    di_min, di_max = criteria["di_min"], criteria.get("di_max") or max(vals + [1.25])
    lo = min(0.5, math.floor((min(vals + [di_min]) - 0.1) * 10) / 10)
    hi = max(1.5, math.ceil((max(vals + [di_max]) + 0.1) * 10) / 10)
    # 값은 위 DI Ratio 카드에 있으므로 그래프에는 점과 기준 칸만 (마우스를 올리면 값이 보임)
    chart = {"type": "dirange", "rows": rows, "band": [di_min, di_max], "lo": lo, "hi": hi,
             "ticks": sorted({lo, di_min, 1, di_max, hi}), "labels": False}
    body = f'<div class="vc"><div id="dirng" class="chart" style="height:{len(rows) * 92}px"></div></div>'  # 줄 사이를 넓혀 눈금 숫자와 다음 줄 이름이 붙지 않게
    tip = (f"초록 칸이 기준({_rule(criteria)})이에요. 보정 전 값에서 보정 후 값으로 어떻게 바뀌었는지 보여 주고, "
           "기준 밖 값은 빨강이에요. 1에 가까울수록 두 집단 승인율이 비슷해요. 숫자는 위 DI Ratio 카드에 있어요.")
    lgd = V.legend([("var(--bar-b)", "보정 전"), ("var(--accent)", "보정 후")]) if after is not None else ""
    return V.card("DI Ratio 보정 전후" if after is not None else "DI Ratio", "", body,
                  lgd or f'<span class="k">기준 {V.esc(_rule(criteria))}</span>', help=tip), chart


def _eo_compare(before, after, criteria):
    rows, vals = [], []
    for key, name in (("equalized_odds_tpr_diff", "정상 고객 승인 차이 (TPR)"),
                      ("equalized_odds_fpr_diff", "연체 고객 승인 차이 (FPR)")):
        # src/fairness/metrics.py: 승인을 좋은 결과로 본다 → TPR = 잘 갚은 고객 승인 비율, FPR = 연체 고객 승인 비율
        b = before.get(key) if after is not None else None
        a = (after or before).get(key)
        if a is None:
            continue
        rows.append({"label": name, "b": b, "a": a, "bt": fmt_value(b, eo_ok(b, criteria), criteria),
                     "at": fmt_value(a, eo_ok(a, criteria), criteria)})
        vals += [v for v in (a, b) if v is not None]
    eo_max = criteria["eo_max"]
    top = max(0.2, math.ceil(max(vals + [eo_max]) * 1.15 / 0.05) * 0.05)
    chart = {"type": "eo", "rows": rows, "max": eo_max, "top": top}
    right = f'<span class="k">기준 {eo_max:.2f} 이하</span>'
    tip = (f"정상 고객 승인 차이(TPR) = 잘 갚은 고객 중 승인된 비율이 집단끼리 얼마나 다른지, "
           f"연체 고객 승인 차이(FPR) = 연체한 고객 중 승인된 비율이 얼마나 다른지예요. 둘 다 {eo_max:.2f} 이하면 통과예요.")
    return V.card("Equalized Odds 보정 전후" if after is not None else "Equalized Odds", "",
                  f'<div class="vc"><div id="eo" class="chart" style="height:130px"></div></div>', right, help=tip), chart


# ---------------------------------------------------------------------------
# 보정 방법
# ---------------------------------------------------------------------------
def _method(mitigation):
    """보정 방법 (#232): 집단별 승인 기준을 막대로(회색 = 보정 전 모두 같은 기준, 파랑 = 보정 후 집단별 기준),
    보정 후 승인율 · 한계는 제목 오른쪽 '?' 문장에 둔다."""
    method = mitigation.get("method", "")
    title = METHOD_TITLES.get(method, method)
    thr, target = mitigation.get("threshold"), mitigation.get("target_approval_rate")
    gt = mitigation.get("group_thresholds") or {}
    ages = sorted({k.split("|")[1] for k in gt if "|" in k}, key=lambda s: int(s.rstrip("+").split("-")[0]))
    groups, heads = [], []
    for g in ("male", "female"):
        row = [a for a in ages if f"{g}|{a}" in gt]
        if not row:
            continue
        heads.append({"label": GENDER_LABELS.get(g, g), "n": len(row)})
        groups += [{"name": _group_label(a).replace("세 이상", "+").replace("세", ""), "b": None, "a": gt[f"{g}|{a}"] * 100}
                   for a in row]
    # 막대 위에 값이 적혀 있으므로 세로축 눈금은 0 · 50 · 100% 만 (10% 간격이면 글자끼리 붙음)
    # 보정 전에는 모든 집단이 같은 기준이라 막대 대신 점선 한 줄로 그린다
    chart = {"type": "colbars", "groups": groups, "attrs": heads, "lo": 0, "hi": 100,
             "line": None if thr is None else thr * 100,
             "lineLabel": None if thr is None else f"보정 전 기준 {thr:.0%}", "step": 50} if groups else None

    # 카드에는 그래프만 둔다. 보정 전 기준은 회색 막대가 이미 보여 주고,
    # 보정 후 승인율 · 한계는 제목 오른쪽 '?' 문장으로 옮긴다 (다른 두 카드와 같은 모양)
    body = f'<div class="vc"><div id="mth" class="chart" style="height:180px"></div></div>' if chart else ""
    tip = ("고객의 연체 확률이 막대 높이(승인 기준)보다 낮으면 승인해요. 막대가 높을수록 그 집단을 더 많이 승인해요. "
           f"보정 전에는 모든 집단이 같은 기준({'-' if thr is None else f'{thr:.0%}'}, 점선)이었고, "
           "보정 후에는 집단마다 기준을 달리 정해 승인율을 맞췄어요."
           + (f" 보정 후 전체 승인율은 {target:.1%}예요." if target is not None else ""))
    limits = LIMITS.get(method, [])
    if limits:
        tip += " 한계: " + ", ".join(f"{t} - {d}" for t, d in limits) + "."
    right = (V.legend([("var(--accent)", "보정 후 기준")]) if chart else "")
    # 막대 높이(%)가 승인율로 읽히지 않도록 제목 아래에 한 줄로 밝힌다
    desc = "막대 = 승인 기준(연체 확률 상한), 승인율 아님" if chart else ""
    return V.card(f"보정 방법 · {title}", desc, body, right, help=tip), chart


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

    bar_cards, bar_charts = _bars(before, after)
    di_card, dir_chart = _di_compare(before, after, criteria, lead)
    eo_card, eo_chart = _eo_compare(before, after, criteria)
    # #236: 필수 항목은 접지 않고 두 줄로 모두 보인다 (1920x850 한 화면)
    method_card, mth_chart = _method(mitigation) if after is not None else ("", None)
    if mth_chart:
        bar_charts["mth"] = mth_chart
    body = (V.head(TITLE, meta)
            + f'<div class="fair-top">{_di_card(before, after, criteria)}{"".join(bar_cards)}</div>'
            + f'<div class="fair-bot{" m" if method_card else ""}">{di_card}{eo_card}{method_card}</div>')
    if after is None:
        body += V.report_missing("fairness_mitigation")
    V.render("mv-fair", body, {"charts": {**bar_charts, "dirng": dir_chart, "eo": eo_chart}})


_main()
