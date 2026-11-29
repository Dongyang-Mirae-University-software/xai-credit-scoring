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
METHOD_LABELS = {"threshold_adjustment": ("집단별 기준선 조정", "Threshold Adjustment"),
                 "reweighting": ("학습 가중치 조정", "Reweighting")}
LIMITS = {"threshold_adjustment": [("심사 시점에 성별 · 연령대 사용", "실제 금융에서는 학습 단계 보정(Reweighting)이 더 적합"),
                                   ("성별은 시뮬레이터로 만든 값", "원본 데이터(Give Me Some Credit)에는 성별 없음")]}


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
def _hero(before, after, mitigation, criteria, lead):
    now = after or before
    attrs_now, attrs_b = now.get("by_attribute", {}), before.get("by_attribute", {})
    di_a, ok_a = _di_of(attrs_now.get(lead), criteria)
    kvs = [("기준", V.esc(_rule(criteria)))]
    if after is not None:
        di_b, ok_b = _di_of(attrs_b.get(lead), criteria)
        b_txt = V.esc(fmt_value(di_b, ok_b, criteria))
        kvs.append(("보정 전 → 후", f'{f"<span class=red>{b_txt}</span>" if ok_b is False else b_txt} → '
                                   f'{V.esc(fmt_value(di_a, ok_a, criteria))}'))
    minis = []
    for attr, label in ATTRIBUTES:
        if attr != lead and attr in attrs_now:
            v, ok = _di_of(attrs_now.get(attr), criteria)
            minis.append((f"{label} DI Ratio", fmt_value(v, ok, criteria)))
    for key, name in (("equalized_odds_tpr_diff", "TPR 차이"), ("equalized_odds_fpr_diff", "FPR 차이")):
        v = now.get(key)
        minis.append((name, fmt_value(v, eo_ok(v, criteria), criteria)))
    auc = ((mitigation or {}).get("after") or {}).get("auc")
    if auc is not None:
        minis.append(("보정 후 AUC", f"{auc:.3f}"))
    return V.hero_num(f"{_label_of(lead)} 승인율 비율 (DI Ratio)", fmt_value(di_a, ok_a, criteria),
                      V.pass_badge(ok_a), kvs, minis[:4])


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
    return V.card("집단별 승인율", V.esc(desc), '<div id="colb" class="chart" style="height:300px"></div>', right), chart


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
    method = mitigation.get("method", "")
    kr, en = METHOD_LABELS.get(method, (method, method))
    fit = {"validation": "Validation", "train": "Train"}.get(mitigation.get("threshold_fit_on"),
                                                             mitigation.get("threshold_fit_on"))
    parts = [f"기준선 = {fit} 데이터로 정함" if fit else None]
    if mitigation.get("threshold") is not None:
        parts.append(f"보정 전 기준 부도 확률 {mitigation['threshold']:.0%} 미만 승인")
    if mitigation.get("target_approval_rate") is not None:
        parts.append(f"목표 승인율 {mitigation['target_approval_rate']:.1%}")
    desc = " · ".join(p for p in parts if p)
    gt = mitigation.get("group_thresholds") or {}
    ages = sorted({k.split("|")[1] for k in gt if "|" in k}, key=lambda s: int(s.rstrip("+").split("-")[0]))
    cells = "".join(f'<div>{GENDER_LABELS.get(g, g)} {V.esc(_group_label(a))}<b>{gt[f"{g}|{a}"] * 100:.1f}%</b></div>'
                    for g in ("male", "female") for a in ages if f"{g}|{a}" in gt)
    body = ""
    if cells:
        body += f'<div class="k" style="margin-bottom:8px">집단별 승인 기준선 (부도 확률이 이 값보다 낮으면 승인)</div><div class="thr">{cells}</div>'
    limits = "".join(f'<div class="kv"><span>{V.esc(t)}</span><b style="font-weight:500">{V.esc(d)}</b></div>'
                     for t, d in LIMITS.get(method, []))
    if limits:
        body += f'<div class="k" style="margin:16px 0 2px">한계</div>{limits}'
    return V.card(f"보정 방법 · {kr} ({en})" if kr != en else f"보정 방법 · {kr}", V.esc(desc), body)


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
    body = (V.head(TITLE, meta)
            + f'<div class="hero">{_hero(before, after, mitigation, criteria, lead)}{bars}</div>'
            + f'<div class="row2">{di_card}{eo_card}</div>')
    if after is not None:
        body += _method(mitigation)
    else:
        body += V.report_missing("fairness_mitigation")
    V.render("mv-fair", body, {"charts": {"colb": colb, "dirng": dir_chart, "eo": eo_chart}})


_main()
