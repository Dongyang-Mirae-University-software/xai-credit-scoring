"""공정성 페이지 (시안 model_validation_redesign_v3.html)

결론 + 4개 항목 → 탭 [집단별 승인율 | 보정 전후 지표 비교 | 보정 방법과 한계].
데이터: GET /fairness, GET /fairness/mitigation (보정 전/후), GET /metrics (AUC 목표치).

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
LEGEND_BEFORE = '<span><i style="background:var(--baseline)"></i>보정 전</span>'
LEGEND_AFTER = '<span><i style="background:var(--accent)"></i>보정 후</span>'
LEGEND_OUT = '<span><i style="background:var(--fail)"></i>범위 밖</span>'
LEGEND_BAND = '<span><i style="background:rgba(14,124,90,.18);border:1px dashed var(--ok)"></i>기준 범위</span>'


def _group_label(group):
    if group in GENDER_LABELS:
        return GENDER_LABELS[group]
    if group.endswith("+"):
        return f"{group[:-1]}세 이상"
    return group.replace("-", "~") + "세"


def _ordered(attr, rates):
    order = ["male", "female"] if attr == "gender" else list(rates)
    return [g for g in order if g in rates] + [g for g in rates if g not in order]


def _di_rule(criteria):
    di_min, di_max = criteria["di_min"], criteria.get("di_max")
    return f"{di_min:.2f}~{di_max:.2f}" if di_max is not None else f"{di_min:.2f} 이상"


def _di_of(info, criteria):
    """속성 하나의 DI: API 값(di_ratio)과 통과 여부(di_passed) 그대로."""
    info = info or {}
    value = info.get("di_ratio")
    passed = info.get("di_passed")
    return value, (passed if passed is not None else di_ok(value, criteria)), info.get("protected_group")


def _vs(info):
    """'보호 집단 ÷ 비교 집단' 이름: 집단이 둘이면 상대 집단 이름(여성 ÷ 남성), 셋 이상이면 '나머지'."""
    info = info or {}
    prot, groups = info.get("protected_group"), list((info.get("approval_rates") or {}).keys())
    if not prot:
        return None, None
    others = [g for g in groups if g != prot]
    return _group_label(prot), (_group_label(others[0]) if len(others) == 1 else "나머지")


def _metrics_of(block, criteria):
    """4개 점검 항목 [(키, 이름, 표 설명, 값, 기준 문구, 통과, 도움말)]. 값은 모두 API 그대로."""
    attrs = block.get("by_attribute", {})
    gender_di, gender_ok, _ = _di_of(attrs.get("gender"), criteria)
    age_di, age_ok, _ = _di_of(attrs.get("age_group"), criteria)
    tpr, fpr = block.get("equalized_odds_tpr_diff"), block.get("equalized_odds_fpr_diff")
    eo_max, rule = criteria["eo_max"], _di_rule(criteria)

    def di_text(info):
        a, b = _vs(info)
        return (f"{a} ÷ {b}" if a else "DI Ratio",
                f"DI Ratio. {a} 승인율 ÷ {b} 승인율. 1에 가까울수록 고르게 승인해요. 기준 {rule}" if a
                else f"DI Ratio. 1에 가까울수록 고르게 승인해요. 기준 {rule}")
    g_small, g_tip = di_text(attrs.get("gender"))
    a_small, a_tip = di_text(attrs.get("age_group"))
    return [
        ("gender_di", "성별 승인율 비율", g_small, gender_di, rule, gender_ok, g_tip),
        ("age_di", "연령대 승인율 비율", a_small, age_di, rule, age_ok, a_tip),
        ("tpr", "부도 고객 적발률 차이", "TPR 차이", tpr, f"{eo_max:.2f} 이하", eo_ok(tpr, criteria),
         f"Equalized Odds TPR 차이. 실제 부도 고객을 거절로 걸러내는 비율이 집단마다 얼마나 다른지. 기준 {eo_max:.2f} 이하"),
        ("fpr", "정상 고객 오판율 차이", "FPR 차이", fpr, f"{eo_max:.2f} 이하", eo_ok(fpr, criteria),
         f"Equalized Odds FPR 차이. 정상 고객을 잘못 거절하는 비율이 집단마다 얼마나 다른지. 기준 {eo_max:.2f} 이하"),
    ]


def _band(info, criteria):
    """기준 범위 (승인율 0~1): 나머지 집단 승인율 × di_min ~ × di_max. 나머지 집단 승인율 = 보호 집단 승인율 ÷ di_ratio."""
    rates = (info or {}).get("approval_rates", {})
    protected, di = (info or {}).get("protected_group"), (info or {}).get("di_ratio")
    if protected not in rates or not di:
        return None
    rest = rates[protected] / di
    hi = rest * criteria["di_max"] if criteria.get("di_max") is not None else 1.0
    return {"protected": protected, "rest": rest, "lo": rest * criteria["di_min"], "hi": min(hi, 1.0)}


def _out_of_band(attrs, criteria):
    """기준 범위를 벗어난 보호 집단: [(속성 이름, 집단 이름, '높아'|'낮아')]."""
    found = []
    for attr, label in ATTRIBUTES:
        value, passed, protected = _di_of(attrs.get(attr), criteria)
        if passed is False and value is not None and protected:
            found.append((label, _group_label(protected), "높아" if value > 1 else "낮아"))
    return found


def _state_text(view, attrs, criteria, mitigated):
    out = _out_of_band(attrs, criteria)
    if out:
        what = ", ".join(f"{group} 승인율이 나머지 집단보다 너무 {how}" for _, group, how in out)
        items = ", ".join(label for label, _, _ in out)
        verb = "미달이었어요" if view == "보정 전" and mitigated else "미달이에요"
        return False, f"<b>{view}:</b> {V.esc(what)} {V.esc(items)} 항목이 {verb}. 빨간 막대가 기준 범위를 벗어난 보호 집단이에요."
    how = "집단별 승인 기준선을 조정해 " if view == "보정 후" and mitigated else ""
    return True, f"<b>{view}:</b> {how}보호 집단 승인율이 모두 기준 범위 안에 있어요."


def _josa_list(names):
    if not names:
        return ""
    text = "과 ".join(names) if len(names) == 2 else ", ".join(names)
    return text + V.josa(names[-1], "이", "가")


# ---------------------------------------------------------------------------
# 결론 + 핵심 숫자
# ---------------------------------------------------------------------------
def _failed_attr_label(block, criteria):
    """보정 전 미달 항목이 한 속성에만 걸려 있으면 그 속성 이름 (예: '연령대'), 아니면 ''."""
    attrs, hit = block.get("by_attribute", {}), set()
    for attr, label in ATTRIBUTES:
        info = attrs.get(attr) or {}
        if _di_of(info, criteria)[1] is False or info.get("equalized_odds_passed") is False:
            hit.add(label)
    return next(iter(hit)) + " " if len(hit) == 1 else ""


def _verdict(now, before, before_block, mitigated, criteria):
    n = len(now)
    failed_now = [m[1] for m in now if m[5] is False]
    if failed_now:
        sub = f"{V.esc(_josa_list(failed_now))} 기준을 벗어났어요." + ("" if mitigated else " 보정 결과가 아직 없어요.")
        return V.verdict_cell(False, f"공정성 점검 {n}개 중 {len(failed_now)}개 항목이 미달이에요", sub)
    if not mitigated:
        return V.verdict_cell(True, f"공정성 점검 {n}개 항목을 모두 통과했어요", "보정 없이도 기준을 충족했어요.")
    failed_before = [m for m in before if m[5] is False]
    if not failed_before:
        return V.verdict_cell(True, f"보정 후 {n}개 항목 모두 통과", "보정 전후 모두 기준을 충족했어요.")
    where = V.esc(_failed_attr_label(before_block, criteria))
    return V.verdict_cell(True, f"보정 후 {n}개 항목 모두 통과",
                          f"보정 전에는 {where}{len(failed_before)}개 항목이 기준을 벗어났어요.")


def _kpis(now, before, mitigated, criteria):
    cells = []
    for i, (_, name, _, value, rule, ok, tip) in enumerate(now):
        if mitigated:
            b = before[i]
            b_text = V.esc(fmt_value(b[3], b[5], criteria))
            b_html = f'<span class="red">{b_text} 미달</span>' if b[5] is False else b_text
            # 네 칸의 높이가 같도록 '기준' · '보정 전' 을 늘 두 줄로
            sub = f'<span class="ln">기준 {V.esc(rule)}</span><span class="ln">보정 전 {b_html}</span>'
        else:
            sub = f'<span class="ln">기준 {V.esc(rule)}</span>'
        cells.append(V.kpi(name, tip, fmt_value(value, ok, criteria), ok, sub))
    return "".join(cells)


# ---------------------------------------------------------------------------
# 탭 1: 집단별 승인율
# ---------------------------------------------------------------------------
def _lane(cls, rate, band, axis, out, label):
    p = lambda v: (max(v, axis[0]) - axis[0]) / (axis[1] - axis[0]) * 100  # noqa: E731
    bd = (f'<div class="bd" style="left:{p(band["lo"]):.2f}%;width:{p(band["hi"]) - p(band["lo"]):.2f}%"></div>'
          if band else "")
    return (f'<div class="lane {cls}" title="{V.esc(label)}">{bd}'
            f'<i class="{"out" if out else ""}" style="width:{p(rate):.2f}%"></i></div>')


def _group_card(attr, label, b_info, a_info, criteria):
    """보정 전(위) · 보정 후(아래) 막대를 집단마다 두 줄로. 보정 결과가 없으면 한 줄."""
    two = a_info is not None
    now_info = a_info if two else b_info
    rates_b, rates_a = b_info.get("approval_rates", {}), (a_info or {}).get("approval_rates", {})
    groups = _ordered(attr, rates_b or rates_a)
    band_b, band_a = _band(b_info, criteria), _band(a_info, criteria) if two else None
    di_b, ok_b, prot = _di_of(b_info, criteria)
    di_a, ok_a, _ = _di_of(a_info, criteria) if two else (None, None, None)
    values = [v for v in list(rates_b.values()) + list(rates_a.values())] + \
             [b["lo"] for b in (band_b, band_a) if b]
    lo = min(0.4, math.floor((min(values) - 0.05) * 10) / 10) if values else 0.4
    axis = (max(lo, 0.0), 1.0)
    any_out = False
    rows = []
    for g in groups:
        rb, ra = rates_b.get(g), rates_a.get(g)
        is_p = g == prot
        out_b = is_p and ok_b is False
        out_a = is_p and ok_a is False
        any_out = any_out or out_b or out_a
        name = _group_label(g)
        if two and rb is not None and ra is not None:
            lanes = (_lane("b", rb, band_b, axis, out_b, f"보정 전 {name} {rb * 100:.1f}%{' · 기준 범위 밖' if out_b else ''}")
                     + _lane("a", ra, band_a, axis, out_a, f"보정 후 {name} {ra * 100:.1f}%"))
            d = (ra - rb) * 100
            cls = "" if abs(d) < 0.5 else ("up" if d > 0 else "dn")
            before_txt = f'{rb * 100:.1f}%{" 범위 밖" if out_b else ""}'
            val = (f'<b>{ra * 100:.1f}%</b> <span class="{cls}">{d:+.1f}%p</span><br>'
                   f'보정 전 <span class="{"outv" if out_b else ""}">{before_txt}</span>')
        else:
            r = ra if two else rb
            lanes = _lane("a solo", r, band_a if two else band_b, axis, out_a if two else out_b, f"{name} {r * 100:.1f}%")
            val = f'<b>{r * 100:.1f}%</b>'
        rows.append(f'<div class="gb"><div class="nm{" p" if is_p else ""}">{V.esc(name)}</div>'
                    f'<div class="lanes">{lanes}</div><div class="val">{val}</div></div>')
    ticks = [axis[0] + (axis[1] - axis[0]) * k / 3 for k in range(4)]
    axis_html = '<div class="gaxis">' + "".join(
        f'<span style="left:{k / 3 * 100:.2f}%">{t * 100:.0f}%</span>' for k, t in enumerate(ticks)) + "</div>"

    if two:
        b_txt = V.esc(fmt_value(di_b, ok_b, criteria))
        b_html = f'<span class="bad">{b_txt}</span>' if ok_b is False else b_txt
        ditag = (f'<div class="ditag">승인율 비율 <span>보정 전 {b_html} {V.pass_pill(ok_b)}</span><span>→</span>'
                 f'<span>보정 후 <b>{V.esc(fmt_value(di_a, ok_a, criteria))}</b> {V.pass_pill(ok_a)}</span></div>')
        legend = LEGEND_BEFORE + (LEGEND_OUT if any_out else "") + LEGEND_AFTER + ("" if any_out else LEGEND_BAND)
    else:
        ditag = (f'<div class="ditag">승인율 비율 <b>{V.esc(fmt_value(di_b, ok_b, criteria))}</b> '
                 f'{V.pass_pill(ok_b)}</div>')
        legend = LEGEND_AFTER + (LEGEND_OUT if any_out else "") + LEGEND_BAND

    def rng(view, band, color, bg):
        if not band:
            return ""
        upper = f"~{criteria['di_max']:g}" if criteria.get("di_max") is not None else " 이상"
        prefix = f"{view} 기준 범위" if view else "기준 범위"
        return (f'<div><i style="border-color:{color};background:{bg}"></i>{prefix}: 보호 집단({V.esc(_group_label(band["protected"]))}) '
                f'승인율이 나머지 집단({band["rest"] * 100:.1f}%)의 {criteria["di_min"]:g}{upper}배 '
                f'({band["lo"] * 100:.1f}~{band["hi"] * 100:.1f}%)</div>')
    ranges = (rng("보정 전", band_b, "var(--baseline)", "rgba(138,148,166,.16)")
              + rng("보정 후", band_a, "var(--ok)", "rgba(14,124,90,.12)")) if two else \
        rng("", band_b, "var(--ok)", "rgba(14,124,90,.12)")
    return (f'<div class="card"><div class="row"><h3>{label}</h3><span style="flex:1"></span>'
            f'<span class="legend">{legend}</span></div>{ditag}'
            f'<div class="gbars">{"".join(rows)}{axis_html}</div><div class="rng">{ranges}</div></div>')


def _tab_groups(before_block, after_block, criteria):
    mitigated = after_block is not None
    b_attrs = before_block.get("by_attribute", {})
    a_attrs = (after_block or {}).get("by_attribute", {})
    strips = []
    ok, text = _state_text("보정 전" if mitigated else "현재", b_attrs, criteria, mitigated)
    strips.append(f'<p class="{"good" if ok else "bad"}">{text}</p>')
    if mitigated:
        ok, text = _state_text("보정 후", a_attrs, criteria, mitigated)
        strips.append(f'<p class="{"good" if ok else "bad"}">{text}</p>')
    cards = "".join(_group_card(attr, label, b_attrs[attr], a_attrs.get(attr) if mitigated else None, criteria)
                    for attr, label in ATTRIBUTES if attr in b_attrs)
    return f'<div class="strip" style="grid-column:1/-1">{"".join(strips)}</div>{cards}'


# ---------------------------------------------------------------------------
# 탭 2: 보정 전후 지표 비교
# ---------------------------------------------------------------------------
def _axis_top(values, floor):
    """세로축 위 끝: 기준선과 값이 모두 들어가게, 0.1 단위로 올림."""
    top = max([floor] + [v for v in values if v is not None]) * 1.1
    return math.ceil(top * 10) / 10


def _fair_chart(before_block, after_block, criteria):
    b_attrs, a_attrs = before_block.get("by_attribute", {}), after_block.get("by_attribute", {})
    attrs = [(a, label) for a, label in ATTRIBUTES if a in b_attrs or a in a_attrs]
    di_min, di_max, eo_max = criteria["di_min"], criteria.get("di_max"), criteria["eo_max"]

    def di_item(attr, label):
        b, b_ok, _ = _di_of(b_attrs.get(attr), criteria)
        a, a_ok, _ = _di_of(a_attrs.get(attr), criteria)
        return [label, b, a, fmt_value(b, b_ok, criteria), fmt_value(a, a_ok, criteria), b_ok is False]

    def eo_item(attr, label, kind, key):
        b, a = (b_attrs.get(attr) or {}).get(key), (a_attrs.get(attr) or {}).get(key)
        b_ok, a_ok = eo_ok(b, criteria), eo_ok(a, criteria)
        return [f"{label} {kind}", b, a, fmt_value(b, b_ok, criteria), fmt_value(a, a_ok, criteria), b_ok is False]

    di_items = [di_item(a, label) for a, label in attrs]
    eo_items = [eo_item(a, label, kind, key) for a, label in attrs
                for kind, key in (("TPR", "equalized_odds_tpr_diff"), ("FPR", "equalized_odds_fpr_diff"))]
    di_top = max(_axis_top([v for it in di_items for v in it[1:3]], di_max or di_min), 1.2)
    eo_top = _axis_top([v for it in eo_items for v in it[1:3]], eo_max)
    eo_step = 0.05 if eo_top <= 0.3 else 0.1
    di_band = [di_min, di_max if di_max is not None else di_top]
    return {"type": "fair", "panels": [
        {"title": "승인율 비율 (DI Ratio)", "sub": "1.0에 가까울수록 고르게 승인", "top": di_top, "band": di_band,
         "one": True, "ticks": [round(k * 0.4, 1) for k in range(int(di_top / 0.4 + 1e-9) + 1)], "items": di_items,
         "foot": (f"기준 범위 {di_min:g}~{di_max:g} · 점선 1.0 = 완전히 같음" if di_max is not None
                  else f"기준 {di_min:g} 이상 · 점선 1.0 = 완전히 같음"), "share": 0.36},
        {"title": "오류율 차이 (Equalized Odds)", "sub": "TPR·FPR의 집단 간 차이, 0에 가까울수록 좋음", "top": eo_top,
         "band": [0, eo_max], "one": False,
         "ticks": [round(k * eo_step, 2) for k in range(int(round(eo_top / eo_step)) + 1)], "items": eo_items,
         "foot": f"기준 {eo_max:g} 이하", "share": 0.64},
    ]}


def _change_text(mitigation, auc_target):
    b, a = mitigation.get("before", {}), mitigation.get("after", {})
    parts = []
    if b.get("auc") is not None and a.get("auc") is not None:
        diff = a["auc"] - b["auc"]
        if auc_target is not None and a["auc"] < auc_target:
            parts.append(f"정확도가 목표치({auc_target:.2f})보다 낮아졌어요.")
        elif round(diff, 3) < 0:
            parts.append(f"정확도는 소폭 낮아졌지만 목표치({auc_target:.2f})보다 높아요." if auc_target
                         else "정확도는 소폭 낮아졌어요.")
        else:
            parts.append("정확도는 그대로 유지됐어요." + (f" <b>(목표치 {auc_target:.2f} 이상)</b>" if auc_target else ""))
    if b.get("approval_rate") is not None and a.get("approval_rate") is not None:
        d = (a["approval_rate"] - b["approval_rate"]) * 100
        parts.append("공정성을 맞추면서도 승인율도 거의 그대로예요." if abs(d) < 1
                     else f"전체 승인율은 {d:+.1f}%p 바뀌었어요.")
    return " ".join(parts)


def _tab_compare(before, after, mitigation, criteria, auc_target):
    method = mitigation.get("method", "")
    kr, en = METHOD_LABELS.get(method, (method, method))
    rows = []
    for (key, name, tech, b, rule, b_ok, _), (_, _, _, a, _, a_ok, _) in zip(before, after):
        b_txt = V.esc(fmt_value(b, b_ok, criteria))
        rows.append(f'<tr><td>{name}<small>{V.esc(tech)}</small></td><td>{V.esc(rule)}</td>'
                    f'<td{" class=bad" if b_ok is False else ""}>{b_txt}</td>'
                    f'<td><b>{V.esc(fmt_value(a, a_ok, criteria))}</b></td><td>{V.pass_pill(a_ok)}</td></tr>')
    bb, ab = mitigation.get("before", {}), mitigation.get("after", {})
    mini = []
    if bb.get("approval_rate") is not None and ab.get("approval_rate") is not None:
        mini.append(f'<span>전체 승인율<b>{V.pct(bb["approval_rate"])} → {V.pct(ab["approval_rate"])}</b></span>')
    if bb.get("auc") is not None and ab.get("auc") is not None:
        mini.append(f'<span>모델 정확도(AUC)<b>{bb["auc"]:.3f} → {ab["auc"]:.3f}</b></span>')
    sub = (f"집단별 승인 기준선을 조정하는 방식({en})으로 편향을 줄였어요." if method == "threshold_adjustment"
           else f"{V.esc(kr)} 방식으로 편향을 줄였어요.")
    return (f'<div class="card"><h3>보정 전후 비교</h3>'
            f'<p class="sub">{sub} 회색 보정 전 · 파랑 보정 후 · 초록 범위 안이면 통과.</p>'
            f'<div id="fairChart" class="chart" style="margin-top:8px"></div></div>'
            f'<div class="card"><h3>한눈에 보는 비교표</h3><table class="cmp">'
            f'<tr><th>점검 항목</th><th>기준</th><th>보정 전</th><th>보정 후</th><th></th></tr>{"".join(rows)}</table>'
            f'<div class="mini" style="margin-top:auto">{"".join(mini)}</div>'
            f'<div class="say">{_change_text(mitigation, auc_target)}</div></div>')


# ---------------------------------------------------------------------------
# 탭 3: 보정 방법과 한계
# ---------------------------------------------------------------------------
LIMITS = {
    "threshold_adjustment": [
        ("심사 시점에 성별·연령대를 사용해요.", "실제 금융에서는 이것 자체가 차별 소지가 될 수 있어서, 학습 단계에서 보정하는 Reweighting이 더 적합해요."),
        ("성별은 시뮬레이터로 만든 값이에요.", "원본 데이터(Give Me Some Credit)에는 성별이 없어요."),
    ],
}


def _lowest_group(before_block):
    best = None
    for attr, _ in ATTRIBUTES:
        for g, r in ((before_block.get("by_attribute", {}).get(attr) or {}).get("approval_rates") or {}).items():
            if best is None or r < best[1]:
                best = (g, r)
    return _group_label(best[0]) if best else None


def _tab_method(mitigation, before_block):
    method = mitigation.get("method", "")
    kr, en = METHOD_LABELS.get(method, (method, method))
    fit = {"validation": "Validation", "train": "Train"}.get(mitigation.get("threshold_fit_on"), mitigation.get("threshold_fit_on"))
    sub = f"{V.esc(en)}" + (f" · 기준선은 Test가 아니라 {V.esc(fit)} 데이터로 정했어요." if fit else "")
    thr = mitigation.get("threshold")
    target = mitigation.get("target_approval_rate")
    if method == "threshold_adjustment":
        low = _lowest_group(before_block)
        who = f"{low}{V.josa(low, '이', '가')} 덜 승인돼요" if low else "일부 집단이 덜 승인돼요"
        info = (f"모든 고객에게 같은 승인 기준(부도 확률 {thr:.0%} 미만)을 쓰면 {V.esc(who)}. "
                if thr is not None else f"모든 고객에게 같은 승인 기준을 쓰면 {V.esc(who)}. ")
        info += ("그래서 <b>집단마다 승인 기준선을 따로 정해</b> 전체 승인율"
                 + (f"(약 {target:.0%})" if target is not None else "") + "은 유지하고 집단 간 차이를 줄였어요.")
    else:
        info = f"{V.esc(kr)} 방식으로 집단 간 차이를 줄였어요."
    gt = mitigation.get("group_thresholds") or {}
    order_g = ["male", "female"]
    order_a = sorted({k.split("|")[1] for k in gt if "|" in k}, key=lambda s: int(s.rstrip("+").split("-")[0]))
    cells = "".join(f'<div>{GENDER_LABELS.get(g, g)} {V.esc(_group_label(a))}<b>{gt[f"{g}|{a}"] * 100:.1f}%</b></div>'
                    for g in order_g for a in order_a if f"{g}|{a}" in gt)
    thr_html = (f'<div style="font-size:12px;color:var(--ink-3);margin-top:14px">집단별 승인 기준선 '
                f'(부도 확률이 이 값보다 낮으면 승인)</div><div class="thr">{cells}</div>') if cells else ""
    notes = "".join(f'<div class="note" style="margin-top:{12 if i == 0 else 10}px"><b>{t}</b> {d}</div>'
                    for i, (t, d) in enumerate(LIMITS.get(method, [])))
    if not notes:
        notes = '<div class="note" style="margin-top:12px">보정 결과와 한계를 실험 리포트에 함께 기록해요.</div>'
    return (f'<div class="card"><h3>어떻게 보정했나요?</h3><p class="sub">{sub}</p>'
            f'<div class="tinfo" style="margin-top:12px">{info}</div>{thr_html}</div>'
            f'<div class="card"><h3>알아둘 한계</h3>{notes}'
            f'<div class="say">보정 결과와 한계는 실험 리포트 「공정성 검증」 장에 함께 기록했어요.</div></div>')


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
    before_block = (mitigation or {}).get("before") or fairness
    after_block = (mitigation or {}).get("after")
    mitigated = after_block is not None
    before = _metrics_of(before_block, criteria)
    after = _metrics_of(after_block, criteria) if mitigated else None
    now = after or before

    evaluated = (fairness or {}).get("evaluated_at") or (mitigation or {}).get("evaluated_at")
    try:
        evaluated = datetime.fromisoformat(evaluated).astimezone().strftime("%Y.%m.%d") if evaluated else "-"
    except ValueError:
        pass
    n = (fairness or {}).get("n")
    method = (mitigation or {}).get("method")
    meta = [("점검 데이터", f"{DATASET_LABEL} {n:,}명" if n else "-"),
            ("보정 방식", METHOD_LABELS.get(method, (method,))[0] if mitigated and method else None),
            ("마지막 점검", evaluated)]

    auc_target = None
    if mitigated:
        try:
            auc_target = ((api_client.metrics() or {}).get("targets") or {}).get("auc")
        except Exception:
            auc_target = None

    tab_items = [("f1", "집단별 승인율", False)]
    if mitigated:
        tab_items += [("f2", "보정 전후 지표 비교", False), ("f3", "보정 방법과 한계", False)]
    body = (V.head(TITLE, SUBTITLE, meta)
            + f'<div class="verdict">{_verdict(now, before, before_block, mitigated, criteria)}{_kpis(now, before, mitigated, criteria)}</div>'
            + V.tabs("fair", tab_items, "f1")
            + V.panel("fair", "f1", "f1", "grid-template-columns:1fr 1fr;grid-template-rows:auto 1fr",
                      _tab_groups(before_block, after_block, criteria)))
    charts = {}
    if mitigated:
        body += V.panel("fair", "f2", "f1", "grid-template-columns:1.25fr 1fr",
                        _tab_compare(before, after, mitigation, criteria, auc_target))
        body += V.panel("fair", "f3", "f1", "grid-template-columns:1fr 1fr", _tab_method(mitigation, before_block))
        charts["fairChart"] = _fair_chart(before_block, after_block, criteria)
    else:
        body += f'<div>{V.report_missing("fairness_mitigation")}</div>'
    V.render("mv-fair", body, {"charts": charts})


_main()
