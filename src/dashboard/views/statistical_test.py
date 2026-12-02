"""통계 검증 페이지 (#182 모델 검증 2안, 시안 mock/val2.html)

대표 숫자 칸(검증 1 · 최종 피처 구성 AUC − 전통 모델 AUC) + 그룹별 평균 AUC · 95% 신뢰구간과 Tukey HSD 표(검증 1 / 2 토글)
→ ANOVA 결과표 → 보너스 과제(고객 유형 × 모델 구성, Two-way ANOVA).
데이터: GET /anova, 최종 모델 강조는 GET /health 의 model_version. 보너스 과제는 GET /anova/two-way.
"""
import math

import api_client
from components import validation_ui as V
from components.api_error import api_error_html, render_api_error
from components.empty_state import pending_html, render_no_report
from components.page_header import render_page_header

TITLE = "통계 검증"
SUBTITLE = "성능 차이가 우연이 아닌지 분산분석(ANOVA)으로 확인해요."
GROUP_LABELS = {"전통모델": "전통 데이터만", "대안모델": "대안 데이터만", "통합모델": "통합 (전통 + 대안)",
                "LogisticRegression": "Logistic Regression"}
SHORT = {"LogisticRegression": "LR"}  # 비교 쌍 이름은 짧게
DATA_TYPE_GROUP = {"financial_only": "전통모델", "alternative_only": "대안모델", "integrated": "통합모델"}
ALGORITHM_GROUP = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "logistic": "LogisticRegression"}
TESTS = [(1, "test_1", "s1", "검증 1", "피처 구성", "피처 구성별"), (2, "test_2", "s2", "검증 2", "알고리즘", "알고리즘별")]
SOURCES = [("segment", "고객 유형", "씬파일러 / 일반"), ("config", "모델 구성", "전통 / 통합"),
           ("segment×config", "교호작용", "고객 유형 × 모델 구성")]
CONFIG_LABELS = {"전통": "전통 모델", "통합": "통합 모델"}
SEGMENT_STYLE = {"씬파일러": ("#3182F6", "", "#3182F6"), "일반": ("#8B95A1", "5 4", "#4E5968")}


def _label(group):
    return GROUP_LABELS.get(group, group)


def _short(text):
    for k, v in SHORT.items():
        text = text.replace(k, v)
    return text


def _model_name(group):
    """'통합모델' → '통합 모델' (대표 숫자 칸 이름)."""
    return group.replace("모델", " 모델") if group.endswith("모델") else group


def _final_groups():
    """최종 모델이 속한 그룹: (피처 구성 그룹, 알고리즘 그룹). 모델 이름 예: lightgbm_is_unbalance_integrated_v1.0"""
    try:
        name = (api_client.health().get("model_version") or "").lower()
    except Exception:
        return None, None
    data = next((g for k, g in DATA_TYPE_GROUP.items() if k in name), None)
    algo = next((g for k, g in ALGORITHM_GROUP.items() if name.startswith(k)), None)
    return data, algo


def _tukey_pair(t, a, b):
    """Tukey 결과에서 두 그룹(이름의 '모델'은 빼고 비교) 쌍을 찾는다."""
    key = lambda g: g.replace("모델", "")  # noqa: E731
    for r in t.get("post_hoc_tukey") or []:
        pair = r["comparison"].split(" vs ")
        if key(a) in pair and key(b) in pair:
            return r
    return None


def _sig_badge(sig):
    """판정 글자 (A안, #224): '유의함' 대신 쉬운 말. 아래 용어 줄에 'p값 0.05 미만 = 통계적으로 유의함'을 남긴다."""
    return V.badge("차이 있음", "ok") if sig else V.badge("차이 없음", "g")


TEST_PLAIN = {1: "데이터 종류별", 2: "알고리즘별"}


def _p_words(p):
    return "0.1% 미만" if p < 0.001 else f"{p * 100:.1f}%"


def _lead(anova, final_data):
    """결론 한 문장 (A안, #224): 검증 1 의 최종 피처 구성(통합) vs 전통 모델 Tukey 결과."""
    t = anova.get("test_1")
    if not t:
        t2 = anova["test_2"]
        return V.lead("알고리즘에 따라 성능이 달라요" if t2["is_significant"] else "알고리즘끼리 차이가 작아요",
                      _sig_badge(t2["is_significant"]))
    means = t["group_means"]
    hi = final_data if final_data in means else max(means, key=means.get)
    lo = "전통모델" if "전통모델" in means and hi != "전통모델" else min(means, key=means.get)
    pair = _tukey_pair(t, hi, lo)
    sig = pair["significant"] if pair else t["is_significant"]
    diff = means[hi] - means[lo]
    sentence = "대안 데이터가 성능을 확실히 올려요" if sig and diff > 0 else "대안 데이터 효과가 뚜렷하지 않아요"
    sub = (f"{_model_name(hi)} AUC +{diff:.3f} · 우연일 확률 {_p_words(pair['p_adj'])}"
           if pair and diff > 0 else "")
    return V.lead(sentence, _sig_badge(sig), sub)


def _tukey_card(anova):
    """Tukey HSD 결과 (필수): 검증 1 / 2 토글, 두 모델씩 짝지어 비교."""
    items, panels, first = [], [], None
    for num, key, _, short, what, _ in TESTS:
        t = anova.get(key)
        if not t:
            continue
        tid = f"k{num}"
        first = first or tid
        items.append((tid, f"{short} {what}"))
        panels.append(V.panel("tk", tid, first, _tukey_table(t)))
    right = V.tabs("tk", items, first) if len(items) > 1 else ""
    return V.card("어느 모델끼리 다른가요?", "두 모델씩 비교",
                  "".join(panels) + V.term("Tukey HSD · 조정 p값 0.05 미만 = 차이 있음"), right)


# ---------------------------------------------------------------------------
# 대표 숫자 칸
# ---------------------------------------------------------------------------
def _hero_num(anova, final_data):
    """검증 1: 최종 피처 구성(통합) − 전통 모델 평균 AUC. 검증 1 이 없으면 검증 2 의 최고 − 최저."""
    num, key, _, short, _, _ = TESTS[0] if anova.get("test_1") else TESTS[1]
    t = anova[key]
    means = t["group_means"]
    hi = final_data if num == 1 and final_data in means else max(means, key=means.get)
    lo = "전통모델" if num == 1 and "전통모델" in means and hi != "전통모델" else min(means, key=means.get)
    diff = means[hi] - means[lo]
    pair = _tukey_pair(t, hi, lo)
    sig = pair["significant"] if pair else t["is_significant"]
    eta = t["effect_size_eta_squared"]
    kvs = [(f"{_model_name(hi).split()[0]} / {_model_name(lo).split()[0]}", f"{means[hi]:.3f} / {means[lo]:.3f}")]
    if pair:
        kvs.append(("Tukey HSD", f"p {V.p_text(pair['p_adj']) if pair['p_adj'] < 0.001 else '= ' + V.p_text(pair['p_adj'])}"))
    minis = [("F값", f"{t['f_statistic']:.1f}"), ("p값", V.p_plain(t["p_value"])),
             ("η² 효과 크기", f"{eta:.2f}"), ("해석", V.eta_level_en(eta))]
    return V.hero_num(f"{short} · {_model_name(hi)} AUC − {_model_name(lo)} AUC", f"{diff:+.3f}",
                      _sig_badge(sig), kvs, minis, value_cls="sm")


# ---------------------------------------------------------------------------
# 그룹별 평균 AUC · 95% 신뢰구간 + Tukey HSD (검증 1 / 2 토글)
# ---------------------------------------------------------------------------
def _ci_chart(t, highlight):
    rows, lows, highs = [], [], []
    for g in t["groups"]:
        if g not in t["group_means"]:
            continue
        m = t["group_means"][g]
        lo, hi = (t.get("group_ci95") or {}).get(g, [m, m])
        rows.append([_label(g), m, lo, hi, g == highlight])
        lows.append(lo)
        highs.append(hi)
    a = math.floor((min(lows) - 0.004) * 100) / 100
    b = math.ceil((max(highs) + 0.004) * 100) / 100
    if b - a > 0.06:   # 눈금이 0.02 단위(JS)로 바뀌므로 양 끝을 짝수 자리로 맞춘다
        a, b = math.floor(a * 50) / 50, math.ceil(b * 50) / 50
    return {"type": "ci", "rows": rows, "lo": a, "hi": max(b, a + 0.02)}


def _tukey_table(t):
    tukey = t.get("post_hoc_tukey") or []
    if not tukey:
        return V.empty("유의한 차이가 없어 사후 검정을 하지 않았어요.")
    body = "".join(
        f'<tr><td>{V.esc(_short(r["comparison"]))}</td><td class="n">{r["mean_diff"]:+.3f}</td>'
        f'<td class="n">{V.p_text(r["p_adj"])}</td><td class="n">{_sig_badge(r["significant"])}</td></tr>'
        for r in tukey)
    return (f'<table class="tbl" style="margin-top:4px"><tr><th>비교</th><th class="n">평균 AUC 차이</th>'
            f'<th class="n">조정 p값</th><th class="n">결과</th></tr>{body}</table>')


def _ci_card(anova, final_data, final_algo):
    items, panels, charts = [], [], {}
    first = None
    for num, key, tid, short, what, _ in TESTS:
        t = anova.get(key)
        if not t:
            continue
        first = first or tid
        final = final_data if num == 1 else final_algo
        best = final if final in t["group_means"] else max(t["group_means"], key=t["group_means"].get)
        chart_id = f"ci{num}"
        charts[chart_id] = _ci_chart(t, best)
        n_rows = len([g for g in t["groups"] if g in t["group_means"]])
        items.append((tid, f"{short} {what}"))
        panels.append(V.panel("st", tid, first,
                              f'<div id="{chart_id}" class="chart" style="height:{n_rows * 36 + 26}px"></div>'))
    right = V.tabs("st", items, first) if len(items) > 1 else ""
    return V.card("그룹별 평균 AUC · 95% 신뢰구간", "점 = 평균 · 선 = 95% 신뢰구간", "".join(panels), right), charts


# ---------------------------------------------------------------------------
# ANOVA 결과표
# ---------------------------------------------------------------------------
def _anova_table(anova):
    alpha = (anova.get("test_1") or anova.get("test_2") or {}).get("alpha", 0.05)
    rows = []
    for _, key, _, short, _, name in TESTS:
        t = anova.get(key)
        if not t:
            continue
        eta = t["effect_size_eta_squared"]
        num = 1 if key == "test_1" else 2
        rows.append(f'<tr><td><b>{short}</b> {TEST_PLAIN[num]}</td>'
                    f'<td class="n">{t["f_statistic"]:.1f}</td><td class="n">{V.p_text(t["p_value"])}</td>'
                    f'<td class="n">{eta:.2f} {V.eta_level_ko(eta)}</td><td class="n">{_sig_badge(t["is_significant"])}</td></tr>')
    table = (f'<table class="tbl"><tr><th>검증</th><th class="n">F값</th><th class="n">p값</th>'
             f'<th class="n">η² (차이 크기)</th><th class="n">결과</th></tr>{"".join(rows)}</table>')
    term = V.term(f"ANOVA 결과표 · p값 {alpha:g} 미만 = 유의함 · η² 0.14 이상 = 큼")
    return V.card("성능 차이, 우연일까요?", "교차검증 AUC로 비교", table + term)


# ---------------------------------------------------------------------------
# 보너스 과제 도우미
# ---------------------------------------------------------------------------
def _did_bigger(two):
    did = (two.get("paired_checks") or {}).get("interaction_did") or {}
    return "씬파일러" if did.get("mean", 0) > 0 else "일반 고객"


# ---------------------------------------------------------------------------
# 보너스 과제: 고객 유형 × 모델 구성 (Two-way)
# ---------------------------------------------------------------------------
def _two_way_panel(two):
    if isinstance(two, str):   # 오류 · 준비 안 됨 안내 HTML
        return f'<div style="grid-column:1/-1">{two}</div>', {}
    a = two["anova"]
    means, std, n = a["cell_means"], a.get("cell_std") or {}, a.get("n_per_cell") or 0
    configs = list((a.get("main_means") or {}).get("config", {}).keys()) or ["전통", "통합"]
    segments = list((a.get("main_means") or {}).get("segment", {}).keys()) or ["씬파일러", "일반"]
    simple = (two.get("paired_checks") or {}).get("simple_effects") or {}
    did = (two.get("paired_checks") or {}).get("interaction_did") or {}
    seg_name = lambda s: "일반 고객" if s == "일반" else s  # noqa: E731

    series, values, ups = [], [], []
    for seg in segments:
        ys = [means.get(f"{seg}|{c}") for c in configs]
        if None in ys:
            continue
        errs = [1.96 * std[f"{seg}|{c}"] / math.sqrt(n) if n and f"{seg}|{c}" in std else 0 for c in configs]
        values += [y + e for y, e in zip(ys, errs)] + [y - e for y, e in zip(ys, errs)]
        color, dash, label_color = SEGMENT_STYLE.get(seg, ("#5B6577", "", "#5B6577"))
        up = (simple.get(seg) or {}).get("mean", ys[-1] - ys[0])
        ups.append(f"{seg_name(seg)} {up:+.3f} ({ys[0]:.3f} → {ys[-1]:.3f})")
        series.append({"name": seg_name(seg), "means": ys, "err": errs, "color": color, "dash": dash,
                       "label": f"{seg_name(seg)} {up:+.3f}", "labelColor": label_color})
    series.sort(key=lambda s: s["name"] != "일반 고객")   # 일반 고객(점선)을 먼저 그려 씬파일러가 위에 오게
    lo = math.floor((min(values) - 0.01) / 0.05) * 0.05 if values else 0.7
    hi = math.ceil((max(values) + 0.01) / 0.05) * 0.05 if values else 0.95
    chart = {"type": "tw", "lo": round(lo, 2), "hi": round(hi, 2), "step": 0.05,
             "configs": [CONFIG_LABELS.get(c, c) for c in configs], "series": series}

    design = two.get("design") or {}
    obs = " · ".join(V.esc(str(v)) for v in (design.get("data"), design.get("cv"),
                                             f"칸마다 폴드 AUC {n}개" if n else None) if v)
    rows = {r["source"]: r for r in a["table"]}
    table = "".join(
        f'<tr style="cursor:default"><td><b>{label}</b><small class="inl">{sub}</small></td><td>{r["f_statistic"]:.1f}</td>'
        f'<td>{V.p_text(r["p_value"])}</td><td>{r["eta_squared"]:.2f}</td>'
        f'<td>{V.pill("유의함" if r["is_significant"] else "차이 없음", "ok" if r["is_significant"] else "gray")}</td></tr>'
        for key, label, sub in SOURCES if (r := rows.get(key)))
    # 짧은 이름표 + 숫자 (#182 공통 원칙). 폴드 대응 확인: 같은 폴드의 네 칸은 독립이 아니어서
    # 폴드마다 (씬파일러 향상 − 일반 향상)을 구해 다시 검정한 값
    checks = []
    if did:
        checks.append(("폴드 대응 확인 · 향상 차이", f'{did["mean"]:+.3f} (p {V.p_text(did["p_value"])})'))
        checks.append(("95% 신뢰구간", f'{did["ci_low"]:.3f} ~ {did["ci_high"]:.3f}'))
        checks.append(("씬파일러 향상이 더 큰 폴드", f'{did["positive_folds"]} / {did["n_folds"]}개'))
    inter = rows.get("segment×config") or {}
    thin_up, norm_up = (simple.get("씬파일러") or {}).get("mean"), (simple.get("일반") or {}).get("mean")
    p_inter = V.p_text(inter.get("p_value", 1))
    if inter.get("is_significant") and thin_up and norm_up and norm_up > 0 and thin_up > norm_up:
        checks.append(("결론 · 대안 데이터 효과", f"씬파일러 {thin_up / norm_up:.1f}배 (교호작용 p {p_inter})"))
    elif inter.get("is_significant"):
        checks.append(("결론 · 대안 데이터 효과", f"{_did_bigger(two)}에게 더 큼 (교호작용 p {p_inter})"))
    else:
        checks.append(("결론 · 대안 데이터 효과", f"고객 유형별 차이 없음 (교호작용 p {p_inter})"))
    check = "".join(f'<div class="kv"><span>{V.esc(k)}</span><b>{v}</b></div>' for k, v in checks)
    body = (f'<div class="card"><h3>고객 유형별 평균 AUC (95% 신뢰구간)</h3>'
            f'<p class="sub">기울기 차이 = 교호작용 · {V.esc(" · ".join(ups))}</p>'
            f'<div id="tw" class="chart" style="height:260px"></div><div class="obs">관측값: {obs}</div></div>'
            f'<div class="card"><h3>분산분석 표 <span style="font-size:12px;font-weight:400;color:var(--ink-3)">Two-way ANOVA</span></h3>'
            f'<table class="atab compact" style="margin-top:8px"><tr style="cursor:default"><th>요인</th><th>F값</th><th>p값</th>'
            f'<th>η²</th><th>결과</th></tr>{table}</table><div style="margin-top:auto;padding-top:14px">{check}</div></div>')
    return body, {"tw": chart}


def _load_two_way():
    try:
        data = api_client.two_way_anova()
    except Exception as e:
        return api_error_html("GET /anova/two-way", e, "inline")
    if data == api_client.NOT_READY:
        return pending_html("GET /anova/two-way", "API 이슈 필요")
    if data is None:
        return V.report_missing("two_way_anova")
    return data


# ---------------------------------------------------------------------------
# 페이지
# ---------------------------------------------------------------------------
def _main():
    try:
        anova = api_client.anova()
    except Exception as e:
        render_page_header(TITLE, SUBTITLE)
        render_api_error("GET /anova", e, "page")
        return
    if anova is None or not (anova.get("test_1") or anova.get("test_2")):
        render_page_header(TITLE, SUBTITLE)
        render_no_report("anova")
        return

    cv = (anova.get("source") or {}).get("cv") or {}
    k = cv.get("n_splits")
    cv_text = (f"{k}-Fold CV" + (f" × {cv['n_repeats']}회" if (cv.get("n_repeats") or 1) > 1 else "")) if k else "교차검증(CV)"
    alpha = (anova.get("test_1") or anova.get("test_2") or {}).get("alpha", 0.05)

    final_data, final_algo = _final_groups()
    ci_card, charts = _ci_card(anova, final_data, final_algo)
    two_body, ch = _two_way_panel(_load_two_way())
    charts.update(ch)
    # A안 (#224): 결론 한 문장 → 필수(ANOVA 결과표 · Tukey HSD) → 그룹별 평균 AUC 신뢰구간은 '자세한 지표'에 접어 둔다
    body = (V.head(TITLE, f"{cv_text} · α = {alpha:g}") + _lead(anova, final_data)
            + f'<div class="row2" style="grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)">'
              f'{_anova_table(anova)}{_tukey_card(anova)}</div>'
            + V.fold("자세한 지표 · 그룹별 평균 AUC 신뢰구간",
                     f'<div class="hero">{_hero_num(anova, final_data)}{ci_card}</div>')
            + V.bonus("고객 유형 × 모델 구성 (Two-way ANOVA)",
                      f'<div class="row2" style="grid-template-columns:minmax(0,1.2fr) minmax(0,1fr)">{two_body}</div>'))
    V.render("mv-stat", body, {"charts": charts})


_main()
