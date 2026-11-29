"""통계 검증 페이지 (시안 model_validation_redesign_v3.html)

결론 + 검증 요약 표(행을 누르면 아래 탭으로) → 탭 [① 피처 구성별 | ② 알고리즘별 | ③ 고객 유형 × 모델 구성(추가 과제)].
데이터: GET /anova, 최종 모델 강조는 GET /health 의 model_version. 보너스(Two-way)는 GET /anova/two-way.
"""
import math
import re

import api_client
from components import validation_ui as V
from components.api_error import api_error_html, render_api_error
from components.empty_state import pending_html, render_no_report
from components.page_header import render_page_header

TITLE = "통계 검증"
SUBTITLE = "성능 차이가 우연이 아닌지 분산분석(ANOVA)으로 확인해요."
GROUP_LABELS = {"전통모델": "전통 데이터만", "대안모델": "대안 데이터만", "통합모델": "통합 (전통 + 대안)",
                "LogisticRegression": "로지스틱 회귀"}
SHORT = {"LogisticRegression": "LR"}  # 비교 쌍 이름은 짧게
DATA_TYPE_GROUP = {"financial_only": "전통모델", "alternative_only": "대안모델", "integrated": "통합모델"}
DATA_TYPE_LABEL = {"financial_only": "전통 데이터", "alternative_only": "대안 데이터", "integrated": "통합 데이터"}
ALGORITHM_GROUP = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "logistic": "LogisticRegression"}
TREES = {"XGBoost", "LightGBM"}
SOURCES = [("segment", "고객 유형", "씬파일러 / 일반"), ("config", "모델 구성", "전통 / 통합"),
           ("segment×config", "교호작용", "고객 유형 × 모델 구성")]
CONFIG_LABELS = {"전통": "전통 모델", "통합": "통합 모델"}
SEGMENT_STYLE = {"씬파일러": ("#1F4FD8", "", "#1F4FD8"), "일반": ("#8A94A6", "5 4", "#5B6577")}


def _label(group):
    return GROUP_LABELS.get(group, group)


def _short(text):
    for k, v in SHORT.items():
        text = text.replace(k, v)
    return text


def _final_groups():
    """최종 모델이 속한 그룹: (피처 구성 그룹, 알고리즘 그룹). 모델 이름 예: lightgbm_is_unbalance_integrated_v1.0"""
    try:
        name = (api_client.health().get("model_version") or "").lower()
    except Exception:
        return None, None
    data = next((g for k, g in DATA_TYPE_GROUP.items() if k in name), None)
    algo = next((g for k, g in ALGORITHM_GROUP.items() if name.startswith(k)), None)
    return data, algo


def _tukey_rows(t, a, b=None):
    """Tukey 결과에서 두 그룹(모델 이름의 '모델'은 빼고 비교) 쌍을 찾는다."""
    key = lambda g: g.replace("모델", "")  # noqa: E731
    for r in t.get("post_hoc_tukey") or []:
        pair = r["comparison"].split(" vs ")
        if key(a) in pair and (b is None or key(b) in pair):
            yield r


def _sig_vs_all(t, best):
    rows = list(_tukey_rows(t, best))
    return bool(rows) and all(r["significant"] for r in rows)


# ---------------------------------------------------------------------------
# 결론 문장
# ---------------------------------------------------------------------------
def _conclusion(t, final):
    """검증 카드 아래 '결론.' 문장. 값은 API 의 group_means · post_hoc_tukey · is_significant 로만 정한다."""
    means = t["group_means"]
    if not t["is_significant"]:
        return "그룹 간 평균 AUC 차이가 통계적으로 유의하지 않아요."
    best = max(means, key=means.get)
    others = [g for g in means if g != best]
    # 피처 구성: 통합이 둘 다보다 유의하게 높고, 나머지 둘끼리는 차이가 없으면
    if best == "통합모델" and _sig_vs_all(t, best) and len(others) == 2 and \
            not any(r["significant"] for r in _tukey_rows(t, *others)):
        return "대안 데이터는 혼자서는 전통 데이터와 비슷하지만, <b>함께 쓰면</b> 성능이 확실히 올라요."
    # 알고리즘: 두 트리 모델이 차이 없고, 최종 모델이 그중 평균이 높은 쪽이면
    if best in TREES and TREES <= set(means) and not any(r["significant"] for r in _tukey_rows(t, *TREES)) \
            and (final is None or final == best):
        return f"두 트리 모델은 차이가 없어 평균이 조금 더 높은 <b>{V.esc(_label(best))}</b>을 최종 모델로 골랐어요."
    name = _label(best)
    bare = re.sub(r"\s*\(.*\)$", "", name)
    if _sig_vs_all(t, best):
        text = f"{V.esc(name)}{V.josa(bare, '이', '가')} 다른 그룹보다 통계적으로 유의하게 높아요."
    else:
        text = f"{V.esc(name)}의 평균 AUC가 가장 높아요."
    if final and final in means and final != best:
        text += f" 최종 모델은 {V.esc(_label(final))}{V.josa(_label(final), '을', '를')} 선택했어요."
    return text


def _headline(t, kind):
    """맨 위 요약 문장 한 마디: (뒤에 이어질 때, 문장 끝일 때)."""
    if not t["is_significant"]:
        what = "피처 구성" if kind == 1 else "알고리즘"
        return f"{what}에 따른 차이는 없고", f"{what}에 따른 차이는 없어요"
    means = t["group_means"]
    best = max(means, key=means.get)
    top = f"{V.esc(_label(best))}의 AUC가 가장 높"
    if kind == 1:
        if best == "통합모델" and _sig_vs_all(t, best):
            return "대안 데이터를 <b>합쳐야</b> 성능이 오르고", "대안 데이터를 <b>합쳐야</b> 성능이 올라요"
        return top + "고", top + "아요"
    if "LogisticRegression" in means and TREES <= set(means) and \
            all(r["significant"] for g in TREES for r in _tukey_rows(t, "LogisticRegression", g)):
        return ("트리 모델(XGBoost·LightGBM)이 로지스틱 회귀보다 낫고",
                "트리 모델(XGBoost·LightGBM)이 로지스틱 회귀보다 나아요")
    return top + "고", top + "아요"


def _did_bigger(two):
    did = (two.get("paired_checks") or {}).get("interaction_did") or {}
    return "씬파일러" if did.get("mean", 0) > 0 else "일반 고객"


# ---------------------------------------------------------------------------
# 요약 표
# ---------------------------------------------------------------------------
def _summary(anova, two):
    tests = [("s1", "① 피처 구성별", "전통만 · 대안만 · 통합 (One-way)", anova.get("test_1")),
             ("s2", "② 알고리즘별", "LR · XGBoost · LightGBM (One-way)", anova.get("test_2"))]
    rows, sig = [], []
    for tid, name, small, t in tests:
        if not t:
            continue
        eta = t["effect_size_eta_squared"]
        sig.append(t["is_significant"])
        rows.append(
            f'<tr class="{"sel" if tid == "s1" else ""}" data-tab="{tid}" data-group="stat"><td><b>{name}</b> <small>{small}</small></td>'
            f'<td>{t["f_statistic"]:.1f}</td><td>{V.p_text(t["p_value"])}</td>'
            f'<td><span class="eta"><span class="bar"><i style="width:{min(eta, 1) * 100:.0f}%"></i></span><em>{eta:.2f} {V.eta_level_kr(eta)}</em></span></td>'
            f'<td>{V.pill("유의함" if t["is_significant"] else "차이 없음", "ok" if t["is_significant"] else "gray")}</td></tr>')
    inter = None
    if isinstance(two, dict):
        inter = {r["source"]: r for r in two["anova"]["table"]}.get("segment×config")
        if inter:
            sig.append(inter["is_significant"])
            eta = inter["eta_squared"]
            rows.append(
                f'<tr data-tab="s3" data-group="stat"><td><b>③ 고객 유형 × 모델 구성</b> <small>교호작용 (Two-way · 추가 과제)</small></td>'
                f'<td>{inter["f_statistic"]:.1f}</td><td>{V.p_text(inter["p_value"])}</td>'
                f'<td><span class="eta"><span class="bar"><i style="width:{min(eta, 1) * 100:.0f}%"></i></span><em>{eta:.2f} {V.eta_level_kr(eta)}</em></span></td>'
                f'<td>{V.pill("유의함" if inter["is_significant"] else "차이 없음", "ok" if inter["is_significant"] else "gray")}</td></tr>')
    alpha = (anova.get("test_1") or {}).get("alpha", 0.05)
    n, k = len(sig), sum(sig)
    if k == n:
        cell = V.verdict_cell(True, f"{n}개 검증 모두 유의한 차이" if n > 1 else "유의한 차이가 있어요",
                              f"p값이 {alpha:g}보다 작아 우연이 아니에요.")
    else:
        cell = V.verdict_cell(False, f"{n}개 검증 중 {n - k}개는 유의한 차이가 없어요",
                              f"p값이 {alpha:g} 이상인 검증은 차이를 우연과 구분할 수 없어요.")
    parts = []
    if anova.get("test_1"):
        parts.append(("① ",) + _headline(anova["test_1"], 1))
    if anova.get("test_2"):
        parts.append(("② ",) + _headline(anova["test_2"], 2))
    if inter:
        who = _did_bigger(two)
        parts.append(("③ ", f"대안 데이터 효과는 <b>{who}에게 더 크고</b>", f"대안 데이터 효과는 <b>{who}에게 더 커요</b>")
                     if inter["is_significant"] else
                     ("③ ", "대안 데이터 효과는 고객 유형에 따라 비슷하고", "대안 데이터 효과는 고객 유형에 따라 비슷해요"))
    text = ", ".join(num + (last if i == len(parts) - 1 else cont) for i, (num, cont, last) in enumerate(parts))
    text += ". 행을 누르면 아래에서 자세히 볼 수 있어요."
    return (f'<div class="card sumcard"><div class="verdict solo">{cell}<div class="vs"><div>{text}</div></div></div>'
            f'<table class="atab"><tr><th>검증</th><th>F값</th><th>p값</th>'
            f'<th>효과 크기 η² {V.help_icon("전체 차이 중 그룹 차이로 설명되는 비율. 0.01 이상 작음, 0.06 이상 중간, 0.14 이상 큼")}</th>'
            f'<th>결과</th></tr>{"".join(rows)}</table></div>')


# ---------------------------------------------------------------------------
# 검증 ① ② 탭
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
    a = math.floor((min(lows) - 0.002) * 100) / 100
    b = math.ceil((max(highs) + 0.002) * 100) / 100
    return {"type": "ci", "rows": rows, "lo": a, "hi": max(b, a + 0.02)}


def _tukey_table(t):
    tukey = t.get("post_hoc_tukey") or []
    if not tukey:
        return V.empty("유의한 차이가 없어 사후 검정을 하지 않았어요.")
    body = "".join(
        f'<tr style="cursor:default"><td><b>{V.esc(_short(r["comparison"]))}</b></td><td>{r["mean_diff"]:+.3f}</td>'
        f'<td>{V.p_text(r["p_adj"])}</td><td>{V.pill("유의함" if r["significant"] else "차이 없음", "ok" if r["significant"] else "gray")}</td></tr>'
        for r in tukey)
    return (f'<table class="atab" style="margin-top:10px"><tr style="cursor:default"><th>비교</th><th>평균 차이</th>'
            f'<th>조정 p값</th><th>결과</th></tr>{body}</table>')


def _test_panel(tid, t, final, anova, kind):
    chart_id = f"ci{kind}"
    if kind == 1:
        sub = "점이 평균, 가로선이 신뢰구간이에요. 구간이 겹치지 않으면 차이가 확실해요."
        right_title = (f'어느 그룹끼리 다른가요? '
                       + V.help_icon("Tukey HSD 사후 검정. ANOVA로 '어딘가 다르다'가 나오면 어느 쌍이 다른지 확인해요. "
                                     "조정 p값이 0.05보다 작으면 유의"))
    else:
        src = anova.get("source") or {}
        k_folds = (src.get("cv") or {}).get("n_splits")
        size = next(iter((t.get("group_sizes") or {}).values()), None)
        per = f" · 불균형 처리 {size // k_folds}종 × {k_folds}-Fold" if size and k_folds and size % k_folds == 0 else ""
        sub = DATA_TYPE_LABEL.get(src.get("test_2_data_type"), "통합 데이터") + per
        right_title = "어느 알고리즘끼리 다른가요?"
    body = (f'<div class="card"><h3>그룹별 평균 AUC와 95% 신뢰구간</h3><p class="sub">{V.esc(sub)}</p>'
            f'<div id="{chart_id}" class="chart"></div></div>'
            f'<div class="card"><h3>{right_title}</h3><p class="sub">Tukey HSD 사후 검정</p>{_tukey_table(t)}'
            f'<div class="say"><b>결론.</b> {_conclusion(t, final)}</div></div>')
    return body, {chart_id: _ci_chart(t, final if final in t["group_means"] else max(t["group_means"], key=t["group_means"].get))}


# ---------------------------------------------------------------------------
# 검증 ③ 탭 (Two-way)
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
    check = ""
    if did:
        check = (f'<div class="tinfo" style="margin-top:8px;padding:9px 12px;font-size:12px;line-height:1.55"><b>폴드 대응 확인</b> '
                 f'같은 폴드의 네 칸은 서로 독립이 아니어서, 폴드마다 (씬파일러 향상 - 일반 향상)을 구해 다시 검정했어요: '
                 f'평균 <b>{did["mean"]:+.3f}</b> (95% CI {did["ci_low"]:.3f}~{did["ci_high"]:.3f}, p {V.p_text(did["p_value"])}), '
                 f'{did["n_folds"]}개 폴드 중 {did["positive_folds"]}개에서 씬파일러 향상이 더 컸어요.</div>')
    inter = rows.get("segment×config") or {}
    thin_up, norm_up = (simple.get("씬파일러") or {}).get("mean"), (simple.get("일반") or {}).get("mean")
    if inter.get("is_significant") and thin_up and norm_up and norm_up > 0 and thin_up > norm_up:
        concl = (f'대안 데이터 효과는 <b>씬파일러에게 {thin_up / norm_up:.1f}배 커요</b> '
                 f'(교호작용 p {V.p_text(inter["p_value"])}).')
    elif inter.get("is_significant"):
        concl = f'대안 데이터 효과는 <b>{_did_bigger(two)}에게 더 커요</b> (교호작용 p {V.p_text(inter["p_value"])}).'
    else:
        concl = f'대안 데이터 효과는 두 고객 유형에서 비슷해요 (교호작용 p {V.p_text(inter.get("p_value", 1))}).'
    body = (f'<div class="card"><h3>고객 유형별 평균 AUC (95% 신뢰구간)</h3>'
            f'<p class="sub">두 선의 기울기가 다를수록 교호작용이 커요. {V.esc(", ".join(ups))}</p>'
            f'<div id="tw" class="chart"></div><div class="obs">관측값: {obs}</div></div>'
            f'<div class="card"><h3>분산분석 표 <span style="font-size:12px;font-weight:400;color:var(--ink-3)">Two-way ANOVA</span></h3>'
            f'<table class="atab compact" style="margin-top:8px"><tr style="cursor:default"><th>요인</th><th>F값</th><th>p값</th>'
            f'<th>η²</th><th>결과</th></tr>{table}</table>{check}'
            f'<div class="say" style="padding-top:6px"><b>결론.</b> {concl}</div></div>')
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
    if anova is None:
        render_page_header(TITLE, SUBTITLE)
        render_no_report("anova")
        return

    two = _load_two_way()
    cv = (anova.get("source") or {}).get("cv") or {}
    k = cv.get("n_splits")
    cv_text = (f"Train + Validation {k}-Fold" + (f" × {cv['n_repeats']}회" if (cv.get("n_repeats") or 1) > 1 else "")
               if k else "교차검증(CV) 폴드별 AUC")
    sizes = []
    for i, key in ((1, "test_1"), (2, "test_2")):
        s = sorted(set((anova.get(key) or {}).get("group_sizes", {}).values()))
        if s:
            sizes.append(f"{'①②'[i - 1]} {'/'.join(map(str, s))}개")
    if isinstance(two, dict) and two["anova"].get("n_per_cell"):
        sizes.append(f"③ 칸마다 {two['anova']['n_per_cell']}개")
    alpha = (anova.get("test_1") or {}).get("alpha", 0.05)
    meta = [("검증 데이터", cv_text), ("그룹별 표본 (폴드 AUC)", " · ".join(sizes) or "-"), ("유의수준", f"α = {alpha:g}")]

    data_group, algo_group = _final_groups()
    charts, panels = {}, []
    tab_items = []
    first = None
    for kind, key, tid, name in ((1, "test_1", "s1", "① 피처 구성별"), (2, "test_2", "s2", "② 알고리즘별")):
        if key not in anova:
            continue
        first = first or tid
        body, ch = _test_panel(tid, anova[key], data_group if kind == 1 else algo_group, anova, kind)
        charts.update(ch)
        tab_items.append((tid, name, False))
        panels.append((tid, body))
    tab_items.append(("s3", "③ 고객 유형 × 모델 구성", True))
    first = first or "s3"
    html_panels = "".join(V.panel("stat", tid, first, "grid-template-columns:1.2fr 1fr", body) for tid, body in panels)
    two_body, ch = _two_way_panel(two)
    charts.update(ch)
    html_panels += V.panel("stat", "s3", first, "grid-template-columns:1.2fr 1fr", two_body)

    body = (V.head(TITLE, SUBTITLE, meta) + _summary(anova, two) + V.tabs("stat", tab_items, first) + html_panels)
    V.render("mv-stat", body, {"charts": charts})


_main()
