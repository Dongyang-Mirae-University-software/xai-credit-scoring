"""통계 검증 페이지 (#182 모델 검증 2안, 시안 mock/val2.html)

공정성 화면과 같은 틀: 왼쪽 One-way ANOVA 큰 숫자 카드, 오른쪽 검증 1 / 검증 2 열(윗줄 95% 신뢰구간, 아랫줄 Tukey HSD)
→ 보너스 과제(고객 유형 × 모델 구성, Two-way ANOVA).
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


def _final_groups():
    """최종 모델이 속한 그룹: (피처 구성 그룹, 알고리즘 그룹). 모델 이름 예: lightgbm_is_unbalance_integrated_v1.0"""
    try:
        name = (api_client.health().get("model_version") or "").lower()
    except Exception:
        return None, None
    data = next((g for k, g in DATA_TYPE_GROUP.items() if k in name), None)
    algo = next((g for k, g in ALGORITHM_GROUP.items() if name.startswith(k)), None)
    return data, algo


def _sig_badge(sig):
    """판정 글자 (A안, #224): '유의함' 대신 쉬운 말."""
    # 공정성 테마: 알약 배지 대신 바탕 없는 색 글자
    return '<span class="st ok">차이 있음</span>' if sig else '<span class="st g">차이 없음</span>'


TEST_PLAIN = {1: "데이터 종류별", 2: "알고리즘별"}


TUKEY_TIP = ("ANOVA에서 차이가 있다고 나오면, 어느 두 모델이 다른지 짝을 지어 하나씩 비교해요(Tukey HSD). "
             "여러 번 비교한 만큼 p값을 조정하고, 조정 p값이 0.05보다 작으면 차이 있음이에요.")
CI_TIP = ("점은 교차검증 폴드별 AUC의 평균, 선은 95% 신뢰구간이에요. "
          "두 그룹의 선이 겹치지 않을수록 성능 차이가 확실해요. 파랑은 최종 모델이 속한 그룹이에요.")


def _tukey_card(t, short, what):
    """Tukey HSD 결과 (필수): 검증마다 한 장, 두 모델씩 짝지어 비교."""
    return V.card(f"Tukey HSD · {what}", "", _tukey_table(t), "", help=TUKEY_TIP)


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


def _ci_card(t, num, short, what, final):
    """95% 신뢰구간 (필수): 검증마다 한 장. 반환: (카드 HTML, 차트 id, 차트 데이터)"""
    best = final if final in t["group_means"] else max(t["group_means"], key=t["group_means"].get)
    chart_id = f"ci{num}"
    n_rows = len([g for g in t["groups"] if g in t["group_means"]])
    card = V.card(f"95% 신뢰구간 · {what}", "",
                  f'<div id="{chart_id}" class="chart" style="height:{n_rows * 36 + 26}px"></div>',
                  "", help=CI_TIP)
    return card, chart_id, _ci_chart(t, best)


# ---------------------------------------------------------------------------
# ANOVA 결과표
# ---------------------------------------------------------------------------
def _anova_card(anova):
    """One-way ANOVA (필수): 공정성 DI Ratio 카드와 같은 모양. 검증마다 F값을 크게, 판정은 오른쪽 세로 가운데."""
    alpha = (anova.get("test_1") or anova.get("test_2") or {}).get("alpha", 0.05)
    rows = []
    for num, key, _, short, _, _ in TESTS:
        t = anova.get(key)
        if not t:
            continue
        eta = t["effect_size_eta_squared"]
        sig = t["is_significant"]
        state = f'<span class="st {"ok" if sig else "g"}">{"차이 있음" if sig else "차이 없음"}</span>'
        # 2단 정렬: 윗줄 검증 이름 ↔ 판정, 아랫줄 F값(큰 숫자) ↔ p값 · η² (양 끝 맞춤)
        rows.append(f'<div class="di-row"><div class="di-h"><span>{short} {TEST_PLAIN[num]}</span>{state}</div>'
                    f'<div class="di-v"><b>{t["f_statistic"]:.1f}</b><span class="pre">F값 · p {V.p_text(t["p_value"])}'
                    f' · η² <b>{eta:.2f}</b> {V.eta_level_ko(eta)}</span></div></div>')
    tip = (f"세 그룹 이상의 평균 AUC 차이가 우연인지 확인해요(One-way ANOVA). 큰 숫자는 F값으로, 클수록 차이가 뚜렷해요. "
           f"p값이 {alpha:g}보다 작으면 우연이 아니라고 봐요(차이 있음). η²는 차이의 크기로 0.14 이상이면 커요.")
    return V.card("One-way ANOVA", "", "".join(rows), f'<span class="k">α = {alpha:g}</span>', cls="di", help=tip)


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
        f'<tr style="cursor:default" title="{sub}"><td><b>{label}</b></td><td>{r["f_statistic"]:.1f}</td>'
        f'<td>{V.p_text(r["p_value"])}</td><td>{r["eta_squared"]:.2f}</td>'
        f'<td>{_sig_badge(r["is_significant"])}</td></tr>'
        for key, label, sub in SOURCES if (r := rows.get(key)))
    # 짧은 이름표 + 숫자 (#182 공통 원칙). 폴드 대응 확인: 같은 폴드의 네 칸은 독립이 아니어서
    # 폴드마다 (씬파일러 향상 − 일반 향상)을 구해 다시 검정한 값
    checks = []
    inter = rows.get("segment×config") or {}
    thin_up, norm_up = (simple.get("씬파일러") or {}).get("mean"), (simple.get("일반") or {}).get("mean")
    p_inter = V.p_text(inter.get("p_value", 1))
    thin_wins = inter.get("is_significant") and thin_up and norm_up and norm_up > 0 and thin_up > norm_up
    if did:
        if thin_wins:
            # 향상 차이와 결론(몇 배)을 한 줄로: 둘 다 왼쪽 그래프 끝 숫자에서 나오는 값
            checks.append(("결론 · 씬파일러 향상", f'일반 고객보다 {did["mean"]:+.3f} 큼 '
                                                 f'({thin_up / norm_up:.1f}배, p {V.p_text(did["p_value"])})'))
        else:
            checks.append(("폴드 대응 확인 · 향상 차이", f'{did["mean"]:+.3f} (p {V.p_text(did["p_value"])})'))
        checks.append(("95% 신뢰구간", f'{did["ci_low"]:.3f} ~ {did["ci_high"]:.3f}'))
        checks.append(("씬파일러 향상이 더 큰 폴드", f'{did["positive_folds"]} / {did["n_folds"]}개'))
    if thin_wins:
        if not did:
            checks.append(("결론 · 대안 데이터 효과", f"씬파일러 {thin_up / norm_up:.1f}배 (교호작용 p {p_inter})"))
    elif inter.get("is_significant"):
        checks.append(("결론 · 대안 데이터 효과", f"{_did_bigger(two)}에게 더 큼 (교호작용 p {p_inter})"))
    else:
        checks.append(("결론 · 대안 데이터 효과", f"고객 유형별 차이 없음 (교호작용 p {p_inter})"))
    check = "".join(f'<div class="kv"><span>{V.esc(k)}</span><b>{v}</b></div>' for k, v in checks)
    # #232: 설명은 제목 오른쪽 '?' 에 마우스를 올리면 보인다
    tw_tip = (f'고객 유형(씬파일러 / 일반)별 평균 AUC와 95% 신뢰구간이에요. 두 선의 기울기 = 대안 데이터(전통 → 통합)를 더했을 때 AUC가 오른 정도예요. 기울기가 다르면 교호작용이에요. '
              f'{" · ".join(ups)}')
    tab_tip = ("고객 유형(씬파일러 / 일반)과 모델 구성(전통 / 통합)이 AUC에 주는 영향을 함께 봐요. "
               "교호작용이 유의하면 대안 데이터 효과가 고객 유형마다 달라요. 아래 줄은 같은 폴드끼리 짝지어 다시 확인한 값이에요.")
    body = (f'<div class="card"><h3>Two-way ANOVA 교호작용 {V.help_icon(tw_tip)}</h3>'
            f'<div id="tw" class="chart" style="height:280px"></div></div>'
            f'<div class="card"><h3>Two-way ANOVA 결과표 {V.help_icon(tab_tip)}</h3>'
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
    charts, ci_cards, tk_cards = {}, [], []
    for num, key, _, short, what, _ in TESTS:
        t = anova.get(key)
        if not t:
            continue
        card, cid, chart = _ci_card(t, num, short, what, final_data if num == 1 else final_algo)
        charts[cid] = chart
        ci_cards.append(card)
        tk_cards.append(_tukey_card(t, short, what))
    # 두 신뢰구간 그래프의 가로축을 같게 맞춰, 카드끼리 AUC 위치를 바로 비교할 수 있게 한다
    ci = [c for c in charts.values() if c.get("type") == "ci"]
    if len(ci) > 1:
        lo, hi = min(c["lo"] for c in ci), max(c["hi"] for c in ci)
        for c in ci:
            c["lo"], c["hi"] = lo, hi
    two_body, ch = _two_way_panel(_load_two_way())
    charts.update(ch)
    # 공정성 화면과 같은 틀: 왼쪽 340px 큰 숫자 카드(One-way ANOVA, 두 줄 높이),
    # 오른쪽은 검증 1 / 검증 2 를 열로 나란히 - 윗줄 95% CI, 아랫줄 Tukey HSD
    body = (V.head(TITLE, f"{cv_text} · α = {alpha:g}")
            + f'<div class="stat-grid c{len(ci_cards)}">{_anova_card(anova)}{"".join(ci_cards)}{"".join(tk_cards)}</div>'
            + V.bonus("고객 유형 × 모델 구성 (Two-way ANOVA)",
                      f'<div class="row2" style="grid-template-columns:minmax(0,1.2fr) minmax(0,1fr)">{two_body}</div>'))
    V.render("mv-stat", body, {"charts": charts})


_main()
