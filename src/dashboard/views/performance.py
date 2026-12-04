"""모델 성능 페이지 (#182 모델 검증 2안, 시안 mock/val2.html)

대표 숫자 칸(Test Set AUC-ROC) + ROC · PR 곡선 → 목표 4칸 → 혼동행렬 · 한눈에 → 보너스 과제(A/B 테스트, 데이터 변화 감지).
데이터: GET /metrics. 보너스 과제는 GET /ab-test (보너스 5), GET /drift (보너스 4). API 가 아직 없으면 그 자리에 안내만 둔다.
기준 모델(Logistic Regression) 곡선은 /metrics 의 baseline 이 있을 때만 그린다.
"""
import re

import api_client
import features as F
from components import validation_ui as V
from components.api_error import api_error_html, render_api_error
from components.empty_state import pending_html, render_no_report
from components.page_header import render_page_header

TITLE = "모델 성능"
SUBTITLE = "최종 모델이 연체 고객을 얼마나 잘 가려내는지 확인해요."
DATASET_LABEL = "테스트셋"
DEFAULT_TARGETS = {"auc": 0.78, "ks": 0.28, "thin_filer_uplift": 0.03, "psi": 0.1}
ALGORITHM_LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "logistic": "Logistic Regression"}
BASE_LABELS = {"LogisticRegression": ("Logistic Regression", "LR")}
ACCENT, BASELINE = "#3182F6", "#B0B8C1"
GRADE_ST = {"안정": "ok", "주의": "mid", "경고": "red"}
CIRCLED = "①②③④⑤⑥⑦⑧⑨"
# 시나리오 키 → 짧은 설명 (없으면 API 의 이름에서 만든다)
SCENARIO_DESC = {"baseline": "Test 데이터 그대로", "recession": "한도 소진·연체가 늘어난 상황",
                 "app_login_change": "로그인 횟수 세는 방식이 바뀜"}


def _algorithm(name):
    return next((v for k, v in ALGORITHM_LABELS.items() if (name or "").lower().startswith(k)), "최종 모델")


def _base_names(base):
    raw = base.get("model") or "LogisticRegression"
    return BASE_LABELS.get(raw, (raw, raw))


def _uplift(m):
    """씬파일러 향상: 판정 기준인 Train+Val 교차검증 값(#110)을 먼저 쓰고, 없으면 Test 1회 값."""
    cv = m.get("thin_filer_uplift_cv")
    return (cv or m.get("thin_filer_uplift") or {}).get("uplift")


def _targets_and_pass(m):
    """목표값과 달성 여부. 달성 여부는 파이프라인이 값과 함께 계산한 pass 를 먼저 쓴다."""
    t = {**DEFAULT_TARGETS, **(m.get("targets") or {})}
    passes = m.get("pass") or {}
    auc, ks, psi, uplift = m.get("auc"), m.get("ks"), m.get("psi"), _uplift(m)
    ok = {
        "auc": passes.get("auc", auc is not None and auc >= t["auc"]),
        "ks": passes.get("ks", ks is not None and ks >= t["ks"]),
        "uplift": passes.get("thin_filer_uplift", uplift is not None and uplift >= t["thin_filer_uplift"]),
        "psi": passes.get("psi", psi is not None and psi < t["psi"]),
    }
    return t, ok


# ---------------------------------------------------------------------------
# 대표 숫자 칸 + ROC · PR
# ---------------------------------------------------------------------------
def _curves(m, t, ok):
    """ROC · PR 카드 두 장 (A안, #224): 큰 제목은 쉬운 질문, 과제 노션 용어(ROC Curve · AUC)는 아래 작은 줄."""
    base = m.get("baseline") or {}
    name = _algorithm(m.get("model"))
    base_full = _base_names(base)[0]
    default_rate = m["n_default"] / m["n"] if m.get("n") and m.get("n_default") is not None else None
    cm = m.get("confusion_matrix") or {}
    thr = cm.get("threshold")
    lgd = [(ACCENT, f"우리 모델 ({name})")] + ([(BASELINE, f"기존 방식 ({_base_names(base)[1]})")] if base.get("roc_curve") else [])
    auc = m.get("auc")
    # #226: 설명 줄 없이, 과제 노션 이름(ROC Curve 등)은 제목 옆 작은 글자로만 둔다
    roc_tag = f'<span class="k">AUC {"-" if auc is None else f"{auc:.3f}"}</span>'
    # 범례는 두 카드 모두 제목 줄 오른쪽에 둔다: 그래프 위치 · 크기가 두 카드에서 같아진다
    head_lgd = V.legend(lgd)
    chart = '<div id="{}" class="chart" style="height:160px"></div>'
    # #232: 뜻은 제목 오른쪽 '?' 에 마우스를 올리면 보인다
    thr_txt = f"연체 확률 {thr:.0%} 미만 승인" if thr is not None else "지금 승인 기준"
    roc_tip = ("승인 기준을 바꿔 가며, 걸러낸 연체 고객 비율(세로)과 잘못 거절한 정상 고객 비율(가로)을 이은 곡선이에요. "
               "왼쪽 위에 붙을수록 좋고, 곡선 아래 넓이가 AUC예요(1에 가까울수록 좋음). "
               f"빨간 점은 지금 기준({thr_txt}), 대각선은 동전 던지기 수준이에요.")
    pr_tip = ("가로는 걸러낸 연체 고객 비율(Recall), 세로는 거절한 고객 중 실제 연체 비율(Precision)이에요. "
              "오른쪽 위에 붙을수록 좋아요. "
              + (f"점선은 모두 거절했을 때(연체율 {default_rate * 100:.1f}%)예요." if default_rate is not None else ""))
    roc_card = V.card("ROC Curve", "", chart.format("roc"), head_lgd + roc_tag, help=roc_tip)
    pr_card = V.card("Precision-Recall Curve", "", chart.format("pr"), head_lgd, help=pr_tip)

    roc, pr = m.get("roc_curve") or {}, m.get("pr_curve") or {}
    series_roc, series_pr = [], []
    if base.get("roc_curve"):
        series_roc.append({"x": base["roc_curve"]["fpr"], "y": base["roc_curve"]["tpr"], "c": BASELINE, "wd": 2,
                           "name": f"기준 모델 ({base_full})"})
    if base.get("pr_curve"):
        series_pr.append({"x": base["pr_curve"]["recall"], "y": base["pr_curve"]["precision"], "c": BASELINE, "wd": 2,
                          "name": f"기준 모델 ({base_full})"})
    if roc.get("fpr"):
        series_roc.append({"x": roc["fpr"], "y": roc["tpr"], "c": ACCENT, "wd": 3, "name": f"최종 모델 ({name})"})
    if pr.get("recall"):
        series_pr.append({"x": pr["recall"], "y": pr["precision"], "c": ACCENT, "wd": 3, "name": f"최종 모델 ({name})"})
    roc_pt = pr_pt = None
    if cm.get("fp") is not None and (cm["fp"] + cm.get("tn", 0)) and m.get("recall") is not None:
        roc_pt = [cm["fp"] / (cm["fp"] + cm["tn"]), m["recall"]]
    if m.get("recall") is not None and m.get("precision") is not None:
        pr_pt = [m["recall"], m["precision"]]
    now = "지금 기준"
    roc_label = [now, f"연체 {roc_pt[1]:.1%} 거름"] if roc_pt else None
    pr_label = [now, f"거절 중 {pr_pt[1]:.1%} 연체"] if pr_pt else None
    charts = {
        "roc": {"type": "line", "series": series_roc, "xl": "잘못 거절한 정상 고객 비율 (FPR) →",
                "yl": "걸러낸 연체 (TPR) →", "xs": "FPR", "ys": "TPR", "ref": [[0, 0], [1, 1]], "pt": roc_pt,
                "ptLabel": roc_label, "refLabel": {"x": 0.62, "y": 0.62, "dy": 16, "text": "동전 던지기 수준"}},
        "pr": {"type": "line", "series": series_pr, "xl": "걸러낸 연체 고객 비율 (Recall) →",
               "yl": "거절 중 연체 (Precision) →", "xs": "Recall", "ys": "Precision",
               "ref": [[0, default_rate], [1, default_rate]] if default_rate is not None else None, "pt": pr_pt,
               "ptLabel": pr_label, "ptLabelAt": [0.98, 0.62],
               "refLabel": {"x": 0.02, "y": default_rate, "dy": -6, "text": "모두 거절 시"} if default_rate is not None else None},
    }
    return roc_card, pr_card, charts


# ---------------------------------------------------------------------------
# 목표 4칸
# ---------------------------------------------------------------------------
def _tiles(m, t, ok):
    """자세한 지표 (#228): 목표 지표 4칸 + 분류 지표 4칸, 모두 같은 모양. 칸 아래에 목표와 달성 여부만 둔다."""
    psi, ks, auc, uplift = m.get("psi"), m.get("ks"), m.get("auc"), _uplift(m)
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    base_auc = (m.get("baseline") or {}).get("auc")
    base_name = _base_names(m.get("baseline") or {})[1]
    # (이름, 값, 목표, 달성 여부, '?' 설명 #232)
    items = [
        ("AUC-ROC", f3(auc), f"목표 {t['auc']:.2f} 이상", ok["auc"],
         "연체 고객과 정상 고객을 얼마나 잘 구별하는지예요. 0.5는 동전 던지기, 1에 가까울수록 좋아요."),
        ("KS Statistic", f3(ks), f"목표 {t['ks']:.2f} 이상", ok["ks"],
         "연체 고객과 정상 고객의 점수 분포가 가장 크게 벌어진 정도예요. 클수록 두 집단을 잘 나눠요."),
        ("씬파일러 AUC 향상", "-" if uplift is None else f"{uplift:+.3f}", f"목표 +{t['thin_filer_uplift']:.2f} 이상", ok["uplift"],
         "금융 이력이 적은 고객(씬파일러)에서 대안 데이터를 더했을 때 AUC가 얼마나 올랐는지예요."),
        ("PSI", "-" if psi is None else ("< 0.001" if psi < 0.001 else f"{psi:.3f}"), f"목표 {t['psi']:g} 미만", ok["psi"],
         "학습 데이터와 Test 데이터의 점수 분포가 얼마나 달라졌는지예요. 작을수록 안정적이에요."),
        ("Precision", f3(m.get("precision")), "", None, "거절한 고객 중 실제로 연체한 고객의 비율이에요."),
        ("Recall", f3(m.get("recall")), "", None, "실제로 연체한 고객 중 모델이 거절해 걸러낸 비율이에요."),
        ("F1", f3(m.get("f1")), "", None, "Precision과 Recall을 함께 본 점수(조화 평균)예요. 둘 다 높아야 커져요."),
        (f"기준 모델 AUC ({base_name})", f3(base_auc), "", None,
         f"금융 정보만 쓴 기존 방식({base_name})의 AUC예요. 우리 모델과 비교하는 기준이에요."),
    ]
    # 공정성 DI Ratio 카드와 같은 모양: 목표 지표 4개는 큰 숫자 카드, 나머지 4개는 '분류 지표' 카드
    rows = "".join(
        f'<div class="di-row"><div class="di-h"><span>{V.esc(k)} {V.help_icon(tip)}</span>'
        f'<span class="st {"ok" if o else "red"}">{"달성" if o else "미달"}</span></div>'
        f'<div class="di-v"><b>{V.esc(v)}</b><span class="pre">{V.esc(sub)}</span></div></div>'
        for k, v, sub, o, tip in items[:4])
    kpi = V.card("목표 지표", "", rows, "", cls="di kpi",
                 help="과제에서 정한 목표 4개예요. 큰 숫자는 Test 데이터 결과, 옆 글자는 목표예요.")
    cells = "".join(
        f'<div><span>{V.esc(k)} {V.help_icon(tip)}</span><b>{V.esc(v)}</b></div>' for k, v, _, _, tip in items[4:])
    cls_card = V.card("분류 지표", "", f'<div class="clsm">{cells}</div>',
                      '<span class="k">지금 승인 기준</span>',
                      help="지금 승인 기준으로 Test 고객을 승인 / 거절했을 때의 지표예요. 기준 모델 AUC는 비교용이에요.")
    return kpi, cls_card


# ---------------------------------------------------------------------------
# 혼동행렬 + 한눈에
# ---------------------------------------------------------------------------
def _cell(value, rate, code, label, correct):
    """칸 바탕은 모두 같은 회색. 틀린 판단만 숫자를 빨강으로, 아래 막대 길이 = 그 줄(실제 고객)에서의 비율."""
    cls = "ok" if correct else "no"
    return (f'<div class="c {cls}"><div class="ct"><b>{value:,}</b><em>{rate * 100:.1f}%</em></div>'
            f'<span>{code} · {label}</span><i><s style="width:{rate * 100:.1f}%"></s></i></div>')


def _confusion(m):
    """혼동행렬 히트맵 카드 (A안, #224): 칸 이름은 쉬운 말 + 사람 수, '혼동행렬' 용어는 아래 작은 줄."""
    cm = m.get("confusion_matrix") or {}
    tn, fp, fn, tp = (cm.get(k) for k in ("tn", "fp", "fn", "tp"))
    if None in (tn, fp, fn, tp):
        return V.card("혼동행렬 (Confusion Matrix)", "", V.empty("혼동행렬 정보가 없어요."))
    normal, default = tn + fp, fn + tp
    total = normal + default
    tag = f'<span class="k">Test {total:,}명</span>'
    r = lambda a, b: a / b if b else 0  # noqa: E731
    # 가로 = 모델 판단(예측), 세로 = 실제 결과. 칸 비율은 그 줄(실제 고객) 안에서의 비율
    matrix = (f'<div class="cm cm2"><span></span><span class="ch2">승인 <small>정상 예측</small></span>'
              f'<span class="ch2">거절 <small>연체 예측</small></span>'
              f'<span class="rh">실제 정상<b>{normal:,}명</b></span>'
              f'{_cell(tn, r(tn, normal), "TN", "True Negative", True)}{_cell(fp, r(fp, normal), "FP", "False Positive", False)}'
              f'<span class="rh">실제 연체<b>{default:,}명</b></span>'
              f'{_cell(fn, r(fn, default), "FN", "False Negative", False)}{_cell(tp, r(tp, default), "TP", "True Positive", True)}</div>')
    tip = (f"Test 고객 {total:,}명을 실제 결과(세로: 정상 / 연체)와 모델 판단(가로: 승인 / 거절)으로 나눈 표예요. "
           "Positive = 연체(거절), Negative = 정상(승인)이에요. "
           "검은 숫자는 맞게, 빨간 숫자는 틀리게 판단한 고객이에요. 퍼센트와 막대는 그 줄(실제 고객) 안에서의 비율이에요.")
    return V.card("혼동행렬 (Confusion Matrix)", "", matrix, tag, help=tip)


# ---------------------------------------------------------------------------
# 보너스 과제: 기존 CB 모델과 비교 (A/B 테스트 시뮬레이션)
# ---------------------------------------------------------------------------
def _chg(diff_pp, better_low, digits, show_zero=False):
    """%p 변화. 좋아지면 초록, 나빠지면 빨강. 반올림해 0 이면 회색(또는 숨김)."""
    d = round(diff_pp, digits)
    if d == 0:
        return f' <span class="chg n">{0:.{digits}f}%p</span>' if show_zero else ""
    good = d < 0 if better_low else d > 0
    return f' <span class="chg {"g" if good else "b"}">{d:+.{digits}f}%p</span>'


def _policy(key, a, row, thr, is_key):
    b = row["b"]
    thin = (row.get("segments") or {}).get("씬파일러")
    d_app = (b["approval_rate"] - a["approval_rate"]) * 100
    d_bad = (b["bad_rate"] - a["bad_rate"]) * 100
    thin_row = ""
    if thin:
        ta, tb = thin["a"]["approval_rate"], thin["b"]["approval_rate"]
        thin_row = (f'<div class="r"><span>씬파일러 승인율</span><span>{V.pct(ta)} → {V.pct(tb)}'
                    f'{_chg((tb - ta) * 100, False, 1)}</span></div>')
    if key == "same_approval_rate":
        q, t = "승인율을 똑같이 맞추면", ("연체가 더 적어요" if d_bad < 0 else "연체가 더 많아요")
        big = (f'<del>{V.pct(a["bad_rate"], 2)}</del><span>→</span><b>{V.pct(b["bad_rate"], 2)}</b>'
               f'{_chg(d_bad, True, 2)}')
        cap = f'대손율 · 연체 {a["n_bad_approved"]:,}명 → {b["n_bad_approved"]:,}명'
        other = (f'<div class="r"><span>승인율</span><span>{V.pct(a["approval_rate"])} → {V.pct(b["approval_rate"])}'
                 f'{_chg(d_app, False, 1) if abs(d_app) >= 0.05 else ""}</span></div>')
    elif key == "same_bad_rate":
        q, t = "대손율을 똑같이 맞추면", ("더 많이 승인해요" if d_app > 0 else "덜 승인해요")
        big = (f'<del>{V.pct(a["approval_rate"])}</del><span>→</span><b>{V.pct(b["approval_rate"])}</b>'
               f'{_chg(d_app, False, 1)}')
        more = b["n_approved"] - a["n_approved"]
        cap = f"승인율 · {abs(more):,}명 {'더' if more >= 0 else '덜'} 승인"
        other = (f'<div class="r"><span>대손율</span><span>{V.pct(a["bad_rate"], 2)} → {V.pct(b["bad_rate"], 2)}'
                 f'{_chg(d_bad, True, 2) if abs(d_bad) >= 0.05 else ""}</span></div>')
    else:
        both = d_app >= 0 and d_bad <= 0
        q, t = "승인 기준을 똑같이 두면", ("둘 다 좋아져요" if both else "승인율과 대손율이 함께 바뀌어요")
        big = (f'<del>{V.pct(a["approval_rate"])}</del><span>→</span><b>{V.pct(b["approval_rate"])}</b>'
               f'{_chg(d_app, False, 1)}')
        cap = f"승인율 · 연체 확률 {thr:.0%} 미만 승인 · Test 고객 {a['n']:,}명"
        other = (f'<div class="r"><span>대손율</span><span>{V.pct(a["bad_rate"], 2)} → {V.pct(b["bad_rate"], 2)}'
                 f'{_chg(d_bad, True, 2)}</span></div>')
    return (f'<div class="p"><div class="q">{q}</div><div class="t">{t}</div>'
            f'<div class="big">{big}</div>{other}{thin_row}</div>')  # #228: 숫자 아래 작은 설명(cap)은 두지 않는다


def _experiment(data):
    single, rep, size = data.get("ab_single") or {}, data.get("ab_repeated") or {}, data.get("required_sample_size") or {}
    test = single.get("bad_rate_test")
    if not test:
        return ""
    # 짧은 이름표 + 숫자 (#182 공통 원칙): 고객을 무작위로 반씩 나눠 실제로 실험했다면
    sig = test["p_value"] < 0.05
    # 공정성 테마: 이름 → 큰 숫자 → 작은 설명 3칸, 판정은 색 글자
    items = [("한 번 실험 · 대손율 차이", f'{test["diff"] * 100:+.2f}%p',
              f'p = {test["p_value"]:.2f} · <span class="st {"ok" if sig else "g"}">{"차이 있음" if sig else "차이 없음"}</span>')]
    if rep.get("n_rep"):
        items.append((f'{rep["n_rep"]:,}번 반복 · 유의한 비율', f'{rep["share_significant_bad_rate"] * 100:.0f}%',
                      "p &lt; 0.05 가 나온 비율"))
    if size.get("applicants_total"):
        items.append(("필요 고객 수", f'{size["applicants_total"]:,}명',
                      f'한쪽 {size["applicants_per_arm"]:,}명 · 검정력 {size["power"] * 100:.0f}%'))
    rows = "".join(f'<div class="c"><span>{V.esc(k)}</span><b>{V.esc(v)}</b><small>{s}</small></div>' for k, v, s in items)
    return V.card("A/B 테스트", "", f'<div class="abx">{rows}</div>',
                  help="고객을 무작위로 반씩 나눠 두 모델로 심사했다고 가정하고, 대손율 차이가 우연이 아닌지 검정한 결과예요. "
                       "필요 고객 수는 그 차이를 잡아내려면 몇 명이 필요한지예요.")


def _tab_ab():
    try:
        data = api_client.ab_test()
    except Exception as e:
        return api_error_html("GET /ab-test", e, "inline")
    if data == api_client.NOT_READY:
        return pending_html("GET /ab-test", "#139")
    if data is None:
        return V.report_missing("ab_test")
    models, auc = data.get("models") or {}, data.get("test_auc") or {}
    tip = ("A: " + models.get("a", "기존 CB 모델") + (f" · AUC {auc['a']:.3f}" if auc.get("a") is not None else "")
           + " / B: " + models.get("b", "대안신용평가 모델") + (f" · AUC {auc['b']:.3f}" if auc.get("b") is not None else "")
           + ". 같은 Test 고객을 두 모델로 각각 심사했어요. 대손율은 승인한 고객 중 실제 연체 비율이에요 (금액 정보가 없어 건수 기준).")
    pol = data.get("policies") or {}
    a, rows, thr = pol.get("a") or {}, pol.get("policies") or {}, pol.get("threshold_a", 0.5)
    cards = "".join(_policy(k, a, rows[k], thr, k == "same_approval_rate")
                    for k in ("same_approval_rate", "same_bad_rate", "same_threshold") if k in rows and a)
    return (f'<div class="card"><div class="row" style="gap:18px;flex-wrap:wrap">'
            f'<h3>기존 신용평가(CB) 모델과 비교 {V.help_icon(tip)}</h3><span class="legend">'
            f'<span><i style="background:var(--baseline)"></i>기존 모델 (금융 정보만)</span>'
            f'<span><i style="background:var(--accent)"></i>대안신용평가 모델</span></span></div>'
            f'<div class="pol">{cards}</div></div>{_experiment(data)}')


# ---------------------------------------------------------------------------
# 보너스 과제: 데이터 변화 감지 (PSI · CSI)
# ---------------------------------------------------------------------------
def _scenario_title(key, s, index):
    raw = s.get("name") or s.get("description") or key
    num = re.match(r"^(\d+)\)\s*", raw)
    name = re.sub(r"\s*\(.*\)$", "", re.sub(r"^\d+\)\s*", "", raw))
    n = int(num.group(1)) if num else index
    return (f"{CIRCLED[n - 1]} {name}" if 1 <= n <= len(CIRCLED) else name), name


def _scenario_desc(key, s, base):
    if key in SCENARIO_DESC:
        return SCENARIO_DESC[key]
    if base and s.get("thin_filer_share") and base.get("thin_filer_share") and \
            s["thin_filer_share"] > base["thin_filer_share"] * 1.5:
        return f'씬파일러가 {s["thin_filer_share"] / base["thin_filer_share"]:.0f}배로 늘어난 상황'
    return re.sub(r"^\d+\)\s*", "", s.get("description") or s.get("name") or key)


def _grade_tag(value, grade):
    num = "-" if value is None else (f"{value:.1f}" if value >= 10 else f"{value:.3f}")
    if grade == "경고":
        return f'<span class="w">{num} 경고</span>'
    if grade == "주의":
        return f'<span class="c">{num} 주의</span>'
    return num


def _drift_cards(data):
    scenarios = data.get("scenarios") or {}
    base = scenarios.get("baseline") or next(iter(scenarios.values()), {})
    cards, missed = [], []
    for i, (key, s) in enumerate(scenarios.items()):
        title, name = _scenario_title(key, s, i)
        is_base = s is base
        kv = []
        psi, grade = s.get("score_psi"), s.get("score_grade")
        # 공정성 테마: 등급은 알약 배지 대신 색 글자
        kv.append(f'<div class="kv"><span>점수 변화(PSI)</span><b>{"-" if psi is None else f"{psi:.3f}"}'
                  f'<span class="st {GRADE_ST.get(grade, "g")}">{V.esc(grade or "-")}</span></b></div>')
        if s.get("auc") is not None:
            d = s["auc"] - base.get("auc", s["auc"])
            ch = "" if is_base or abs(d) < 0.0005 else f' <span class="chg {"b" if d <= -0.005 else "n"}">{d:+.3f}</span>'
            kv.append(f'<div class="kv"><span>AUC</span><b>{s["auc"]:.3f}{ch}</b></div>')
        if s.get("approval_rate") is not None:
            d = (s["approval_rate"] - base.get("approval_rate", s["approval_rate"])) * 100
            ch = "" if is_base or abs(d) < 0.05 else f' <span class="chg {"b" if d <= -2 else "n"}">{d:+.1f}%p</span>'
            kv.append(f'<div class="kv"><span>승인율</span><b>{s["approval_rate"] * 100:.1f}%{ch}</b></div>')
        if s.get("thin_filer_share") is not None:
            d = (s["thin_filer_share"] - base.get("thin_filer_share", s["thin_filer_share"])) * 100
            ch = "" if is_base or abs(d) < 1 else f' <span class="chg b">{d:+.1f}%p</span>'
            kv.append(f'<div class="kv"><span>씬파일러 비율</span><b>{s["thin_filer_share"] * 100:.1f}%{ch}</b></div>')
        flagged = s.get("flagged") or []
        if flagged:
            parts = []
            for j, f in enumerate(flagged):
                c = (s.get("csi") or {}).get(f) or {}
                val = c.get("index")
                num = "-" if val is None else (f"{val:.1f}" if val >= 10 else f"{val:.3f}")
                label = (f'<b class="nw">{V.esc(F.label(f))}</b>' if j == 0
                         else f'<span class="nw">{V.esc(F.label(f))}</span>')
                parts.append(f'{label} {V.esc(c.get("grade") or "")} ({"CSI " if j == 0 else ""}{num})')
            text = " · ".join(parts)
            if len(flagged) == 1 and grade == "안정":
                text += " · CSI로만 감지"
            flag = f'<div class="flag r">{text}</div>'
        elif is_base:
            flag = '<div class="flag">바뀐 입력 정보 없음</div>'
        else:
            missed.append(title.split(" ")[0])
            flag = '<div class="flag r"><b>PSI·CSI 모두 놓침</b> · 고객 유형 비율 확인 필요</div>'
        # #228: 시나리오 설명 줄은 두지 않고, 마우스를 올리면 보이게 한다
        cards.append(f'<div class="s" title="{V.esc(_scenario_desc(key, s, base))}">'
                     f'<h4>{V.esc(title)}</h4>{"".join(kv)}{flag}</div>')
    return "".join(cards), missed


def _drift_table(data):
    scenarios = list((data.get("scenarios") or {}).values())
    feats = list((scenarios[0].get("csi") or {}).keys()) if scenarios else []
    head = "".join(f"<th>{V.esc(_scenario_title('', s, 0)[1])}</th>" for s in scenarios)
    rows = [f'<tr class="sum"><td>모델 점수 PSI</td>'
            + "".join(f'<td>{_grade_tag(s.get("score_psi"), s.get("score_grade"))}</td>' for s in scenarios) + "</tr>"]
    for f in feats:
        alt = '<span class="alt">대안</span>' if F.is_alternative(f) else ""
        rows.append(f"<tr><td>{V.esc(F.label(f))}{alt}</td>"
                    + "".join(f'<td>{_grade_tag(((s.get("csi") or {}).get(f) or {}).get("index"), ((s.get("csi") or {}).get(f) or {}).get("grade"))}</td>'
                              for s in scenarios) + "</tr>")
    rows.append(f'<tr class="grp"><td colspan="{len(scenarios) + 1}">시나리오를 적용했을 때의 결과</td></tr>')
    for label, fn in (("AUC", lambda s: f'{s["auc"]:.3f}' if s.get("auc") is not None else "-"),
                      ("승인율", lambda s: f'{s["approval_rate"] * 100:.1f}%' if s.get("approval_rate") is not None else "-"),
                      ("씬파일러 비율", lambda s: f'{s["thin_filer_share"] * 100:.1f}%' if s.get("thin_filer_share") is not None else "-")):
        rows.append(f'<tr class="sum"><td>{label}</td>' + "".join(f"<td>{fn(s)}</td>" for s in scenarios) + "</tr>")
    return f'<table class="dtab"><tr><th>입력 정보</th>{head}</tr>{"".join(rows)}</table>'


def _bins_table(data):
    rows, oob = [], []
    for s in (data.get("scenarios") or {}).values():
        _, name = _scenario_title("", s, 0)
        for f in s.get("flagged") or []:
            b = (s.get("top_bins") or {}).get(f) or {}
            c = (s.get("csi") or {}).get(f) or {}
            grade = c.get("grade") or "-"
            tag = f'<span class="{"w" if grade == "경고" else "c"}">{V.esc(grade)}</span>'
            where = f'"{V.esc(b["label"])}"' if b.get("label") is not None else "-"
            ratio = (f'{b["expected"] * 100:.1f}% → {b["actual"] * 100:.1f}%'
                     if b.get("expected") is not None and b.get("actual") is not None else "-")
            rows.append(f"<tr><td>{V.esc(name)}</td><td>{V.esc(F.label(f))}</td><td>{tag}</td><td>{where}</td><td>{ratio}</td></tr>")
            if b.get("expected") == 0 and c.get("index") is not None:
                oob.append(c["index"])
    if not rows:
        return '<p class="foot-note">주의 이상으로 바뀐 입력 정보가 없어요.</p>'
    foot = (f'<p class="foot-note">기준 범위 밖 구간은 학습 데이터 비율이 0이라 CSI 값이 크게 나와요 '
            f'(예: {max(oob):.1f}). 등급(경고)으로 판단하고 숫자 크기는 비교하지 않아요.</p>') if oob else ""
    return (f'<table class="dtab"><tr><th>시나리오</th><th>입력 정보</th><th>등급</th><th>구간</th>'
            f'<th>구간 비율 (학습 → 시나리오)</th></tr>{"".join(rows)}</table>{foot}')


def _tab_drift():
    try:
        data = api_client.drift()
    except Exception as e:
        return api_error_html("GET /drift", e, "inline")
    if data == api_client.NOT_READY:
        return pending_html("GET /drift", "#139")
    if data is None:
        return V.report_missing("drift")
    th = {"stable": 0.1, "caution": 0.25, **(data.get("thresholds") or {})}
    tip = (f"PSI: 모델 점수 분포 변화. CSI: 입력 칸 하나하나의 분포 변화. {th['stable']:g} 미만 안정, "
           f"{th['stable']:g}~{th['caution']:g} 주의, {th['caution']:g} 이상 경고. 기준은 학습(Train) 데이터예요.")
    cards, _missed = _drift_cards(data)
    n_sc = len(data.get("scenarios") or {})
    legend = (f'<span><i style="background:var(--ok)"></i>{th["stable"]:g} 미만 안정</span>'
              f'<span><i style="background:var(--mid)"></i>{th["stable"]:g}~{th["caution"]:g} 주의</span>'
              f'<span><i style="background:var(--fail)"></i>{th["caution"]:g} 이상 경고</span>')
    sub_full = (f"학습 데이터(Train)와 분포를 비교해요. {th['stable']:g} 미만 안정, {th['stable']:g}~{th['caution']:g} 주의, "
                f"{th['caution']:g} 이상 경고예요. 기준 확인 외 {max(n_sc - 1, 0)}개는 Test 데이터를 일부러 바꾼 시나리오예요.")
    return (f'<div class="card"><h3>PSI · CSI 드리프트 감지 {V.help_icon(tip)}</h3>'
            f'<div class="scn" style="grid-template-columns:repeat({max(n_sc, 1)},1fr)">{cards}</div>'
            f'<div class="row" style="margin-top:12px;gap:10px">'
            f'<button class="linkbtn" data-open="mDrift">입력 정보 {len((next(iter((data.get("scenarios") or {}).values()), {}).get("csi") or {}))}개 전체 표 보기 (PSI · CSI)</button>'
            f'<button class="linkbtn" data-open="mBins">가장 많이 바뀐 구간 보기</button>'
            f'<span class="legend" style="margin-left:auto">{legend}</span></div></div>'
            + V.modal("mDrift", f"시나리오별 PSI · CSI (입력 정보 {len((next(iter((data.get('scenarios') or {}).values()), {}).get('csi') or {}))}개)",
                      V.esc(sub_full), _drift_table(data))
            + V.modal("mBins", "가장 많이 바뀐 구간", "경고·주의가 나온 입력 정보에서 학습 데이터 대비 비율이 가장 크게 바뀐 구간이에요.",
                      _bins_table(data), "bins"))


# ---------------------------------------------------------------------------
# 페이지
# ---------------------------------------------------------------------------
def _main():
    try:
        metrics = api_client.metrics()
    except Exception as e:
        render_page_header(TITLE, SUBTITLE)
        render_api_error("GET /metrics", e, "page")
        return
    if metrics is None:
        render_page_header(TITLE, SUBTITLE)
        render_no_report("metrics")
        return

    n = metrics.get("n")
    model = (metrics.get("model") or "").removesuffix(".joblib")
    meta = " · ".join(p for p in (f"{DATASET_LABEL} {n:,}명" if n else None, model or None) if p)
    t, ok = _targets_and_pass(metrics)
    roc_card, pr_card, charts = _curves(metrics, t, ok)
    kpi, cls_card = _tiles(metrics, t, ok)
    # 공정성 · 통계 검증과 같은 틀: 왼쪽 340px 목표 지표 카드(두 줄 높이),
    # 오른쪽 윗줄 ROC · PR, 아랫줄 혼동행렬 · 분류 지표
    body = (V.head(TITLE, meta)
            + f'<div class="stat-grid">{kpi}{roc_card}{pr_card}{_confusion(metrics)}{cls_card}</div>'
            + V.bonus("기존 모델과 비교 (A/B 테스트)", _tab_ab())
            + V.bonus("데이터 변화 감지 (PSI · CSI)", _tab_drift()))
    V.render("mv-perf", body, {"charts": charts})


_main()
