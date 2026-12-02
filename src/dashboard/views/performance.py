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
GRADE_KIND = {"안정": "ok", "주의": "mid", "경고": "fail"}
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
def _hero_num(m, t, ok):
    auc, base = m.get("auc"), m.get("baseline") or {}
    kvs = [("목표", f"{t['auc']:.2f} 이상")]
    if base.get("auc") is not None:
        kvs.append((f"기준 모델 ({_base_names(base)[1]})", f"{base['auc']:.3f}"))
    thr = (m.get("confusion_matrix") or {}).get("threshold")
    minis = [(k, "-" if m.get(key) is None else f"{m[key]:.3f}")
             for k, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"))]
    minis.append(("승인 기준", "-" if thr is None else f"{thr:.0%}"))
    return V.hero_num("Test Set AUC-ROC", "-" if auc is None else f"{auc:.3f}",
                      V.pass_badge(ok["auc"], "달성"), [(k, V.esc(v)) for k, v in kvs], minis)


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
    roc_term = (f"ROC Curve · AUC {'-' if auc is None else f'{auc:.3f}'} · 목표 {t['auc']:.2f} "
                f"{V.pass_badge(ok['auc'], '달성')}")
    pr_term = "Precision-Recall Curve" + (f" · 점선 = 연체율 {default_rate * 100:.1f}%" if default_rate is not None else "")
    chart = '<div id="{}" class="chart" style="height:180px"></div>'
    roc_card = V.card("연체 고객을 잘 골라내나요?", "왼쪽 위에 붙을수록 좋아요",
                      V.legend(lgd) + chart.format("roc") + V.term(roc_term))
    pr_card = V.card("거절한 고객, 실제로 연체하나요?", "오른쪽 위에 붙을수록 좋아요",
                     chart.format("pr") + V.term(V.esc(pr_term)))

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
                "yl": "걸러낸 연체 고객 비율 (TPR) →", "xs": "FPR", "ys": "TPR", "ref": [[0, 0], [1, 1]], "pt": roc_pt,
                "ptLabel": roc_label, "refLabel": {"x": 0.62, "y": 0.62, "dy": 16, "text": "동전 던지기 수준"}},
        "pr": {"type": "line", "series": series_pr, "xl": "걸러낸 연체 고객 비율 (Recall) →",
               "yl": "거절 중 실제 연체 비율 (Precision) →", "xs": "Recall", "ys": "Precision",
               "ref": [[0, default_rate], [1, default_rate]] if default_rate is not None else None, "pt": pr_pt,
               "ptLabel": pr_label, "ptLabelAt": [0.98, 0.62],
               "refLabel": {"x": 0.02, "y": default_rate, "dy": -6, "text": "모두 거절 시"} if default_rate is not None else None},
    }
    return roc_card, pr_card, charts


# ---------------------------------------------------------------------------
# 목표 4칸
# ---------------------------------------------------------------------------
def _tiles(m, t, ok):
    psi, ks, auc, uplift = m.get("psi"), m.get("ks"), m.get("auc"), _uplift(m)
    items = [
        (f"KS Statistic · 목표 {t['ks']:.2f}", "-" if ks is None else f"{ks:.3f}", ok["ks"]),
        (f"씬파일러 AUC 향상 · 목표 +{t['thin_filer_uplift']:.2f}", "-" if uplift is None else f"{uplift:+.3f}", ok["uplift"]),
        (f"PSI · 목표 {t['psi']:g} 미만", "-" if psi is None else ("< 0.001" if psi < 0.001 else f"{psi:.3f}"), ok["psi"]),
        (f"AUC-ROC · 목표 {t['auc']:.2f}", "-" if auc is None else f"{auc:.3f}", ok["auc"]),
    ]
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><span>{V.esc(k)}</span><b>{V.esc(v)}</b>'
        f'<small class="{"" if o else "no"}">{"달성" if o else "미달"}</small></div>' for k, v, o in items) + "</div>"


# ---------------------------------------------------------------------------
# 혼동행렬 + 한눈에
# ---------------------------------------------------------------------------
def _cell(value, rate, label, correct):
    """맞힌 칸 파랑 · 틀린 칸 빨강, 진하기 = 그 줄에서의 비율. 진하면 흰 글씨."""
    bg = f"rgba(49,130,246,{0.12 + rate * 0.75:.2f})" if correct else f"rgba(240,68,82,{0.10 + rate * 0.6:.2f})"
    fg = "#FFF" if rate > 0.5 else "#191F28"
    return f'<div class="c" style="background:{bg};color:{fg}"><b>{value:,}</b><span>{label} {rate * 100:.1f}%</span></div>'


def _confusion(m):
    """혼동행렬 히트맵 카드 (A안, #224): 칸 이름은 쉬운 말 + 사람 수, '혼동행렬' 용어는 아래 작은 줄."""
    cm = m.get("confusion_matrix") or {}
    tn, fp, fn, tp = (cm.get(k) for k in ("tn", "fp", "fn", "tp"))
    threshold = cm.get("threshold")
    term = V.term("혼동행렬" + (f" · 승인 기준 연체 확률 {threshold:.0%} 미만" if threshold is not None else ""))
    if None in (tn, fp, fn, tp):
        return V.card("심사 결과가 이렇게 나뉘어요", "", V.empty("혼동행렬 정보가 없어요.") + term)
    normal, default = tn + fp, fn + tp
    total = normal + default
    r = lambda a, b: a / b if b else 0  # noqa: E731
    matrix = (f'<div class="cm"><span></span><span>승인</span><span>거절</span>'
              f'<span>잘 갚은 고객<br><b class="h">{normal:,}명</b></span>'
              f'{_cell(tn, r(tn, normal), "맞게 승인", True)}{_cell(fp, r(fp, normal), "괜히 거절", False)}'
              f'<span>연체한 고객<br><b class="h">{default:,}명</b></span>'
              f'{_cell(fn, r(fn, default), "놓친 연체", False)}{_cell(tp, r(tp, default), "막은 연체", True)}</div>')
    caught = round(r(tp, default) * 100)
    say = f'<p class="say1">연체 100명 중 <b>{caught}명</b>을 막아요</p>'
    return V.card(f"{total:,}명 심사 결과", "파랑 = 맞음 · 빨강 = 틀림", matrix + say + term)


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
    return (f'<div class="p{" key" if is_key else ""}"><div class="q">{q}</div><div class="t">{t}</div>'
            f'<div class="big">{big}</div><div class="cap">{cap}</div>{other}{thin_row}</div>')


def _experiment(data):
    single, rep, size = data.get("ab_single") or {}, data.get("ab_repeated") or {}, data.get("required_sample_size") or {}
    test = single.get("bad_rate_test")
    if not test:
        return ""
    # 짧은 이름표 + 숫자 (#182 공통 원칙): 고객을 무작위로 반씩 나눠 실제로 실험했다면
    sig = test["p_value"] < 0.05
    items = [("한 번 실험 · 대손율 차이",
              f'{test["diff"] * 100:+.2f}%p (p = {test["p_value"]:.2f}, {"유의함" if sig else "차이 없음"})')]
    if rep.get("n_rep"):
        items.append((f'{rep["n_rep"]:,}번 반복 · 유의한 비율', f'{rep["share_significant_bad_rate"] * 100:.0f}%'))
    if size.get("applicants_total"):
        items.append((f'필요 고객 수 · 검정력 {size["power"] * 100:.0f}%',
                      f'{size["applicants_total"]:,}명 (한쪽 {size["applicants_per_arm"]:,}명)'))
    rows = "".join(f'<div class="kv"><span>{V.esc(k)}</span><b>{V.esc(v)}</b></div>' for k, v in items)
    return V.card("실제 A/B 실험이라면", "고객을 무작위로 반씩 나눠 실험했을 때", rows)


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
        kv.append(f'<div class="kv"><span>점수 변화(PSI)</span><b>{"-" if psi is None else f"{psi:.3f}"} '
                  f'{V.pill(grade or "-", GRADE_KIND.get(grade, "gray"))}</b></div>')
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
        cards.append(f'<div class="s{"" if is_base else " alert"}"><h4>{V.esc(title)}</h4>'
                     f'<p>{V.esc(_scenario_desc(key, s, base))}</p>{"".join(kv)}{flag}</div>')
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
    return (f'<div class="card"><h3>시나리오별 데이터 변화 감지 {V.help_icon(tip)}</h3>'
            f'<p class="sub">기준 = 학습(Train) 데이터 · {CIRCLED[0]}~{CIRCLED[max(n_sc - 2, 0)]} = Test 데이터를 일부러 바꾼 가상 상황</p>'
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
def _lead(m, ok):
    """결론 한 문장: 연체 고객 10명 중 몇 명을 걸러내는지 + 정상 고객을 잘못 거절하는 비율 (A안, #224)."""
    cm = m.get("confusion_matrix") or {}
    recall, fp, tn = m.get("recall"), cm.get("fp"), cm.get("tn")
    all_ok = all(ok.values())
    verdict = V.badge("목표 달성", "ok") if all_ok else V.badge("일부 미달", "no")
    sentence = (f"연체 고객 10명 중 {round(recall * 10)}명을 걸러내요" if recall is not None
                else "최종 모델 성능")
    sub = (f"정상 고객 거절은 {fp / (fp + tn) * 100:.1f}%예요"
           if fp is not None and tn is not None and (fp + tn) else "")
    return V.lead(sentence, verdict, sub)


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
    body = (V.head(TITLE, meta) + _lead(metrics, ok)
            + f'<div class="row3">{roc_card}{pr_card}{_confusion(metrics)}</div>'
            + V.fold("자세한 지표 · AUC, KS, F1, 씬파일러, PSI",
                     f'<div class="hero" style="grid-template-columns:330px minmax(0,1fr);align-items:start">'
                     f'{_hero_num(metrics, t, ok)}{_tiles(metrics, t, ok)}</div>')
            + V.bonus("기존 모델과 비교 (A/B 테스트)", _tab_ab())
            + V.bonus("데이터 변화 감지 (PSI · CSI)", _tab_drift()))
    V.render("mv-perf", body, {"charts": charts})


_main()
