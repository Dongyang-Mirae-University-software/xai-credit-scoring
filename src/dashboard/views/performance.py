"""모델 성능 페이지 (시안 model_validation_redesign_v3.html)

결론 + 성능 목표 4개 → 탭 [판별 성능(ROC · PR · 혼동행렬) | 기존 모델과 비교(추가 과제) | 데이터 변화 감지(추가 과제)].
데이터: GET /metrics. 보너스는 GET /ab-test (보너스 5), GET /drift (보너스 4). API 가 아직 없으면 그 탭에 안내만 둔다.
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
SUBTITLE = "최종 모델이 부도 고객을 얼마나 잘 가려내는지 확인해요."
DATASET_LABEL = "테스트셋"
DEFAULT_TARGETS = {"auc": 0.78, "ks": 0.28, "thin_filer_uplift": 0.03, "psi": 0.1}
ALGORITHM_LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "logistic": "Logistic Regression"}
DATA_LABELS = {"integrated": "통합 데이터", "financial_only": "금융 데이터", "alternative_only": "대안 데이터"}
ACCENT, BASELINE = "#1F4FD8", "#8A94A6"
GRADE_KIND = {"안정": "ok", "주의": "mid", "경고": "fail"}
CIRCLED = "①②③④⑤⑥⑦⑧⑨"
# 시나리오 키 → 짧은 설명 (없으면 API 의 이름에서 만든다)
SCENARIO_DESC = {"baseline": "Test 데이터 그대로", "recession": "한도 소진·연체가 늘어난 상황",
                 "app_login_change": "로그인 횟수 세는 방식이 바뀜"}


def _model_label(name):
    """lightgbm_is_unbalance_integrated_v1.0(.joblib) → 'LightGBM · 통합 데이터 v1.0'. 모르는 이름은 그대로."""
    stem = (name or "-").removesuffix(".joblib")
    algo = next((v for k, v in ALGORITHM_LABELS.items() if stem.lower().startswith(k)), None)
    data = next((v for k, v in DATA_LABELS.items() if k in stem), None)
    ver = re.search(r"_(v[\d.]+)$", stem)
    if not (algo and data):
        return stem
    return f"{algo} · {data}" + (f" {ver.group(1)}" if ver else "")


def _algorithm(name):
    return next((v for k, v in ALGORITHM_LABELS.items() if (name or "").lower().startswith(k)), "최종 모델")


# ---------------------------------------------------------------------------
# 결론 + 핵심 숫자
# ---------------------------------------------------------------------------
def _uplift(m):
    """씬파일러 향상: 판정 기준인 Train+Val 교차검증 값(#110)을 먼저 쓰고, 없으면 Test 1회 값."""
    cv = m.get("thin_filer_uplift_cv")
    return (cv or m.get("thin_filer_uplift") or {}).get("uplift"), cv is not None


def _verdict_and_kpis(m):
    t = {**DEFAULT_TARGETS, **(m.get("targets") or {})}
    passes = m.get("pass") or {}
    auc, ks, psi = m.get("auc"), m.get("ks"), m.get("psi")
    uplift, from_cv = _uplift(m)
    ok = {
        "auc": passes.get("auc", auc is not None and auc >= t["auc"]),
        "ks": passes.get("ks", ks is not None and ks >= t["ks"]),
        "uplift": passes.get("thin_filer_uplift", uplift is not None and uplift >= t["thin_filer_uplift"]),
        "psi": passes.get("psi", psi is not None and psi < t["psi"]),
    }
    cv, test = m.get("thin_filer_uplift_cv") or {}, m.get("thin_filer_uplift") or {}
    up_tip = "대안 데이터를 넣었을 때 씬파일러의 AUC가 얼마나 오르는지."
    if cv:
        up_tip += f" Train+Validation 5-Fold 교차검증 값({cv.get('auc_without_alt', 0):.3f} → {cv.get('auc_with_alt', 0):.3f})."
    if test.get("uplift") is not None and cv:
        up_tip += f" Test 씬파일러는 {test.get('n_thin_filer', 0):,}명뿐이라 {test['uplift']:+.3f}로 흔들려요"
    psi_text = "-" if psi is None else ("< 0.001" if psi < 0.001 else f"{psi:.3f}")
    kpis = (
        V.kpi("AUC-ROC", "부도 고객과 정상 고객을 얼마나 잘 구분하는지. 1이면 완벽, 0.5면 동전 던지기 수준",
              "-" if auc is None else f"{auc:.3f}", ok["auc"], f"목표 {t['auc']:.2f} 이상", "달성")
        + V.kpi("KS 통계량", "부도·정상 고객의 점수 분포가 가장 크게 벌어지는 정도. 클수록 잘 구분해요",
                "-" if ks is None else f"{ks:.3f}", ok["ks"], f"목표 {t['ks']:.2f} 이상", "달성")
        + V.kpi("씬파일러 AUC 향상", up_tip, "-" if uplift is None else f"{uplift:+.3f}", ok["uplift"],
                f"목표 +{t['thin_filer_uplift']:.2f} 이상" + (" · 교차검증 기준" if from_cv else ""), "달성")
        + V.kpi("PSI", "학습 데이터와 테스트 데이터의 점수 분포가 얼마나 달라졌는지. 0.1 미만이면 안정", psi_text, ok["psi"],
                f"목표 {t['psi']:g} 미만" + (f" · 실제 {psi:.4f}" if psi is not None and psi < 0.001 else ""), "달성")
    )
    n_ok = sum(1 for v in ok.values() if v)
    base = m.get("baseline") or {}
    if n_ok == len(ok):
        sub = (f"기존 모델(AUC {base['auc']:.3f})보다 부도 고객을 더 잘 가려내요."
               if base.get("auc") is not None and auc is not None and auc > base["auc"]
               else f"{DATASET_LABEL} AUC {auc:.3f}로 목표({t['auc']:.2f})를 넘었어요.")
        cell = V.verdict_cell(True, f"성능 목표 {len(ok)}개 모두 달성", V.esc(sub))
    else:
        names = {"auc": "AUC-ROC", "ks": "KS 통계량", "uplift": "씬파일러 AUC 향상", "psi": "PSI"}
        missed = [names[k] for k, v in ok.items() if not v]
        cell = V.verdict_cell(False, f"성능 목표 {len(ok)}개 중 {len(missed)}개가 미달이에요",
                              V.esc(", ".join(missed) + V.josa(missed[-1], "이", "가") + " 목표에 못 미쳐요."))
    return f'<div class="verdict">{cell}{kpis}</div>'


# ---------------------------------------------------------------------------
# 탭 1: 판별 성능
# ---------------------------------------------------------------------------
def _cell(value, rate, label):
    """기존 화면과 같은 색: 파랑 rgba(31,79,216, 0.12 + 0.56 × 비율), 진하기 0.4 초과면 흰 글씨."""
    alpha = 0.12 + 0.56 * rate
    color = "#FFF" if alpha > 0.4 else "#0F1B2D"
    return (f'<div class="c" style="background:rgba(31,79,216,{alpha:.2f});color:{color}">'
            f'<b>{value:,}</b><span>{label} {rate * 100:.1f}%</span></div>')


def _confusion(m):
    cm = m.get("confusion_matrix") or {}
    tn, fp, fn, tp = (cm.get(k) for k in ("tn", "fp", "fn", "tp"))
    threshold = cm.get("threshold")
    sub = "현재 기준" + (f"(부도 확률 {threshold:.0%} 미만 승인)" if threshold is not None else "") + "으로 심사한 결과예요."
    if None in (tn, fp, fn, tp):
        return f'<div class="card"><h3>혼동행렬</h3><p class="sub">{sub}</p>{V.empty("혼동행렬 정보가 없어요.")}</div>'
    normal, default = tn + fp, fn + tp
    total, approved = normal + default, tn + fn
    r = lambda a, b: a / b if b else 0  # noqa: E731
    fp_rate = r(fp, normal)
    one_in = round(1 / fp_rate) if fp_rate > 0 else None
    mini = "".join(
        f'<span>{label} {V.help_icon(desc)}<b>{"-" if v is None else f"{v:.3f}"}</b></span>'
        for label, v, desc in (("Precision", m.get("precision"), "거절한 고객 중 실제 부도 고객 비율"),
                               ("Recall", m.get("recall"), "실제 부도 고객 중 거절로 걸러낸 비율"),
                               ("F1", m.get("f1"), "Precision과 Recall의 조화 평균")))
    fp_line = (f"<b>정상 고객 {one_in}명 중 1명꼴로 거절돼요</b> ({normal:,}명 중 {fp:,}명)."
               if one_in and one_in > 1 else f"<b>정상 고객 {normal:,}명 중 {fp:,}명을 거절했어요.</b>")
    say = (f'<div><b>부도 고객 {default:,}명 중 {tp:,}명을 거절했어요.</b> Recall {r(tp, default) * 100:.1f}%, '
           f'놓친 부도 고객은 {fn:,}명이에요.</div>'
           f'<div>{fp_line} 승인 기준을 높이면 줄일 수 있지만 놓치는 부도 고객이 늘어나요.</div>'
           f'<div><b>전체 승인율은 {r(approved, total) * 100:.1f}%예요.</b> {total:,}명 중 {approved:,}명을 승인했어요.</div>')
    return (f'<div class="card"><h3>혼동행렬</h3><p class="sub">{sub}</p>'
            f'<div class="cm"><div></div><div class="h">예측: 승인</div><div class="h">예측: 거절</div>'
            f'<div class="h">실제<br>정상<br>{normal:,}</div>{_cell(tn, r(tn, normal), "맞게 승인")}{_cell(fp, fp_rate, "잘못 거절")}'
            f'<div class="h">실제<br>부도<br>{default:,}</div>{_cell(fn, r(fn, default), "놓친 부도")}{_cell(tp, r(tp, default), "맞게 거절")}'
            f'</div><div class="mini">{mini}</div><div class="say" style="font-size:12px;line-height:1.55">{say}</div></div>')


def _tab_curves(m):
    base = m.get("baseline") or {}
    name = _algorithm(m.get("model"))
    default_rate = m["n_default"] / m["n"] if m.get("n") and m.get("n_default") is not None else None
    cm = m.get("confusion_matrix") or {}
    auc = m.get("auc")
    roc_legend = (f'<span><i style="background:var(--accent)"></i>최종 모델 {auc:.3f}</span>' if auc is not None else "")
    pr_legend = '<span><i style="background:var(--accent)"></i>최종 모델</span>'
    if base:
        roc_legend += (f'<span><i style="background:var(--baseline)"></i>기존 모델'
                       + (f' {base["auc"]:.3f}' if base.get("auc") is not None else "") + "</span>")
        pr_legend += '<span><i style="background:var(--baseline)"></i>기존 모델</span>'
    roc_legend += "<span>○ 현재 승인 기준</span>"
    if default_rate is not None:
        pr_legend += f"<span>--- 무작위({default_rate * 100:.1f}%)</span>"
    pr_sub = (f"부도율 {default_rate * 100:.1f}%인 불균형 데이터라 함께 봐요. 오른쪽 위일수록 좋아요."
              if default_rate is not None else "불균형 데이터라 함께 봐요. 오른쪽 위일수록 좋아요.")
    body = (f'<div class="card"><h3>ROC 곡선</h3><p class="sub">왼쪽 위로 붙을수록 잘 구분하는 모델이에요.</p>'
            f'<div id="roc" class="chart"></div><div class="legend">{roc_legend}</div></div>'
            f'<div class="card"><h3>Precision-Recall 곡선</h3><p class="sub">{pr_sub}</p>'
            f'<div id="pr" class="chart"></div><div class="legend">{pr_legend}</div></div>'
            + _confusion(m))

    charts = {}
    roc, pr = m.get("roc_curve") or {}, m.get("pr_curve") or {}
    series_roc, series_pr = [], []
    if base.get("roc_curve"):
        series_roc.append({"x": base["roc_curve"]["fpr"], "y": base["roc_curve"]["tpr"], "c": BASELINE, "wd": 1.5,
                           "name": f'기준 모델 ({base.get("model", "Logistic Regression")})'})
    if base.get("pr_curve"):
        series_pr.append({"x": base["pr_curve"]["recall"], "y": base["pr_curve"]["precision"], "c": BASELINE, "wd": 1.5,
                          "name": f'기준 모델 ({base.get("model", "Logistic Regression")})'})
    if roc.get("fpr"):
        series_roc.append({"x": roc["fpr"], "y": roc["tpr"], "c": ACCENT, "wd": 2.5, "name": f"최종 모델 ({name})"})
    if pr.get("recall"):
        series_pr.append({"x": pr["recall"], "y": pr["precision"], "c": ACCENT, "wd": 2.5, "name": f"최종 모델 ({name})"})
    roc_pt = pr_pt = None
    if cm.get("fp") is not None and (cm["fp"] + cm.get("tn", 0)) and m.get("recall") is not None:
        roc_pt = [cm["fp"] / (cm["fp"] + cm["tn"]), m["recall"]]
    if m.get("recall") is not None and m.get("precision") is not None:
        pr_pt = [m["recall"], m["precision"]]
    charts["roc"] = {"type": "line", "series": series_roc, "xl": "잘못 거절한 정상 고객 비율 (FPR)",
                     "yl": "걸러낸 부도 고객 비율 (TPR)", "xs": "FPR", "ys": "TPR", "ref": [[0, 0], [1, 1]],
                     "pt": roc_pt, "ptLabel": "현재 기준", "ptDy": 14}
    charts["pr"] = {"type": "line", "series": series_pr, "xl": "걸러낸 부도 고객 비율 (Recall)",
                    "yl": "거절 중 실제 부도 비율 (Precision)", "xs": "Recall", "ys": "Precision",
                    "ref": [[0, default_rate], [1, default_rate]] if default_rate is not None else None,
                    "pt": pr_pt, "ptLabel": "현재 기준", "ptDy": -8}
    return body, charts


# ---------------------------------------------------------------------------
# 탭 2: 기존 CB 모델과 비교 (A/B 테스트 시뮬레이션)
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
        q, t = "승인율을 똑같이 맞추면", ("부도가 더 적어요" if d_bad < 0 else "부도가 더 많아요")
        big = (f'<del>{V.pct(a["bad_rate"], 2)}</del><span>→</span><b>{V.pct(b["bad_rate"], 2)}</b>'
               f'{_chg(d_bad, True, 2)}')
        cap = f'대손율 · 부도 {a["n_bad_approved"]:,}명 → {b["n_bad_approved"]:,}명'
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
        cap = f"승인율 · 부도 확률 {thr:.0%} 미만 승인 · Test 고객 {a['n']:,}명"
        other = (f'<div class="r"><span>대손율</span><span>{V.pct(a["bad_rate"], 2)} → {V.pct(b["bad_rate"], 2)}'
                 f'{_chg(d_bad, True, 2)}</span></div>')
    return (f'<div class="p{" key" if is_key else ""}"><div class="q">{q}</div><div class="t">{t}</div>'
            f'<div class="big">{big}</div><div class="cap">{cap}</div>{other}{thin_row}</div>')


def _experiment(data):
    single, rep, size = data.get("ab_single") or {}, data.get("ab_repeated") or {}, data.get("required_sample_size") or {}
    test = single.get("bad_rate_test")
    if not test:
        return ""
    sig = test["p_value"] < 0.05
    text = (f'고객을 무작위로 반씩 나눠 한 번 실험하면 대손율 차이는 {test["diff"] * 100:+.2f}%p '
            f'(p = {test["p_value"]:.2f})로 {"우연이 아니에요" if sig else "우연과 구분되지 않아요"}.')
    if rep.get("n_rep"):
        text += f' {rep["n_rep"]:,}번 반복하면 {rep["share_significant_bad_rate"] * 100:.0f}%에서만 유의했어요.'
    if size.get("applicants_total"):
        text += (f' 이 차이를 검정력 {size["power"] * 100:.0f}%로 확인하려면 신청 고객이 '
                 f'모두 {size["applicants_total"]:,}명(한쪽 {size["applicants_per_arm"]:,}명) 필요해요.')
    return V.note_box(f"<b>실제 A/B 실험이라면</b> {V.esc(text)}")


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
           + ". 같은 Test 고객을 두 모델로 각각 심사했어요. 대손율은 승인한 고객 중 실제 부도 비율이에요 (금액 정보가 없어 건수 기준).")
    pol = data.get("policies") or {}
    a, rows, thr = pol.get("a") or {}, pol.get("policies") or {}, pol.get("threshold_a", 0.5)
    cards = "".join(_policy(k, a, rows[k], thr, k == "same_approval_rate")
                    for k in ("same_approval_rate", "same_bad_rate", "same_threshold") if k in rows and a)
    return (f'<div class="card" style="padding:14px 18px"><div class="row" style="gap:18px;flex-wrap:wrap">'
            f'<h3>기존 신용평가(CB) 모델과 비교 {V.help_icon(tip)}</h3><span class="legend">'
            f'<span><i style="background:var(--baseline)"></i>기존 모델 (금융 정보만)</span>'
            f'<span><i style="background:var(--accent)"></i>대안신용평가 모델</span></span></div>'
            f'<div class="pol">{cards}</div></div>{_experiment(data)}')


# ---------------------------------------------------------------------------
# 탭 3: 데이터 변화 감지 (PSI · CSI)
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
                text += " · 칸별 검사(CSI)로만 잡혀요"
            flag = f'<div class="flag r">{text}</div>'
        elif is_base:
            flag = '<div class="flag">바뀐 입력 정보 없음</div>'
        else:
            missed.append(title.split(" ")[0])
            flag = '<div class="flag r"><b>PSI·CSI 모두 놓침</b> · 고객 유형 비율을 따로 봐야 해요</div>'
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
    cards, missed = _drift_cards(data)
    n_sc = len(data.get("scenarios") or {})
    summary = ("<b>정리.</b> PSI는 모델 점수(부도 확률), CSI는 입력 정보 하나하나의 분포 변화예요. "
               "<b>점수 PSI가 안정이어도 CSI가 경고면 그 정보의 수집 방식이 바뀌었는지 먼저 확인해요.</b>")
    if missed:
        summary += f" {'·'.join(missed)}처럼 고객 구성이 바뀌는 건 PSI·CSI 모두 놓쳐서 <b>세그먼트 비율</b>을 함께 봐야 해요."
    legend = (f'<span><i style="background:var(--ok)"></i>{th["stable"]:g} 미만 안정</span>'
              f'<span><i style="background:var(--mid)"></i>{th["stable"]:g}~{th["caution"]:g} 주의</span>'
              f'<span><i style="background:var(--fail)"></i>{th["caution"]:g} 이상 경고</span>')
    sub_full = (f"학습 데이터(Train)와 분포를 비교해요. {th['stable']:g} 미만 안정, {th['stable']:g}~{th['caution']:g} 주의, "
                f"{th['caution']:g} 이상 경고예요. 기준 확인 외 {max(n_sc - 1, 0)}개는 Test 데이터를 일부러 바꾼 시나리오예요.")
    return (f'<div class="card" style="padding:14px 18px"><h3>데이터가 바뀌면 알아챌 수 있을까? {V.help_icon(tip)}</h3>'
            f'<p class="sub">학습 데이터와 비교해 분포 변화를 재요. 1~{max(n_sc - 1, 1)}번은 Test 데이터를 일부러 바꾼 가상 상황이에요.</p>'
            f'<div class="scn" style="grid-template-columns:repeat({max(n_sc, 1)},1fr)">{cards}</div>'
            f'<div class="row" style="margin-top:12px;gap:10px">'
            f'<button class="linkbtn" data-open="mDrift">입력 정보 {len((next(iter((data.get("scenarios") or {}).values()), {}).get("csi") or {}))}개 전체 표 보기 (PSI · CSI)</button>'
            f'<button class="linkbtn" data-open="mBins">가장 많이 바뀐 구간 보기</button>'
            f'<span class="legend" style="margin-left:auto">{legend}</span></div></div>'
            f'<div class="tinfo">{summary}</div>'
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
    curves, charts = _tab_curves(metrics)
    body = (V.head(TITLE, SUBTITLE, [("평가 데이터", f"{DATASET_LABEL} {n:,}명" if n else "-"),
                                     ("모델", _model_label(metrics.get("model")))])
            + _verdict_and_kpis(metrics)
            + V.tabs("perf", [("p1", "판별 성능", False), ("p2", "기존 모델과 비교", True),
                              ("p3", "데이터 변화 감지", True)], "p1")
            + V.panel("perf", "p1", "p1", "grid-template-columns:1fr 1fr 1fr", curves)
            + V.panel("perf", "p2", "p1", "grid-template-rows:auto auto;align-content:start", _tab_ab())
            + V.panel("perf", "p3", "p1", "grid-template-rows:auto auto;align-content:start", _tab_drift()))
    V.render("mv-perf", body, {"charts": charts})


_main()
