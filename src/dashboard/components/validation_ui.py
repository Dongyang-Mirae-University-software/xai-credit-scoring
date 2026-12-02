"""모델 검증 화면(공정성 · 모델 성능 · 통계 검증) 공통 틀 (#182 모델 검증 2안).

세 화면 모두 '왼쪽 대표 숫자 칸 + 오른쪽 주요 차트' 한 줄 아래에 나머지 차트를 두고, 보너스 과제는 맨 아래에 둔다.
- 긴 설명 문장 대신 짧은 이름표와 숫자. 판정은 글자(배지)로만 보여 주고 색 띠 · 동그라미 아이콘은 쓰지 않는다.
- 스타일(validation_ui.css)은 모두 .mv 아래에만 걸려서 고객 심사 · XAI 분석 화면에는 영향이 없다.
- 토글 · 팝업 · 그래프는 validation_ui.js 가 브라우저에서 그린다. 그래프 값은 화면 코드가 API 응답으로 만든 data 로만 넘긴다.
- 모든 값은 FastAPI 응답에서 온다 (모델 파일을 읽지 않는다, MSA).
"""
import json
from html import escape
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
CSS = (HERE / "validation_ui.css").read_text(encoding="utf-8")
JS = (HERE / "validation_ui.js").read_text(encoding="utf-8")


def esc(text):
    return escape(str(text), quote=True)


def render(root_id, body, data=None):
    """페이지 하나를 그린다. body 는 이미 escape 된 HTML. data 는 그래프 값(JSON)."""
    payload = json.dumps(data or {}, ensure_ascii=False).replace("</", "<\\/")
    st.html(f'<style>{CSS}</style><div class="mv" id="{root_id}">{body}</div>'
            f'<script>{JS}\nwindow.MVUI.init({json.dumps(root_id)}, {payload});</script>',
            unsafe_allow_javascript=True)


# ---------------------------------------------------------------------------
# 조각
# ---------------------------------------------------------------------------
def badge(text, kind="g"):
    """판정 배지 (글자만). kind: ok(초록) · no(빨강) · g(회색)."""
    return f'<span class="badge {kind}">{esc(text)}</span>'


def pass_badge(ok, yes="통과", no="미달"):
    return badge("-") if ok is None else badge(yes if ok else no, "ok" if ok else "no")


def pill(text, kind="gray"):
    """보너스 과제(드리프트 · Two-way) 표 안의 작은 등급 표시."""
    return f'<span class="pill {kind}">{esc(text)}</span>'


def help_icon(tip):
    return f'<span class="help" data-tip="{esc(tip)}">?</span>'


def head(title, meta):
    """페이지 머리: 제목 + 오른쪽 한 줄 메타 (예: '테스트셋 22,500명 · 2026.11.05 점검')."""
    return f'<div class="ph"><h1>{esc(title)}</h1><div class="meta">{esc(meta)}</div></div>'


def hero_num(label, value, badge_html, kvs, minis, value_cls=""):
    """대표 숫자 칸. kvs: [(이름, 값 HTML)], minis: [(이름, 값)] 최대 4개 (2 × 2)."""
    rows = "".join(f'<div class="kv"><span>{esc(k)}</span><b>{v}</b></div>' for k, v in kvs)
    tiles = "".join(f'<div><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in minis)
    return (f'<div class="num"><span class="k">{esc(label)}</span>'
            f'<div class="v {value_cls}">{esc(value)} {badge_html}</div>{rows}'
            f'{f"<div class=mini>{tiles}</div>" if tiles else ""}</div>')


def lead(sentence, verdict_html, sub=""):
    """페이지 맨 위 결론 한 문장 (A안, #224). 처음 보는 사람도 결과를 먼저 읽게 한다."""
    return (f'<div class="lead"><h2>{esc(sentence)} {verdict_html}</h2>'
            f'{f"<p>{esc(sub)}</p>" if sub else ""}</div>')


def term(text):
    """카드 아래 작은 용어 줄 (예: 'ROC Curve · AUC 0.889'). 쉬운 제목 아래에 과제 노션의 용어를 남긴다."""
    return f'<p class="term">{text}</p>'


def card(title, desc, body, right="", cls="", style="", help=""):
    """제목 · 한 줄 설명 · 본문 카드. right 는 제목 줄 오른쪽(범례 · 토글) HTML.
    help 를 주면 제목 오른쪽에 '?' 를 두고 마우스를 올리면 그 뜻을 보여 준다 (#230, 고객 심사 입력칸의 '?' 와 같은 방식)."""
    q = f' {help_icon(help)}' if help else ""
    top = (f'<div class="ch"><div><div class="ttl">{esc(title)}{q}</div>'
           f'{f"<div class=ds>{desc}</div>" if desc else ""}</div>{right}</div>')
    return f'<div class="card {cls}" style="{style}">{top}{body}</div>'


def legend(items):
    """[(색, 이름)] → 작은 네모 범례."""
    return '<div class="lgd">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(t)}</span>' for c, t in items) + "</div>"


def section(title):
    """작은 묶음 제목."""
    return f'<div class="sec">{esc(title)}</div>'


def fold(title, body, opened=False):
    """접기 · 펼치기 묶음. 처음에는 접혀 있고, 제목 줄을 누르면 펼쳐진다 (<details>, 다시 그리기 없음)."""
    return (f'<details class="bonus"{" open" if opened else ""}>'
            f'<summary><span class="bt">{esc(title)}</span><span class="bh"></span></summary>'
            f'<div class="bonus-body">{body}</div></details>')


def bonus(title, body, opened=False):
    """보너스 과제 묶음 (제목 앞에 '보너스 과제 · ')."""
    return fold(f"보너스 과제 · {title}", body, opened)


def tabs(group, items, active, cls="seg"):
    """토글. items: [(id, 이름)]. 같은 group 의 .panel 을 바꿔 보여 준다."""
    inner = "".join(f'<button class="tab{" on" if tid == active else ""}" data-tab="{tid}">{esc(name)}</button>'
                    for tid, name in items)
    return f'<div class="tabs {cls}" data-group="{group}">{inner}</div>'


def panel(group, tid, active, body):
    return f'<div class="panel{" on" if tid == active else ""}" id="{tid}" data-group="{group}">{body}</div>'


def modal(mid, title, sub, body, cls=""):
    return (f'<div class="modal {cls}" id="{mid}"><div class="box">'
            f'<div class="row" style="justify-content:space-between"><h3>{esc(title)}</h3>'
            f'<button class="linkbtn" data-close="1">닫기</button></div>'
            f'{f"<p class=sub>{sub}</p>" if sub else ""}{body}</div></div>')


def note_box(html, cls="note"):
    return f'<div class="{cls}">{html}</div>'


def empty(text):
    return f'<div class="empty">{esc(text)}</div>'


# ---------------------------------------------------------------------------
# 숫자
# ---------------------------------------------------------------------------
def p_text(p):
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def p_plain(p):
    """escape 전 글자 (hero_num 의 minis 처럼 나중에 escape 되는 곳)."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}%"


def eta_level_en(eta):
    """η² 해석 (Cohen): 0.14 이상 Large, 0.06 이상 Medium, 그 아래 Small."""
    return "Large" if eta >= 0.14 else "Medium" if eta >= 0.06 else "Small"


def eta_level_ko(eta):
    """η² 해석을 쉬운 말로 (Cohen 기준은 eta_level_en 과 같다)."""
    return "큼" if eta >= 0.14 else "중간" if eta >= 0.06 else "작음"


def report_missing(name):
    """결과 파일이 없을 때 넣는 한 줄 (empty_state.REPORTS 와 같은 문구 · 명령)."""
    from components.empty_state import REPORTS, _model_name
    title, command = REPORTS[name]
    return note_box(f"<b>{esc(title)}</b> 프로젝트 폴더에서 <code>{esc(command.format(model=_model_name()))}</code> "
                    f"실행한 뒤 새로고침하세요.")
