"""모델 검증 화면(공정성 · 모델 성능 · 통계 검증) 공통 틀.

시안 model_validation_redesign_v3.html 의 구성: 페이지 머리 → 결론 + 핵심 숫자 한 줄 → 페이지 안 탭 → 탭마다 카드,
긴 표는 「자세히」 팝업. 한 화면(1440×900)에 스크롤 없이 담는다.
- 스타일(validation_ui.css)은 모두 .mv 아래에만 걸려서 고객 심사 · XAI 분석 화면에는 영향이 없다.
- 탭 · 팝업 · 그래프는 validation_ui.js 가 브라우저에서 그린다. 그래프 값은 화면 코드가 API 응답으로 만든 data 로만 넘긴다.
- 모든 값은 FastAPI 응답에서 온다 (모델 파일을 읽지 않는다, MSA).
"""
import json
from html import escape
from pathlib import Path

import streamlit as st

from components import ui

HERE = Path(__file__).parent
CSS = (HERE / "validation_ui.css").read_text(encoding="utf-8")
JS = (HERE / "validation_ui.js").read_text(encoding="utf-8")

# st.html 은 HTML 안의 <svg> 를 지우므로 아이콘은 기존 ui.icon(이미지 data URI)으로 넣는다
CHECK = ui.icon("check", "#FFFFFF", 18, cls="")
CROSS = ui.icon("x", "#FFFFFF", 18, cls="")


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
def pill(text, kind="gray"):
    return f'<span class="pill {kind}">{esc(text)}</span>'


def pass_pill(ok, yes="통과", no="미달"):
    return pill("-", "gray") if ok is None else pill(yes if ok else no, "ok" if ok else "fail")


def help_icon(tip):
    return f'<span class="help" data-tip="{esc(tip)}">?</span>'


def head(title, subtitle, meta):
    """페이지 머리: 제목 · 설명 · 오른쪽 메타 [(라벨, 값)]."""
    cells = "".join(f"<div>{esc(k)}<b>{esc(v)}</b></div>" for k, v in meta if v is not None)
    return (f'<div class="ph"><div><h2>{esc(title)}</h2><p>{esc(subtitle)}</p></div><span class="sp"></span>'
            f'<div class="meta">{cells}</div></div>')


def verdict_cell(ok, title, sub):
    """결론 칸. title · sub 는 이미 escape 된 HTML."""
    return (f'<div class="v{"" if ok else " fail"}"><div class="ic">{CHECK if ok else CROSS}</div>'
            f'<div><strong>{title}</strong><span>{sub}</span></div></div>')


def kpi(label, tip, value, ok, sub, yes="통과"):
    """핵심 숫자 칸. sub 는 이미 escape 된 HTML."""
    return (f'<div class="kpi"><div class="l">{esc(label)} {help_icon(tip) if tip else ""}</div>'
            f'<div class="n"><b>{esc(value)}</b>{pass_pill(ok, yes)}</div><div class="s">{sub}</div></div>')


def tabs(group, items, active):
    """items: [(탭 id, 이름, 추가 과제 여부)]"""
    inner = "".join(
        f'<button class="tab{" on" if tid == active else ""}" data-tab="{tid}">{esc(name)}'
        f'{"<span class=tag>추가 과제</span>" if extra else ""}</button>' for tid, name, extra in items)
    return f'<div class="tabs" data-group="{group}">{inner}</div>'


def panel(group, tid, active, style, body):
    return f'<div class="panel{" on" if tid == active else ""}" id="{tid}" data-group="{group}" style="{style}">{body}</div>'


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


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}%"


def josa(word, with_batchim, without):
    last = (word or "").rstrip()[-1:]
    if "가" <= last <= "힣":
        return with_batchim if (ord(last) - 0xAC00) % 28 else without
    if last.isdigit():
        return with_batchim if last in "013678" else without
    return with_batchim if last.upper() in "LMN" else without


def eta_level_kr(eta):
    return "큼" if eta >= 0.14 else "중간" if eta >= 0.06 else "작음"


def report_missing(name):
    """결과 파일이 없을 때 탭 안에 넣는 한 줄 (empty_state.REPORTS 와 같은 문구 · 명령)."""
    from components.empty_state import REPORTS, _model_name
    title, command = REPORTS[name]
    return note_box(f"<b>{esc(title)}</b> 프로젝트 폴더에서 <code>{esc(command.format(model=_model_name()))}</code> "
                    f"실행한 뒤 새로고침하세요.")
