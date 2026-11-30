"""화면 맨 위 64px 헤더 (A안): 남궁은행 CI · '남궁은행' | '대안신용평가 심사 시스템' / '교육용' 배지. 모든 페이지 공통 (app.py 에서 그린다).

본문 블록 간격에 끼지 않도록 사이드바 안에 그리고 position: fixed 로 화면 맨 위에 띄운다
(사이드바는 transform 이 없어 fixed 가 화면 기준으로 잡힌다).
로고를 누르면 고객 심사로 간다: 상담 중인 고객이 있으면 그 결과, 없으면 첫 화면 (사이드바 '고객 심사' 도 같은 동작, go_start).
"""
from base64 import b64encode
from functools import lru_cache
from pathlib import Path

import streamlit as st

from components import customer_form

CSS_PATH = Path(__file__).with_suffix(".css")
SCREENING_PAGE = "views/screening.py"
# 남궁은행 CI (파비콘도 같은 파일, app.py)
BANK_LOGO = Path(__file__).resolve().parents[1] / "assets" / "screening-logos" / "namgung.png"


@lru_cache(maxsize=1)
def _bank_logo():
    data = b64encode(BANK_LOGO.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" width="34" height="34" alt="남궁은행">'


def go_start():
    """로고 · 사이드바 '고객 심사' (버튼 on_click 에서 부른다).
    상담 중인 고객이 있으면 그 고객의 심사 결과로 (정보가 사라진 것처럼 보이지 않게),
    없으면 1/3 본인 확인. 새 고객은 결과 화면의 '상담 마치기' 로 시작한다."""
    customer_id = customer_form.current_customer()
    if customer_id:
        customer_form.open_result(customer_id)
    else:
        customer_form.clear_result()
    st.session_state.hdr_go = True


def render_header(current_page):
    customer_form.init_state()
    with st.sidebar:
        st.html(f"""
        <style>{CSS_PATH.read_text(encoding='utf-8')}</style>
        <header class="hdr">
          <div class="hdr-brand">
            {_bank_logo()}
            <b>남궁은행</b>
            <i class="hdr-sep" aria-hidden="true"></i>
            <span>대안신용평가 심사 시스템</span>
          </div>
          <span class="hdr-edu">교육용</span>
        </header>
        """)
        st.button("처음 화면으로", key="hdr-home", on_click=go_start)
    if st.session_state.pop("hdr_go", False) and current_page.url_path != "":
        st.switch_page(SCREENING_PAGE)
