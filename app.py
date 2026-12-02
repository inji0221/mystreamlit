from pathlib import Path
import subprocess
import sys

import streamlit as st
from streamlit_option_menu import option_menu
import choice
import home
import info
import statis_n


@st.cache_resource(show_spinner=False)
def update_festivals_once():
    script = Path(__file__).resolve().with_name("recommend.py")
    result = subprocess.run([sys.executable, str(script)], capture_output=True)
    if result.returncode != 0:
        print("축제 데이터베이스 갱신에 실패했습니다.")


def open_chat(question):
    st.session_state["initial_chat_question"] = question
    st.session_state["menu_version"] = st.session_state.get("menu_version", 0) + 1


def open_festival_chat(name, start_date):
    date_label = f"{start_date[:4]}년 {start_date[4:6]}월 {start_date[6:]}일"
    open_chat(
        f"{date_label}에 시작하는 {name}에 대해 알려줘. "
        "개최 기간과 장소, 축제의 특징과 주요 볼거리를 설명해 줘."
    )


# 브라우저 탭 제목과 아이콘을 지정하고 넓은 화면으로 표시합니다.
st.set_page_config(page_title="전남광주 관광 여행", page_icon="🌊", layout="wide")
update_festivals_once()

# 공통 CSS를 불러와 화면에 여름 바다 스타일을 적용합니다.
st.markdown(
    f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

# 상단 메뉴를 만들고 선택한 메뉴 이름을 selected에 저장합니다.
menu_options = ["홈", "관광정보", "관광지를 고르세요", "챗봇(물어봐!)", "통계(축제&방문객)"]
menu_version = st.session_state.get("menu_version", 0)
selected = option_menu( 
    menu_title="전남광주통합특별시 (지역 관광정보 안내 서비스) ",
    options=menu_options,
    icons=["house", "info-circle", "map", "chat-dots", "bar-chart"],
    menu_icon="cast",
    default_index=menu_options.index("챗봇(물어봐!)") if menu_version else 0,
    key=f"main-menu-{menu_version}",
    orientation="horizontal",
    styles={
        "container": {"padding": "12px", "background-color": "#ffffff", "border-radius": "20px"},
        "menu-title": {"color": "#075985", "font-weight": "700"},
        "icon": {"color": "#0284c7"},
        "nav-link": {"color": "#164e63", "border-radius": "12px", "--hover-color": "#e0f2fe"},
        "nav-link-selected": {"background-color": "#0369a1", "color": "#ffffff"},
    },
)

# 선택한 메뉴에 해당하는 파일의 화면 함수를 실행합니다.
if selected =='홈':
    home.home(open_festival_chat)
elif selected == '관광정보':
    info.info()
elif selected == '관광지를 고르세요':
    choice.main(open_chat)
elif selected == '챗봇(물어봐!)':
    from chatbot import chatbot

    chatbot(st.session_state.pop("initial_chat_question", None))
elif selected == '통계(축제&방문객)':
    statis_n.statis()
