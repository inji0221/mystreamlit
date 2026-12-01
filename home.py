from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import streamlit as st


DB_PATH = Path(__file__).resolve().with_name("festivals.sqlite3")
KST = timezone(timedelta(hours=9))
RECOMMENDATION_WINDOW_DAYS = 40


def load_recommended_festivals(today):
    if not DB_PATH.is_file():
        return []

    start = (today - timedelta(days=RECOMMENDATION_WINDOW_DAYS)).strftime("%Y%m%d")
    end = (today + timedelta(days=RECOMMENDATION_WINDOW_DAYS)).strftime("%Y%m%d")
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
        festivals = db.execute("""
            WITH candidates AS (
                SELECT id, title, poster_url, start_date,
                       ROW_NUMBER() OVER (
                           PARTITION BY COALESCE(NULLIF(content_id, ''), title)
                           ORDER BY start_date DESC, id DESC
                       ) AS festival_rank
                FROM festivals
                WHERE title <> ''
                  AND start_date <> ''
                  AND start_date <= ?
                  AND COALESCE(NULLIF(end_date, ''), start_date) >= ?
            )
            SELECT id, title, poster_url, start_date
            FROM candidates
            WHERE festival_rank = 1
            ORDER BY start_date DESC, id DESC
            LIMIT 3
        """, (end, start)).fetchall()

    # 시작일이 늦은 축제 3개를 고른 뒤, 시작일이 빠른 순서로 표시합니다.
    return festivals[::-1]


def home(open_festival_chat):
    festivals = load_recommended_festivals(datetime.now(KST).date())

    with st.container(key="home-festival-posters"):
        st.subheader("이달의 추천 여행지", text_alignment="center")
        st.html("""
            <style>
                .st-key-home-festival-posters .stButton img {
                    display: block;
                    width: 100%;
                    aspect-ratio: 3 / 4;
                    max-height: 380px;
                    object-fit: contain;
                    margin: 0 auto 0.5rem;
                }
                .st-key-home-festival-posters .stButton button p {
                    width: 100%;
                    text-align: center;
                }
            </style>
        """)
        if festivals:
            for column, (festival_id, name, poster_url, start_date) in zip(st.columns(3), festivals):
                with column:
                    label = f"![축제 포스터](<{poster_url}>) {name}" if poster_url else name
                    st.button(
                        label,
                        key=f"festival-{festival_id}",
                        width="stretch",
                        help="챗봇에서 축제 알아보기",
                        on_click=open_festival_chat,
                        args=(name, start_date),
                    )
        else:
            st.info(f"오늘 기준 앞뒤 {RECOMMENDATION_WINDOW_DAYS}일 동안의 축제 일정이 없습니다.")

    # 실행 위치와 관계없이 home.py 옆 images 폴더에서 대표 그림을 찾습니다.
    image_path = Path(__file__).resolve().parent / "images" / "jindo_bridge_illustration.png"
    if image_path.exists():
        st.image(
            str(image_path),
            use_container_width=True,
            caption="진도대교와 푸른 바다를 표현한 AI 생성 그림",
        )
    else:
        st.info("그림 파일을 찾을 수 없습니다.")

    # 대표 그림 아래에 여행지 소개 문구를 표시합니다.
    st.subheader("전남광주통합특별시로 떠나는 특별한 여행")

    st.write("""
    전남광주통합특별시는 아름다운 바다와 섬, 풍부한 자연환경,
    다양한 문화유산과 맛있는 남도 음식을 만날 수 있는
    대표적인 국내 여행지입니다.

    여수, 순천, 목포, 담양, 신안 등 지역마다
    다양한 관광 명소를 찾아 여행을 즐겨보세요

    전남광주통합특별시 관광정보에서는 관광지
    다양한 관광 정보를 확인할 수 있습니다.
    """)

