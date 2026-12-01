from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
from html import escape
from io import BytesIO
from itertools import permutations
from pathlib import Path
import re
from shutil import copytree
from sqlite3 import connect
from tempfile import TemporaryDirectory
from threading import Lock
from time import sleep

import folium
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import requests
import streamlit as st
from streamlit_folium import st_folium


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]
TOUR_CSV = APP_DIR / "data" / "전남.csv"
TOUR_DB = APP_DIR / "data" / "tour.db"
VISION_DIR = ROOT / "vision_lec"
MISSING_PHOTO = Path(__file__).resolve().with_name("images") / "missing_tour_photo.png"
MODEL_NAME = "google/vit-base-patch16-224"
MAX_STOPS = 7
REMOTE_PHOTO_LIMIT = 24
THEMES = ["자연", "맛집", "역사", "문화", "체험", "쇼핑", "레포츠"]
MODES = {"자동차": "car", "도보": "foot", "자전거": "bike"}
GOALS = {"이동 시간 최소": "durations", "이동 거리 최소": "distances"}
API_HEADERS = {"User-Agent": "JeonnamGwangjuTripPlanner/1.0 (Streamlit learning project)"}


# 관광지 분류 코드에 따라 여행 테마를 정합니다.
def place_themes(row):
    type_themes = {
        "14": ("문화",), "28": ("레포츠", "체험"),
        "38": ("쇼핑",), "39": ("맛집",),
    }
    category_themes = {
        "NA": ("자연",), "HS": ("역사", "문화"),
        "VE": ("문화",), "EX": ("체험",), "LS": ("레포츠",),
    }
    if row.contenttypeid in type_themes:
        return type_themes[row.contenttypeid]
    if row.lclsSystm1 in category_themes:
        return category_themes[row.lclsSystm1]
    if row.cat1 == "A01":
        return ("자연",)
    if row.cat2 == "A0201":
        return ("역사", "문화")
    return ("문화",)


# CSV와 SQLite에서 전남·광주 관광지 정보를 불러와 정리합니다.
@st.cache_data
def load_places():
    places = pd.read_csv(TOUR_CSV, dtype=str).fillna("")
    places = places[places["lDongRegnCd"].eq("12")].assign(region="전남")
    with closing(connect(TOUR_DB.as_uri() + "?mode=ro", uri=True)) as db:
        extra = pd.read_sql_query(
            """
            SELECT * FROM tour
            WHERE areacode IN ('5', '38') AND contenttypeid IN ('12', '14', '28', '38', '39')
            """,
            db,
        ).fillna("")
    extra["region"] = extra["areacode"].map({"5": "광주", "38": "전남"})
    places = pd.concat([places, extra], ignore_index=True)
    places["lat"] = pd.to_numeric(places["mapy"], errors="coerce")
    places["lon"] = pd.to_numeric(places["mapx"], errors="coerce")
    places = places[places["lat"].between(33.8, 35.6) & places["lon"].between(124.9, 128)]
    places = places.drop_duplicates("contentid").sort_values("title")
    places["district"] = places["addr1"].str.split().str[1].fillna("")
    places["themes"] = [place_themes(row) for row in places.itertuples()]
    places["image"] = places["firstimage"].str.replace(r"^http:", "https:", regex=True)
    return places.set_index("contentid")


# ViT 이미지 처리기와 모델을 불러오고 실행 장치를 선택합니다.
@st.cache_resource(show_spinner=False)
def load_vit():
    import torch
    from transformers import ViTImageProcessor, ViTModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    model = ViTModel.from_pretrained(MODEL_NAME, add_pooling_layer=False).to(device).eval()
    return processor, model, device


# ViT로 이미지 특징을 추출해 비교할 수 있는 벡터로 변환합니다.
def embed_images(images):
    import torch

    processor, model, device = load_vit()
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.inference_mode():
        vectors = model(**inputs).last_hidden_state[:, 0, :]
    return torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()


# 이미지의 방향을 보정하고 RGB 형식으로 변환합니다.
def read_image(content):
    with Image.open(BytesIO(content)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


# Chroma에 저장된 이미지 벡터를 정규화해 URL별로 정리합니다.
@st.cache_data(show_spinner=False)
def stored_vectors():
    import chromadb
    from chromadb.config import Settings

    # Chroma는 파일을 열 때 쓸 수 있으므로 원본 대신 임시 사본을 읽습니다.
    with TemporaryDirectory() as temp:
        path = copytree(VISION_DIR / "mydb", Path(temp) / "index")
        client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        result = client.get_collection("jtour_backup_768_ed60384f").get(
            include=["metadatas", "embeddings"]
        )
        client.close()
    vectors = result["embeddings"]
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
    return {
        item["url"].replace("http:", "https:", 1): vector
        for item, vector in zip(result["metadatas"], vectors)
        if item.get("url")
    }


# URL에서 이미지를 불러와 사진별 특징 벡터를 만듭니다.
@st.cache_data(ttl=86400, show_spinner=False)
def remote_vectors(urls):
    images = []
    loaded_urls = []
    for url in urls:
        response = requests.get(url, timeout=8)
        if response.ok and response.headers.get("Content-Type", "").startswith("image/"):
            images.append(read_image(response.content))
            loaded_urls.append(url)
    if not images:
        return {}
    return dict(zip(loaded_urls, embed_images(images)))


# 업로드한 사진과 관광지 사진의 유사도를 계산합니다.
def photo_scores(content, candidates):
    known = stored_vectors()
    available = candidates[candidates["image"].ne("")]
    missing = available[~available["image"].isin(known)]
    limit = REMOTE_PHOTO_LIMIT // max(1, missing["region"].nunique())
    supplement = missing.groupby("region", sort=False).head(limit)
    urls = tuple(dict.fromkeys(supplement["image"]))
    if urls:
        known.update(remote_vectors(urls))

    matched = available[available["image"].isin(known)]
    if matched.empty:
        return {}, len(available)
    query = embed_images([read_image(content)])[0]
    matrix = np.stack([known[url] for url in matched["image"]])
    return dict(zip(matched.index, matrix @ query)), len(available)


# 같은 서비스에 동시에 요청하지 않도록 잠금을 제공합니다.
@st.cache_resource
def request_lock(service):
    return Lock()


# 지도 API에 일정 간격을 두고 요청해 응답을 가져옵니다.
@st.cache_data(ttl=86400, show_spinner=False)
def map_request(service, url, params):
    with request_lock(service):
        response = requests.get(url, params=params, headers=API_HEADERS, timeout=15)
        sleep(1)
    if response.ok:
        return response.json()
    return None


# 입력한 주소나 좌표에서 출발지의 위도와 경도를 구합니다.
def locate_start(start):
    coordinates = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", start)
    if coordinates:
        lat, lon = map(float, coordinates.groups())
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return start, (lat, lon)
        return None
    matches = map_request("geocode", "https://nominatim.openstreetmap.org/search", {
        "q": start, "format": "jsonv2", "countrycodes": "kr", "limit": 1,
        "accept-language": "ko",
    })
    if matches:
        match = matches[0]
        return match["display_name"], (float(match["lat"]), float(match["lon"]))
    return None


# 이동 수단에 맞춰 경로 또는 지점 간 이동 정보를 조회합니다.
def osrm(service, mode, points, params):
    coordinates = ";".join(f"{lon:.7f},{lat:.7f}" for lat, lon in points)
    url = f"https://routing.openstreetmap.de/routed-{mode}/{service}/v1/driving/{coordinates}"
    return map_request("route", url, params)


# 출발지와 왕복 조건을 반영해 이동 시간이나 거리가 가장 짧은 순서를 찾습니다.
def best_order(costs, fixed_start, round_trip):
    stops = range(len(costs))
    orders = permutations(stops)
    best = None
    best_cost = float("inf")
    for order in orders:
        if fixed_start and order[0] != 0:
            continue
        if round_trip:
            order = (*order, order[0])
        legs = [costs[a][b] for a, b in zip(order, order[1:])]
        if None not in legs and sum(legs) < best_cost:
            best, best_cost = order, sum(legs)
    return best


# 여행 경로를 지도에 그리고 도착·출발 시간을 일정표에 표시합니다.
def show_plan(stops, points, order, route, departure, stay_minutes, has_origin, open_chat=None):
    distance, duration, finish = st.columns(3)
    distance.metric("이동 거리", f"{route['distance'] / 1000:.1f} km")
    duration.metric("이동 시간", f"{int(np.ceil(route['duration'] / 60))}분")
    location = points[order[0]]
    route_map = folium.Map(location=location, zoom_start=12)
    line = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
    folium.PolyLine(line, color="#0369a1", weight=5, opacity=0.85).add_to(route_map)

    schedule = []
    clock = departure
    for number, index in enumerate(order):
        name, address = stops[index]
        is_return = number > 0 and index == order[0]
        leg = route["legs"][number - 1] if number else {"duration": 0, "distance": 0}
        clock += timedelta(seconds=leg["duration"])
        arrival = clock
        if not is_return and not (has_origin and number == 0):
            clock += timedelta(minutes=stay_minutes)
        schedule.append({
            "순서": number + 1, "장소": f"{name} (복귀)" if is_return else name,
            "도착": arrival.strftime("%m/%d %H:%M"), "출발": clock.strftime("%m/%d %H:%M"),
            "이동 거리 (km)": round(leg["distance"] / 1000, 2),
            "이동 시간 (분)": int(np.ceil(leg["duration"] / 60)),
        })
        if not is_return:
            folium.Marker(
                points[index], tooltip=f"{number + 1}. {escape(name)}",
                popup=folium.Popup(escape(address), max_width=240),
                icon=folium.DivIcon(html=(
                    '<div style="width:28px;height:28px;border-radius:50%;background:#0369a1;'
                    'color:white;text-align:center;line-height:28px;font-weight:bold;'
                    f'border:2px solid white">{number + 1}</div>'
                ), icon_size=(28, 28), icon_anchor=(14, 14)),
            ).add_to(route_map)
    finish.metric("일정 종료", clock.strftime("%m/%d %H:%M"))
    route_map.fit_bounds(line + list(points))
    st_folium(route_map, height=420, use_container_width=True, returned_objects=[])
    st.caption("경로 데이터 © OpenStreetMap 기여자 · [지도 수정](https://www.openstreetmap.org/edit)")
    st.dataframe(schedule, hide_index=True, width="stretch")
    st.caption("일정표는 입력한 체류 시간을 기준으로 계산합니다.")

    if open_chat is not None:
        show_plan_chat(stops, points, order, has_origin, open_chat)


def show_plan_chat(stops, points, order, has_origin, open_chat):
    rows = []
    for index in dict.fromkeys(order):
        if has_origin and index == 0:
            continue
        name, address = (" ".join(value.split()) for value in stops[index])
        lat, lon = points[index]
        rows.append(f"- {name} | 주소 {address} | 위도 {lat:.7f} | 경도 {lon:.7f}")

    def send_question():
        question = st.session_state["trip_chat_prompt"].strip()
        if not question:
            question = "이 코스를 기준으로 관광지별 볼거리와 방문할 때 참고할 점을 알려줘."
        places_text = "\n".join(rows)
        open_chat(f"아래는 방문 순서대로 정리한 관광지야.\n\n{places_text}\n\n{question}")

    with st.form("trip_chat"):
        st.text_area("추가 질문 (선택)", key="trip_chat_prompt",
                     placeholder="예: 이 코스에서 점심 먹기 좋은 곳과 주차 정보를 알려줘.")
        st.form_submit_button("챗봇에게 물어봐", on_click=send_question)


# 지역, 테마, 검색어, 사진으로 관광지를 찾아 결과를 표시합니다.
def explore(places):
    st.header("여행지 탐색")
    region_col, theme_col, search_col = st.columns([1, 2, 2])
    region = region_col.selectbox("지역", ["전남·광주 전체", "전남", "광주"])
    themes = theme_col.multiselect("선호 테마", THEMES, placeholder="자연, 맛집, 역사 등")
    keyword = search_col.text_input("관광지·시군구 검색").strip()
    candidates = places if region == "전남·광주 전체" else places[places["region"].eq(region)]
    if keyword:
        candidates = candidates[
            (candidates["title"] + " " + candidates["addr1"]).str.contains(
                keyword, case=False, regex=False
            )
        ]
    preference = set(themes)
    candidates = candidates.assign(
        preference=candidates["themes"].map(lambda tags: len(preference.intersection(tags)))
    )
    if preference:
        candidates = candidates[candidates["preference"].gt(0)]
    candidates = candidates.sort_values("preference", ascending=False, kind="stable")

    with st.expander("사진으로 비슷한 여행지 찾기"):
        photo = st.file_uploader("분위기를 닮은 여행 사진", type=["jpg", "jpeg", "png", "webp"])
        st.caption(
            "ViT로 관광지 사진과 업로드한 사진을 비교합니다. "
            f"기존 인덱스 외 관광지 사진은 검색마다 최대 {REMOTE_PHOTO_LIMIT}장을 추가로 비교합니다."
        )
        content = photo.getvalue() if photo else b""
        search_key = (sha256(content).hexdigest(), tuple(candidates.index))
        if st.button("유사 사진 검색", disabled=not content or candidates.empty):
            with st.spinner("사진 특징을 비교하고 있습니다. 처음에는 ViT 모델을 준비합니다."):
                scores, available = photo_scores(content, candidates)
            st.session_state["photo_result"] = (search_key, scores, available)
        result = st.session_state.get("photo_result")
        if content and result and result[0] == search_key:
            if result[1]:
                st.caption(f"사진 비교 결과 {len(result[1])}곳 · 사진이 등록된 후보 {result[2]}곳")
                candidates = candidates.assign(similarity=pd.Series(result[1]))
                candidates = candidates[candidates["similarity"].notna()].sort_values(
                    ["similarity", "preference"], ascending=False
                )
            else:
                st.info("이 조건에서 비교할 수 있는 관광지 사진이 없습니다.")

    if candidates.empty:
        st.info("조건에 맞는 여행지가 없습니다.")
        return
    st.caption(f"여행지 {len(candidates)}곳")
    size = 9
    page = st.number_input("검색 결과 페이지", 1, (len(candidates) - 1) // size + 1, key="results_page")
    visible = candidates.iloc[(page - 1) * size:page * size]
    for index in range(0, len(visible), 3):
        for col, row in zip(st.columns(3), visible.iloc[index:index + 3].itertuples()):
            with col.container(border=True):
                local_image = VISION_DIR / "jimages" / f"{row.title}.jpg"
                if row.region == "전남" and row.contenttypeid == "12" and local_image.is_file():
                    card_image = str(local_image)
                else:
                    card_image = row.image.strip() or str(MISSING_PHOTO)
                st.image(card_image, width="stretch")
                st.markdown(f"**{row.title}**")
                st.caption(f"{row.region} {row.district} · {', '.join(row.themes)}")
                if hasattr(row, "similarity"):
                    st.caption(f"사진 유사도 {row.similarity:.3f}")
                st.write(row.addr1)
                st.button(
                    "코스에 담기", key=f"add_{row.Index}",
                    disabled=row.Index in st.session_state["stops"] or len(st.session_state["stops"]) >= MAX_STOPS,
                    on_click=add_stop, args=(row.Index,),
                )


# 선택한 관광지를 여행 코스의 방문 목록에 추가합니다.
def add_stop(place_id):
    st.session_state["stops"] = [*st.session_state["stops"], place_id]


# 방문 장소와 이동 조건을 받아 여행 코스를 계산하고 표시합니다.
def plan(places, open_chat=None):
    st.header("여행 코스 설계")
    selected = st.multiselect(
        f"방문할 장소 (최대 {MAX_STOPS}곳)", places.index.tolist(),
        format_func=lambda key: f"{places.at[key, 'title']} · {places.at[key, 'district']}",
        max_selections=MAX_STOPS, key="stops", placeholder="검색하거나 탐색 결과에서 코스에 담아보세요",
    )
    st.caption("출발지를 비워 두면 선택한 장소 중 이동 조건에 가장 잘 맞는 곳에서 출발합니다.")
    with st.form("trip_settings"):
        start = st.text_input("출발지 주소 또는 위도, 경도 (선택)")
        a, b, c = st.columns(3)
        mode = a.selectbox("이동 수단", list(MODES))
        goal = b.selectbox("경로 기준", list(GOALS))
        stay = c.number_input("장소당 체류 시간 (분)", 0, 240, 45, step=5)
        a, b, c = st.columns(3)
        trip_date = a.date_input("출발 날짜", value=datetime.now(timezone(timedelta(hours=9))).date())
        trip_time = b.time_input("출발 시간", value=time(9))
        round_trip = c.checkbox("출발지로 돌아오기")
        submitted = st.form_submit_button("최적 코스 만들기", type="primary")
    if submitted:
        st.session_state.pop("trip_result", None)
        if not selected or (len(selected) == 1 and not start.strip()):
            st.info("장소를 두 곳 이상 선택하거나 출발지와 방문할 장소 한 곳을 입력하세요.")
            return
        with st.spinner("이동 조건에 맞는 방문 순서를 계산하고 있습니다."):
            chosen = places.loc[selected]
            points = list(zip(chosen["lat"], chosen["lon"]))
            stops = list(zip(chosen["title"], chosen["addr1"]))
            if start.strip():
                origin = locate_start(start.strip())
                if origin is None:
                    st.warning("출발지를 찾을 수 없습니다. 도로명 주소나 위도, 경도를 확인해주세요.")
                    return
                address, point = origin
                stops.insert(0, ("출발지", address))
                points.insert(0, point)
            matrix = osrm("table", MODES[mode], points, {"annotations": "duration,distance"})
            if not matrix or matrix.get("code") != "Ok":
                st.warning("경로 API에서 이동 정보를 받지 못했습니다. 출발지나 이동 수단을 확인해주세요.")
                return
            costs = matrix[GOALS[goal]]
            order = best_order(costs, bool(start.strip()), round_trip)
            if order is None:
                st.warning("선택한 이동 수단으로 모든 장소를 연결할 수 없습니다. 장소나 이동 수단을 바꿔보세요.")
                return
            route = osrm("route", MODES[mode], [points[i] for i in order], {
                "overview": "full", "geometries": "geojson", "continue_straight": "false",
            })
            if not route or route.get("code") != "Ok":
                st.warning("지도에 표시할 경로를 받지 못했습니다. 잠시 후 다시 시도해주세요.")
                return
            st.session_state["trip_result"] = (
                tuple(selected), mode, goal, stops, points, order, route["routes"][0],
                datetime.combine(trip_date, trip_time), stay, bool(start.strip()),
            )
    result = st.session_state.get("trip_result")
    if result and result[0] == tuple(selected):
        st.subheader("여행 일정표")
        st.caption(f"{result[1]} · {result[2]}")
        if result[2] == "이동 거리 최소":
            st.caption("지도 API가 제공하는 각 구간의 추천 도로 경로 길이로 방문 순서를 정합니다.")
        show_plan(*result[3:], open_chat=open_chat)


# 여행지 탐색과 코스 설계 탭을 구성합니다.
def main(open_chat=None):
    st.title("내가 고르는 여행지")
    st.write("전남·광주에서 가고 싶은 곳을 찾고, 내 일정에 맞는 코스를 만들어보세요.")
    if "stops" not in st.session_state:
        st.session_state["stops"] = []
    places = load_places()
    explore_tab, plan_tab = st.tabs(["여행지 탐색", "코스 설계"])
    with explore_tab:
        explore(places)
    with plan_tab:
        plan(places, open_chat)


if __name__ == "__main__":
    st.set_page_config(page_title="내가 고르는 여행지", page_icon="🧭", layout="wide")
    main()
