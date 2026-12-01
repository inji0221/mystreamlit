from contextlib import closing
import json
from pathlib import Path
import sqlite3

import requests

from info import API_URL, SERVICE_KEY


FESTIVAL_YEAR = 2026
DB_PATH = Path(__file__).with_name("festivals.sqlite3")


# 관광 API에서 지정한 연도의 지역 축제 정보를 페이지별로 모읍니다.
def load_events():
    params = {
        "serviceKey": SERVICE_KEY,
        "MobileOS": "ETC",
        "MobileApp": "TourDashboard",
        "_type": "json",
        "lDongRegnCd": "12",  # 전남광주통합특별시
        "eventStartDate": f"{FESTIVAL_YEAR}0101",
        "eventEndDate": f"{FESTIVAL_YEAR}1231",
        "lclsSystm1": "EV",
        "lclsSystm2": "EV01",  # 축제
        "numOfRows": 1000,
        "pageNo": 1,
    }
    festival_url = API_URL.rsplit("/", 1)[0] + "/searchFestival2"
    records = []
    while True:
        response = requests.get(festival_url, params=params, timeout=30)
        if not response.ok:
            return None

        data = response.json().get("response", {})
        if data.get("header", {}).get("resultCode") != "0000":
            return None

        body = data.get("body", {})
        items = body.get("items") or {}
        page_records = items.get("item", [])
        if isinstance(page_records, dict):
            page_records = [page_records]

        records.extend(page_records)
        if len(records) >= int(body.get("totalCount", 0)):
            break
        if not page_records:
            return None
        params["pageNo"] += 1

    return records


# 축제 정보를 SQLite에 저장하고 기존 공식 포스터 주소를 우선 사용합니다.
def save_events(records):
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS festivals (
                id INTEGER PRIMARY KEY,
                content_id TEXT,
                title TEXT,
                start_date TEXT,
                end_date TEXT,
                address TEXT,
                raw_json TEXT NOT NULL UNIQUE,
                poster_url TEXT
            )
        """)
        columns = {column[1] for column in db.execute("PRAGMA table_info(festivals)")}
        if "poster_url" not in columns:
            db.execute("ALTER TABLE festivals ADD COLUMN poster_url TEXT")

        official_posters = dict(db.execute("""
            SELECT content_id, poster_url FROM festivals
            WHERE poster_url LIKE 'https://kfescdn.visitkorea.or.kr/%'
            ORDER BY id
        """))

        rows = []
        for record in records:
            content_id = record.get("contentid")
            poster_url = (
                official_posters.get(str(content_id))
                or record.get("firstimage")
                or record.get("firstimage2")
                or None
            )
            rows.append((
                content_id,
                record.get("title"),
                record.get("eventstartdate"),
                record.get("eventenddate"),
                record.get("addr1"),
                json.dumps(record, ensure_ascii=False, sort_keys=True),
                poster_url,
            ))

        db.executemany("""
            INSERT INTO festivals (
                content_id, title, start_date, end_date, address, raw_json, poster_url
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(raw_json) DO UPDATE SET
                poster_url = COALESCE(festivals.poster_url, excluded.poster_url)
        """, rows)


if __name__ == "__main__":
    records = load_events()
    if records is None:
        raise SystemExit("축제 정보를 불러오지 못했습니다.")
    save_events(records)
    print(f"축제 {len(records):,}건의 정보를 {DB_PATH.name}에 반영했습니다.")
