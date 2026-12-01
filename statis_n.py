import csv
import io
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# 앱 폴더를 기준으로 데이터 파일 경로를 정합니다.
APP_DIR = Path(__file__).resolve().parent
JEONNAM = set("목포시 여수시 순천시 나주시 광양시 담양군 곡성군 구례군 고흥군 보성군 화순군 장흥군 강진군 해남군 영암군 무안군 함평군 영광군 장성군 완도군 진도군 신안군".split())
GWANGJU = set("동구 서구 남구 북구 광산구".split())
REGIONS = JEONNAM | {f"광주 {district}" for district in GWANGJU}
MONTHS = list(range(1, 13))
SITE_ADMISSIONS_FILE = "tourism_site_admissions.csv"
SITE_ADMISSIONS_SOURCE = "https://know.tour.go.kr/stat/visitStatDis/reportDetail.do?seq=16&pageIndex=1"


# CSV 바이트를 읽어 열 이름의 공백을 정리한 데이터프레임을 만듭니다.
def read_csv(data):
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace")))
    frame = pd.DataFrame(rows, columns=rows.fieldnames)
    return frame.rename(columns=str.strip)


# 시·군·구 이름을 통일하고 광주 자치구에는 광주를 붙입니다.
def normalize_region(value):
    if pd.isna(value):
        return None
    name = re.sub(r"^(전남광주통합특별시|전라남도|광주광역시|전남|광주)\s*", "", str(value).strip())
    if name in JEONNAM:
        return name
    if name in GWANGJU:
        return f"광주 {name}"
    return None


# 쉼표를 제거해 숫자로 변환하고 유한한 0 이상의 값만 남깁니다.
def nonnegative_numbers(series):
    numbers = pd.to_numeric(series.astype("string").str.replace(",", "", regex=False), errors="coerce")
    return numbers.where(numbers.ge(0) & numbers.lt(float("inf")))


def load_site_admissions():
    path = APP_DIR / SITE_ADMISSIONS_FILE
    if not path.is_file():
        return pd.DataFrame()

    frame = read_csv(path.read_bytes())
    if frame.empty:
        return frame

    frame["연월"] = pd.to_datetime(frame["연월"], format="%Y-%m", errors="coerce")
    frame["지역"] = frame["지역"].map(normalize_region)
    frame["입장객수"] = nonnegative_numbers(frame["입장객수"])
    return frame.dropna(subset=["연월", "지역", "관광지", "입장객수"])


def load_festival_months():
    path = APP_DIR / "festivals.sqlite3"
    if not path.is_file():
        return pd.DataFrame(columns=["지역", "연월", "행사명"])

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        events = pd.read_sql_query("""
            SELECT TRIM(title) AS 행사명, start_date, address
            FROM festivals
            WHERE start_date >= '20260101' AND start_date < '20270101'
              AND TRIM(title) <> ''
            ORDER BY start_date, title
        """, db)

    starts = pd.to_datetime(events["start_date"], format="%Y%m%d", errors="coerce")
    events["연월"] = starts.dt.to_period("M").dt.to_timestamp() - pd.DateOffset(years=1)
    events["지역"] = events["address"].str.split().str[1].map(normalize_region)
    return events[["지역", "연월", "행사명"]].dropna().drop_duplicates()


def show_festival_admissions(monthly):
    festivals = load_festival_months()
    if festivals.empty:
        return

    admissions = monthly.reset_index()
    admissions = admissions.loc[admissions["연월"].dt.year.eq(2025)]
    festival_months = festivals[["지역", "연월"]].drop_duplicates()
    admissions = admissions.merge(festival_months, on=["지역", "연월"], how="left", indicator=True)
    admissions["구분"] = admissions["_merge"].eq("both").map({
        True: "축제가 있는 달",
        False: "축제가 없는 달",
    })
    comparison = admissions.groupby(["지역", "구분"], as_index=False).agg(
        월평균입장객=("입장객수", "mean"),
        비교월수=("연월", "size"),
    )
    # 두 그룹 모두 집계된 지역만 같은 지역 안에서 비교합니다.
    comparison = comparison.loc[comparison.groupby("지역")["구분"].transform("size").eq(2)]
    if comparison.empty:
        return

    regions = comparison.loc[comparison["구분"].eq("축제가 있는 달")].sort_values("월평균입장객", ascending=False)
    chart = px.bar(
        comparison, x="월평균입장객", y="지역", color="구분", orientation="h", barmode="group",
        category_orders={"지역": regions["지역"].tolist(), "구분": ["축제가 있는 달", "축제가 없는 달"]},
        color_discrete_map={"축제가 있는 달": "#1976A3", "축제가 없는 달": "#8598AB"},
        labels={"월평균입장객": "월평균 관광지 입장객(명)", "비교월수": "비교에 사용한 월 수"},
        hover_data={"월평균입장객": ":,.0f", "비교월수": True},
        height=max(300, 100 + 30 * len(regions)),
    )
    chart.update_xaxes(tickformat=",d")

    st.subheader("축제가 있는 달과 축제가 없는 달의 입장객 비교")
    st.caption("DB에 등록된 2026년 축제가 시작되는 달을 2025년의 같은 달에 대입했습니다. "
               "두 막대의 차이에는 계절과 연휴 같은 요인도 포함됩니다.")
    st.plotly_chart(chart)


def show_monthly_admissions(admissions):
    monthly = admissions.groupby(["지역", "연월"]).agg(
        입장객수=("입장객수", "sum"),
        집계지점수=("관광지", "nunique"),
    )
    timeline = pd.date_range(admissions["연월"].min(), admissions["연월"].max(), freq="MS")
    regions = monthly.groupby(level="지역")["입장객수"].sum().nlargest(7).index
    # 집계가 없는 달은 선을 이어 그리지 않습니다.
    line_data = monthly.reindex(pd.MultiIndex.from_product([regions, timeline], names=["지역", "연월"])).reset_index()

    chart = px.line(
        line_data,
        x="연월",
        y="입장객수",
        color="지역",
        markers=True,
        labels={"입장객수": "관광지 입장객 합계(명)", "집계지점수": "집계 관광지 수"},
        hover_data={"연월": "|%Y년 %m월", "입장객수": ":,.0f", "집계지점수": True},
    )
    chart.update_traces(connectgaps=False)
    if timeline[0].year == timeline[-1].year:
        chart.update_xaxes(title_text=f"{timeline[0].year}년", dtick="M1", tickformat="%-m월")
    else:
        chart.update_xaxes(dtick="M1", tickformat="%Y년 %-m월")
    chart.update_yaxes(tickformat=",d")
    st.subheader("월별 관광지 입장객 상위 7개 지역")
    st.caption("선택한 기간의 입장객 합계가 가장 많은 시·군·구를 표시합니다. 여러 관광지에 입장한 사람은 지점마다 집계될 수 있습니다.")
    st.plotly_chart(chart)
    show_festival_admissions(monthly)


def show_site_admissions(admissions, years, months, regions):
    st.caption("선택한 기간에 공표된 관광지별 월간 입장객 수를 합산합니다. 집계월은 수치가 제공된 달의 수입니다.")
    st.markdown(f"[2025년 광주·전남 공식 자료]({SITE_ADMISSIONS_SOURCE}) · "
                "[월별 통계표](https://know.tour.go.kr/stat/visitStatDis/table.do)")
    if admissions.empty:
        return

    selected = admissions.loc[
        admissions["연월"].dt.year.isin(years)
        & admissions["연월"].dt.month.isin(months)
        & admissions["지역"].isin(regions)
    ]
    if selected.empty:
        return

    top_sites = (
        selected.groupby(["지역", "관광지"], as_index=False)
        .agg(입장객수=("입장객수", "sum"), 집계월=("연월", "nunique"))
        .sort_values(["입장객수", "관광지", "지역"], ascending=[False, True, True])
        .head(10)
    )
    top_sites.insert(0, "순위", range(1, len(top_sites) + 1))
    st.dataframe(
        top_sites,
        hide_index=True,
        column_config={"입장객수": st.column_config.NumberColumn("입장객 수 (명)", format="localized")},
    )
    show_monthly_admissions(selected)


# 관광 통계 화면을 구성하고 선택한 조건에 맞춰 분석 결과를 표시합니다.
def statis():
    st.header("전남·광주 관광 통계")
    st.subheader("관광지별 입장객 TOP 10")

    site_admissions = load_site_admissions()
    available_years = sorted(site_admissions["연월"].dt.year.unique(), reverse=True) if not site_admissions.empty else []
    year_col, month_col, region_col = st.columns([1, 2, 2])
    years = year_col.multiselect("연도", available_years, default=available_years)
    months = month_col.multiselect("월", MONTHS, default=MONTHS, format_func=lambda month: f"{month}월")
    regions = region_col.multiselect("시·군·구", sorted(REGIONS), default=sorted(REGIONS))
    show_site_admissions(site_admissions, years, months, regions)


if __name__ == "__main__":
    st.set_page_config(page_title="전남·광주 관광 통계", layout="wide")
    statis()
