# streamlit_app.py
# ---------------------------------------------------------
# Research Trend Explorer — OpenAlex + Google Trends
# Extended: now includes a controlled "fetch all publications" function
# that retrieves rich metadata (id, title, abstract, authors, doi, citations)
# and provides previews + download (CSV/Excel). Does NOT include any RAG
# functionality — only data export for later use.
# ---------------------------------------------------------

import os
import time
import math
import json
import re
import io
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

import requests
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

pd.set_option('future.no_silent_downcasting', True)

# Optional: Google Trends (pytrends)
try:
    from pytrends.request import TrendReq
    PYTRENDS_AVAILABLE = True
except Exception:
    PYTRENDS_AVAILABLE = False

st.set_page_config(
    page_title="Research Trend Explorer — OpenAlex + Google Trends",
    page_icon="📈",
    layout="wide",
)

# ---------------------------
# Helper & API utilities
# ---------------------------
OPENALEX_BASE = "https://api.openalex.org"
DEFAULT_PER_PAGE = 200  # max for OpenAlex

@st.cache_data(show_spinner=False)
def openalex_group_by(
    search_term: str,
    group_by: str,
    extra_filter: Optional[str] = None,
    sample: Optional[int] = None,
    per_page: int = DEFAULT_PER_PAGE,
) -> pd.DataFrame:
    """Hit OpenAlex /works with search + group_by.*
    Returns a tidy DataFrame with columns: key, key_display_name, count, pct (optional).

    Docs: https://docs.openalex.org/how-to-use-the-api/get-groups-of-entities
    """
    params = {
        "search": search_term,
        "group_by": group_by,
        "per-page": per_page,
    }
    if extra_filter:
        params["filter"] = extra_filter
    if sample:
        params["sample"] = sample

    headers = {'User-Agent': 'Research Dashboard (janhavinaidu123@gmail.com)'}
    try:
        # Throttling to prevent 403 errors
        time.sleep(1)
        r = requests.get(f"{OPENALEX_BASE}/works", params=params, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to OpenAlex API: {e}")
        return pd.DataFrame()

    groups = data.get("group_by", []) or data.get("results", [])

    df = pd.DataFrame(groups)
    if df.empty:
        return df
    # normalize column names from OpenAlex group_by result shape
    if "key_display_name" not in df.columns and "key_display_name" in data:
        pass  # keep as-is
    # Ensure dtypes
    for col in ["count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # compute percentage column when meta.count is available
    meta_count = None
    try:
        meta_count = data.get("meta", {}).get("count")
    except Exception:
        meta_count = None
    if meta_count:
        df["pct_of_query"] = df["count"] / meta_count * 100
    return df

@st.cache_data(show_spinner=False)
def openalex_total_count(search_term: str, extra_filter: Optional[str] = None) -> int:
    """Quickly get total works count for a search term (without grouping)."""
    params = {"search": search_term, "per-page": 1}
    if extra_filter:
        params["filter"] = extra_filter
    headers = {'User-Agent': 'Research Dashboard (janhavinaidu123@gmail.com)'}
    try:
        # Throttling to prevent 403 errors
        time.sleep(1)
        r = requests.get(f"{OPENALEX_BASE}/works", params=params, headers=headers, timeout=60)
        r.raise_for_status()
        return int(r.json().get("meta", {}).get("count", 0))
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to OpenAlex API: {e}")
        return 0

@st.cache_data(show_spinner=False)
def openalex_time_series(search_term: str, start_year: int = 1900, end_year: Optional[int] = None) -> pd.DataFrame:
    """Count works per publication_year using group_by=publication_year."""
    if end_year is None:
        end_year = date.today().year
    df = openalex_group_by(search_term, group_by="publication_year")
    if df.empty:
        return df
    # Some responses may include null/None publication years; drop them
    df = df.dropna(subset=["key"])  # key holds the year
    df = df.rename(columns={"key": "year"})
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)]
    df = df.sort_values("year").reset_index(drop=True)
    return df[["year", "count"]]

@st.cache_data(show_spinner=False)
def openalex_top(group_field: str, search_term: str, top_n: int = 25) -> pd.DataFrame:
    """Generic helper to fetch top-N groups for a field.
    e.g., group_field='host_venue.display_name' or 'authorships.institutions.id'
    """
    df = openalex_group_by(search_term, group_by=group_field)
    if df.empty:
        return df
    # normalize names
    display_col = "key_display_name" if "key_display_name" in df.columns else "key"
    if display_col not in df.columns:
        return pd.DataFrame()
    df = df[[display_col, "count"]].rename(columns={display_col: "name"})
    return df.sort_values("count", ascending=False).head(top_n).reset_index(drop=True)

def aggregate_institutions(works: list, top_n: int = 15) -> pd.DataFrame:
    insts = []
    for w in works:
        authors = w.get("authorships", [])
        for a in authors:
            for i in a.get("institutions", []):
                insts.append(i.get("display_name", "Unknown"))
    df = pd.Series(insts).value_counts().head(top_n).reset_index()
    df.columns = ["Institution", "Count"]
    return df

# ---------------------------
# Scientific Share of Voice (SoV)
# ---------------------------
@st.cache_data(show_spinner=False)
def scientific_share_of_voice(
    topic_term: str,
    reference_term: str,
    start_year: int = 1990,
    end_year: Optional[int] = None,
) -> pd.DataFrame:
    topic_ts = openalex_time_series(topic_term, start_year=start_year, end_year=end_year)
    ref_ts = openalex_time_series(reference_term, start_year=start_year, end_year=end_year)
    if topic_ts.empty or ref_ts.empty:
        return pd.DataFrame()
    df = pd.merge(topic_ts, ref_ts, on="year", how="inner", suffixes=("_topic", "_ref"))
    df["sov"] = np.where(df["count_ref"] > 0, df["count_topic"] / df["count_ref"] * 100.0, np.nan)
    return df

# ---------------------------
# Google Trends helpers
# ---------------------------
@st.cache_data(show_spinner=False)
def google_trends_iot(term: str, geo: str = "", timeframe: str = "2004-01-01 {}".format(date.today().strftime("%Y-%m-%d"))):
    """Interest over time for a term. Values are 0-100 (normalized).
    Returns DataFrame with columns: date, interest
    """
    if not PYTRENDS_AVAILABLE:
        return pd.DataFrame()
    try:
        pytrends = TrendReq(hl="en-US", tz=0)
        pytrends.build_payload([term], timeframe=timeframe, geo=geo)
        df = pytrends.interest_over_time()
    except Exception as e:
        st.error(f"Error fetching Google Trends data: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()
    df = df.reset_index().rename(columns={term: "interest"})
    # Drop partial row if present
    if "isPartial" in df.columns:
        df = df[~df["isPartial"]].drop(columns=["isPartial"], errors="ignore")
    return df[["date", "interest"]]

# ---------------------------
# Fetch full publications with metadata
# ---------------------------
@st.cache_data(show_spinner=False)
def fetch_publications(
    search_term: str,
    per_page: int = 200,
    max_pages: int = 5
) -> pd.DataFrame:
    """
    Fetch publications from OpenAlex with abstracts, IDs, authors, etc.
    Warning: OpenAlex has pagination. This function fetches up to `max_pages`*`per_page` results.
    """
    all_results = []
    headers = {"User-Agent": "Research Dashboard (janhavinaidu123@gmail.com)"}

    # OpenAlex cursor-based pagination. Start cursor = "*"
    cursor = "*"
    for _ in range(max_pages):
        params = {
            "search": search_term,
            "per-page": per_page,
            "cursor": cursor,
        }
        try:
            time.sleep(1)  # avoid throttling
            r = requests.get(f"{OPENALEX_BASE}/works", params=params, headers=headers, timeout=60)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"Error fetching publications: {e}")
            break

        results = data.get("results", [])
        if not results:
            break
        all_results.extend(results)

        # pagination
        meta = data.get("meta", {})
        cursor = meta.get("next_cursor")
        if not cursor:
            break

    # Convert results to DataFrame
    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame([
        {
            "id": w.get("id"),
            "title": w.get("title"),
            "year": w.get("publication_year"),
            "abstract_index": w.get("abstract_inverted_index"),
            "authors": ", ".join([a.get("author", {}).get("display_name", "") for a in w.get("authorships", [])]),
            "venue": w.get("host_venue", {}).get("display_name"),
            "citations": w.get("cited_by_count", 0),
            "doi": w.get("doi"),
            "type": w.get("type"),
            "open_access": w.get("open_access", {}).get("is_oa") if isinstance(w.get("open_access"), dict) else None,
            "url": w.get("id")
        }
        for w in all_results
    ])

    # Convert abstract_inverted_index to plain text
    def decode_abstract(inv_index):
        if not inv_index:
            return None
        try:
            # OpenAlex stores abstract words as: {"word": [pos1, pos2, ...], ...}
            # We need to reconstruct by positions
            positions = []
            for word, poses in inv_index.items():
                for p in poses:
                    positions.append((p, word))
            positions.sort(key=lambda x: x[0])
            return " ".join([w for _, w in positions])
        except Exception:
            return None

    df["abstract"] = df["abstract_index"].apply(decode_abstract)
    df = df.drop(columns=["abstract_index"])

    return df

# ---------------------------
# UI — Sidebar
# ---------------------------
st.sidebar.header("⚙️ Controls")
search_term = st.sidebar.text_input("Topic keyword", value="leukemia", help="Plain-text search term sent to OpenAlex and Google Trends.")
parent_ref = st.sidebar.text_input("Reference term for SoV", value="cancer", help="Reference area against which to compute scientific share of voice.")
start_year = st.sidebar.number_input("Start year", min_value=1900, max_value=2100, value=1990, step=1)
end_year = st.sidebar.number_input("End year", min_value=1900, max_value=2100, value=date.today().year, step=1)
geo = st.sidebar.text_input("Google Trends region code (optional)", value="", help="e.g., 'IN' for India. Leave blank for worldwide.")

st.sidebar.markdown("---")
st.sidebar.caption("Data: OpenAlex (publications), Google Trends (search interest)")

# New controls for full-publication fetch (user controls amount)
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Fetch options")
per_page_input = st.sidebar.number_input("Results per page (OpenAlex)", min_value=1, max_value=200, value=200, step=1)
max_pages_input = st.sidebar.number_input("Max pages to fetch", min_value=1, max_value=50, value=5, step=1)

# ---------------------------
# Header
# ---------------------------
st.title("📚 Research Trend Explorer: Publications & Search Interest")
st.caption("Powered by OpenAlex + Google Trends. Enter any topic keyword (e.g., 'leukemia').")

# ---------------------------
# KPI Cards
# ---------------------------
col1, col2, col3 = st.columns(3)
with col1:
    with st.spinner("Counting publications (OpenAlex)..."):
        total_works = openalex_total_count(search_term)
        total_works = int(total_works) if total_works is not None else 0
    st.metric("Total publications (all years)", f"{total_works:,}")
with col2:
    with st.spinner("Fetching publications by year..."):
        yearly = openalex_time_series(search_term, start_year=start_year, end_year=end_year)
    latest_year = int(yearly["year"].max()) if not yearly.empty else None
    latest_count = int(yearly.loc[yearly["year"] == latest_year, "count"].sum()) if latest_year and latest_year in yearly['year'].values else 0
    st.metric(f"Publications in {latest_year if latest_year else '—'}", f"{latest_count:,}")
with col3:
    sov_df = scientific_share_of_voice(search_term, parent_ref, start_year=start_year, end_year=end_year)
    latest_sov = (
        float(sov_df.loc[sov_df["year"] == sov_df["year"].max(), "sov"].values[0])
        if not sov_df.empty and not sov_df.loc[sov_df["year"] == sov_df["year"].max()].empty else np.nan
    )
    st.metric("Scientific Share of Voice (latest %)", f"{latest_sov:.2f}%" if not math.isnan(latest_sov) else "—")

# ---------------------------
# Publications over time (OpenAlex)
# ---------------------------
st.subheader("📈 Publications per year (OpenAlex)")
if yearly.empty:
    st.warning("No results from OpenAlex for this term. Try a broader or different keyword.")
else:
    chart = (
        alt.Chart(yearly)
        .mark_area(opacity=0.3)
        .encode(x=alt.X("year:O", title="Year"), y=alt.Y("count:Q", title="Publications"), tooltip=["year", "count"])
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)

    peak_row = yearly.sort_values("count", ascending=False).iloc[0]
    st.info(f"Most published year for '{search_term}': **{int(peak_row['year'])}** with **{int(peak_row['count']):,}** works.")

# ---------------------------
# Open access & types
# ---------------------------
st.subheader("🔍 Open access & document types")
colA, colB = st.columns(2)
with colA:
    st.markdown("**Open Access Status**")
    oa = openalex_group_by(search_term, group_by="oa_status")
    if oa.empty or 'key' not in oa.columns:
        st.write("—")
    else:
        oa = oa.rename(columns={"key": "OA status"})
        pie = alt.Chart(oa).mark_arc().encode(theta="count:Q", color="OA status:N", tooltip=["OA status", "count"])
        st.altair_chart(pie, use_container_width=True)
with colB:
    st.markdown("**Document Types**")
    types = openalex_group_by(search_term, group_by="type")
    if types.empty or 'key' not in types.columns:
        st.write("—")
    else:
        types = types.rename(columns={"key": "Type"}).sort_values("count", ascending=False)
        bar = alt.Chart(types).mark_bar().encode(x="count:Q", y=alt.Y("Type:N", sort="-x"), tooltip=["Type", "count"])
        st.altair_chart(bar, use_container_width=True)


# ---------------------------
# Scientific Share of Voice vs reference field
# ---------------------------
st.subheader("📣 Scientific Share of Voice vs reference field")
if sov_df.empty:
    st.write("Insufficient data to compute SoV.")
else:
    line = (
        alt.Chart(sov_df)
        .mark_line(point=True)
        .encode(x=alt.X("year:O", title="Year"), y=alt.Y("sov:Q", title="SoV (%)"), tooltip=["year", alt.Tooltip("sov:Q", format=".2f")])
        .properties(height=260)
    )
    st.altair_chart(line, use_container_width=True)
    last = sov_df.sort_values("year").iloc[-1]
    st.caption(f"Latest SoV for '{search_term}' vs '{parent_ref}': {last['sov']:.2f}% in {int(last['year'])}.")

# ---------------------------
# Google Trends: interest over time (normalized 0-100)
# ---------------------------
st.subheader("🌍 Google Trends: Interest over time (public search)")
if not PYTRENDS_AVAILABLE:
    st.warning("`pytrends` is not installed. Run `pip install pytrends` to enable Google Trends charts.")
else:
    with st.spinner("Fetching Google Trends..."):
        trends = google_trends_iot(search_term, geo=geo)
    if trends.empty:
        st.write("No Google Trends data available for this query.")
    else:
        trends["year"] = trends["date"].dt.year
        # yearly max to identify the most trending year
        yearly_trend = trends.groupby("year", as_index=False)["interest"].mean()
        tchart = (
            alt.Chart(yearly_trend)
            .mark_line(point=True)
            .encode(x=alt.X("year:O", title="Year"), y=alt.Y("interest:Q", title="Relative Interest"), tooltip=["year", "interest"])
            .properties(height=260)
        )
        st.altair_chart(tchart, use_container_width=True)
        top_trend = yearly_trend.sort_values("interest", ascending=False).iloc[0]
        st.info(f"Most trending (search) year for '{search_term}': **{int(top_trend['year'])}** (index **{int(top_trend['interest'])}** out of 100).")

# ---------------------------
# Top Papers on Leukemia
# ---------------------------
st.subheader("🏆 Key Papers on Leukemia")

# Hard-code leukemia for this special section
search_url = f"{OPENALEX_BASE}/works"
params = {"search": "leukemia", "per-page": 200}
headers = {"User-Agent": "Research Dashboard (janhavinaidu123@gmail.com)"}

try:
    r = requests.get(search_url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    data = r.json()
    works = data.get("results", [])
except Exception as e:
    st.error(f"Error fetching leukemia papers: {e}")
    works = []

if works:
    # Convert to DataFrame
    papers = pd.DataFrame([
        {
            "title": w.get("title", "Untitled"),
            "year": w.get("publication_year"),
            "citations": w.get("cited_by_count", 0),
            "venue": w.get("host_venue", {}).get("display_name", "Unknown"),
            "url": w.get("id")
        }
        for w in works
    ])
    

    # ---- 1. Top 5 Most Cited ----
    st.markdown("### 🔥 Top 5 Most Cited")
    top_cited = papers.sort_values(by="citations", ascending=False).head(5)
    for _, row in top_cited.iterrows():
        st.markdown(f"- 🔗 [{row['title']}]({row['url']})  "
                    f"(📅 {row['year']}, Citations: {row['citations']}, Journal: {row['venue']})")

    # ---- 2. Top 5 Recent ----
    st.markdown("### 🆕 Top 5 Recent")
    top_recent = papers.sort_values(by="year", ascending=False).head(5)
    for _, row in top_recent.iterrows():
        st.markdown(f"- 🔗 [{row['title']}]({row['url']})  "
                    f"(📅 {row['year']}, Citations: {row['citations']}, Journal: {row['venue']})")

    # ---- 3. Top 5 Trending (last 5 years) ----
    st.markdown("### 📈 Top 5 Trending (last 5 years)")
    current_year = datetime.now().year
    trending = papers[papers["year"] >= current_year - 5]
    top_trending = trending.sort_values(by="citations", ascending=False).head(5)
    for _, row in top_trending.iterrows():
        st.markdown(f"- 🔗 [{row['title']}]({row['url']})  "
                    f"(📅 {row['year']}, Citations: {row['citations']}, Journal: {row['venue']})")

    # ---- 4. Download Option ----
    st.markdown("### 📥 Download Leukemia Papers Data")
    csv = papers.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "leukemia_papers.csv", "text/csv")

    excel_file = "leukemia_papers.xlsx"
    papers.to_excel(excel_file, index=False)
    with open(excel_file, "rb") as f:
        st.download_button("Download Excel", f, "leukemia_papers.xlsx")

else:
    st.warning("No leukemia papers found in OpenAlex.")

# ---------------------------
# Top Institutions
# ---------------------------
st.subheader("🏫 Top Institutions Publishing on this Topic")
inst_df = aggregate_institutions(works)

if inst_df.empty:
    st.write("No institution data available.")
else:
    st.dataframe(inst_df)
    chart_insts = alt.Chart(inst_df).mark_bar().encode(
        x="Count:Q",
        y=alt.Y("Institution:N", sort="-x"),
        tooltip=["Institution", "Count"]
    )
    st.altair_chart(chart_insts, use_container_width=True)

# ---------------------------
# Full Publications Fetch UI
# ---------------------------
st.subheader("📄 Fetch All Publications with Metadata")

with st.expander("How this works", expanded=False):
    st.write(
        "This tool will fetch up to `per_page * max_pages` results from OpenAlex for the current topic. "
        "It returns rich metadata including title, abstract (if available), authors, DOI, citations and URL. "
        "Use the sidebar controls to change `per_page` and `max_pages`. Fetching many pages may take time and hit API limits — use judiciously."
    )

fetch_btn = st.button("Fetch publications with metadata")

if fetch_btn:
    with st.spinner("Fetching detailed publications from OpenAlex..."):
        pub_df = fetch_publications(search_term, per_page=int(per_page_input), max_pages=int(max_pages_input))

    if pub_df.empty:
        st.warning("No publications found or an error occurred during fetch.")
    else:
        st.success(f"Fetched {len(pub_df)} publications for '{search_term}'")
        st.dataframe(pub_df.head(20))

        # CSV download
        csv_bytes = pub_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV (All Publications)", csv_bytes, f"{search_term}_publications.csv", "text/csv")

        # Excel download via BytesIO (avoid leaving files on disk)
        towrite = io.BytesIO()
        with pd.ExcelWriter(towrite, engine="xlsxwriter") as writer:
            pub_df.to_excel(writer, index=False, sheet_name="publications")
            
        towrite.seek(0)
        st.download_button("📥 Download Excel (All Publications)", towrite, f"{search_term}_publications.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---------------------------
# Notes & methodology
# ---------------------------
with st.expander("ℹ️ Methodology & caveats"):
    st.markdown(
        f"""
- **Publications** are retrieved from **OpenAlex** using full-text `search="{search_term}"` and `group_by` facets (publication year, open access status, type, venues, institutions, authors). For higher precision you can replace plaintext search with a specific **Topic** or **Concept** filter when you know the OpenAlex ID (e.g., `filter=topics.id:Txxxxx` or `filter=concepts.id:Cxxxx`).
- **Scientific Share of Voice (SoV)** here is defined as the percentage of '{search_term}' publications out of all publications matching the reference field ('{parent_ref}') **per year**, then plotted over time.
- **Google Trends** values are on a **0–100 index**, normalized by Google. They represent **relative** interest, not absolute search counts, and are not directly comparable to publication counts.
- Some groupings may exclude unknown/missing values by default, following OpenAlex behavior.
- OpenAlex endpoints have generous rate limits but be mindful; this app caches responses. Use the sidebar controls to limit how much you fetch.
        """
    )

st.success("Done. Try other topics (e.g., 'breast cancer', 'immunotherapy', 'CRISPR') or change the SoV reference (e.g., 'hematology').")

# ---------------------------
# Quick how-to (shown once)
# ---------------------------
if "_first_run" not in st.session_state:
    st.session_state._first_run = True
    st.toast("Tip: install dependencies — pip install streamlit requests altair pandas numpy pytrends", icon="✅")
