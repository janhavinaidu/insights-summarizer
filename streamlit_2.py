"""
Researcher Insights Dashboard (Standalone Streamlit App)

What you get (enter a researcher's name, e.g. "Ash Alizadeh"):
- Resolve researcher in OpenAlex (pick exact match if multiple).
- Author profile (works count, cited-by, h-index, last known affiliation).
- Publication timeline (count of works/year) + citations trend (OpenAlex).
- Top topics (OpenAlex concepts), top venues, top collaborators (from works).
- PubMed recent papers by the author (lite) + top journals from PubMed.
- Download CSVs of works, collaborators, topics, venues, PubMed hits.
- Every chart/table shows **citations (source URLs)** below it.

Notes:
- PubMed E-Utilities: add your email in NCBI_EMAIL for etiquette.
- By default we consider the last 5 years for “recent” breakdowns.
- Co-authors are derived from OpenAlex works’ authorships (excluding the focal author).
- Clinical trials linkage is NOT included here (only researcher mode as requested).
"""

import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from retrying import retry
from dateutil.relativedelta import relativedelta

DEFAULT_YEARS_BACK = 5
OPENALEX_BASE = "https://api.openalex.org"
PUBMED_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NCBI_EMAIL = "chaurasiasd_1@rknec.edu" 
OPENALEX_PER_PAGE = 200
MAX_OPENALEX_PAGES = 8

st.set_page_config(
    page_title="Researcher Insights",
    layout="wide",
)


@retry(stop_max_attempt_number=3, wait_fixed=1000)
def _get(url, params=None, headers=None):
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    return r

def _user_agent():
    return {"User-Agent": f"ResearcherInsights/1.0 ({NCBI_EMAIL})"}

def citation_block(urls: List[str]):
    if not urls:
        return
    st.caption("Sources: " + " | ".join([u for u in urls]))

def download_button(df: pd.DataFrame, label: str, filename: str):
    if df is None or df.empty:
        return
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename, mime="text/csv")

@st.cache_data(show_spinner=False)
def search_openalex_authors(name: str, max_hits: int = 25) -> Tuple[pd.DataFrame, List[str]]:
    """
    Search OpenAlex for authors by display name (fuzzy).
    Returns DataFrame of candidates and citation URLs used.
    """
    params = {
        "search": name,              
        "per_page": min(max_hits, 50),
        "sort": "cited_by_count:desc",
        "mailto": NCBI_EMAIL
    }
    url = f"{OPENALEX_BASE}/authors"
    r = _get(url, params=params, headers=_user_agent())
    citations = [r.url]
    data = r.json()
    results = data.get("results", []) or []

    rows = []
    for a in results:
        inst = (a.get("last_known_institution") or {})
        rows.append({
            "author_id": a.get("id"),
            "display_name": a.get("display_name"),
            "works_count": a.get("works_count", 0),
            "cited_by_count": a.get("cited_by_count", 0),
            "h_index": a.get("h_index", None),
            "orcid": (a.get("ids") or {}).get("orcid"),
            "last_known_institution": inst.get("display_name"),
            "institution_country_code": inst.get("country_code"),
        })
    return pd.DataFrame(rows), citations

@st.cache_data(show_spinner=False)
def fetch_openalex_author_profile(author_id: str) -> Tuple[Dict, List[str]]:
    """
    Get full author profile from OpenAlex.
    """
    url = f"{OPENALEX_BASE}/authors/{author_id}"
    r = _get(url, headers=_user_agent(), params={"mailto": NCBI_EMAIL})
    citations = [r.url]
    return r.json(), citations

@st.cache_data(show_spinner=False)
def fetch_openalex_author_works(author_id: str, year_from: int = None, year_to: int = None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Fetch works for the author (optionally filter by year range).
    """
    params = {
        "filter": f"author.id:{author_id}",
        "per_page": OPENALEX_PER_PAGE,
        "sort": "publication_year:desc",
        "mailto": NCBI_EMAIL,
        "page": 1
    }
    if year_from and year_to:
        params["filter"] += f",publication_year:{year_from}-{year_to}"

    url = f"{OPENALEX_BASE}/works"
    citations = []
    works = []

    for page in range(1, MAX_OPENALEX_PAGES + 1):
        params["page"] = page
        r = _get(url, params=params, headers=_user_agent())
        citations.append(r.url)
        data = r.json()
        res = data.get("results", []) or []
        if not res:
            break
        works.extend(res)
 
        total = data.get("meta", {}).get("count", 0)
        if page * OPENALEX_PER_PAGE >= total:
            break

    rows = []
    for w in works:
        authorships = w.get("authorships", []) or []

        coauthors = []
        inst_names = []
        inst_cc = []
        for a in authorships:
            auth = a.get("author", {}) or {}
            coauthors.append(auth.get("display_name"))
            for inst in (a.get("institutions") or []):
                if inst.get("display_name"):
                    inst_names.append(inst.get("display_name"))
                if inst.get("country_code"):
                    inst_cc.append(inst.get("country_code"))
        rows.append({
            "work_id": w.get("id"),
            "doi": (w.get("ids", {}) or {}).get("doi"),
            "title": w.get("title"),
            "publication_year": w.get("publication_year"),
            "cited_by_count": w.get("cited_by_count", 0),
            "venue": (w.get("host_venue", {}) or {}).get("display_name"),
            "concepts": ", ".join([c.get("display_name") for c in (w.get("concepts") or []) if c.get("display_name")]),
            "coauthors": ", ".join([c for c in coauthors if c]),
            "institutions": ", ".join(sorted(set([n for n in inst_names if n]))),
            "institution_countries": ", ".join(sorted(set([c for c in inst_cc if c]))),
        })

    return pd.DataFrame(rows), list(dict.fromkeys(citations))

@st.cache_data(show_spinner=False)
def fetch_pubmed_by_author(name: str, recent_years: int = DEFAULT_YEARS_BACK, retmax: int = 300) -> Tuple[pd.DataFrame, List[str]]:
    """
    Fetch PubMed items for a given author name (Full Author field).
    We use ESearch -> ESummary for a lite table.
    """
    now = datetime.utcnow().year
    year_from = now - recent_years + 1

    esearch_params = {
        "db": "pubmed",
        "term": f"\"{name}\"[Author] AND ({year_from}:{now}[dp])",
        "retmax": retmax,
        "retmode": "json",
        "email": NCBI_EMAIL,
    }
    esearch_url = f"{PUBMED_EUTILS}/esearch.fcgi"
    r1 = _get(esearch_url, params=esearch_params, headers=_user_agent())
    citations = [r1.url]
    ids = (r1.json().get("esearchresult", {}) or {}).get("idlist", [])
    if not ids:
        return pd.DataFrame(), citations

    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    summaries = []
    esummary_url = f"{PUBMED_EUTILS}/esummary.fcgi"
    for batch in chunks(ids, 200):
        params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "json",
            "email": NCBI_EMAIL,
        }
        r2 = _get(esummary_url, params=params, headers=_user_agent())
        citations.append(r2.url)
        res = (r2.json().get("result", {}) or {})
        for pmid, item in res.items():
            if pmid == "uids":
                continue
            year = None
            if item.get("pubdate"):
                try:
                    year = int(str(item["pubdate"])[:4])
                except Exception:
                    year = None
            summaries.append({
                "pmid": pmid,
                "title": item.get("title"),
                "pub_year": year,
                "journal": item.get("fulljournalname"),
                "authors": ", ".join([a.get("name") for a in (item.get("authors") or []) if a.get("name")]),
            })
    return pd.DataFrame(summaries), list(dict.fromkeys(citations))

def build_yearly_trend(works_df: pd.DataFrame) -> pd.DataFrame:
    if works_df.empty:
        return pd.DataFrame(columns=["publication_year", "works", "citations"])
    g = works_df.groupby("publication_year").agg(
        works=("work_id", "count"),
        citations=("cited_by_count", "sum")
    ).reset_index().sort_values("publication_year")
    return g

def explode_counts(series_with_comma_str, top_k=10) -> pd.DataFrame:
    if series_with_comma_str is None or series_with_comma_str.empty:
        return pd.DataFrame(columns=["item", "count"])

    exploded = (
        series_with_comma_str.dropna()
        .apply(lambda x: x.split(",") if isinstance(x, str) else [])
        .explode()
        .str.strip()
    )

    vc = exploded.value_counts().head(top_k).reset_index()
    vc.columns = ["item", "count"]
    return vc

st.title("👩‍🔬 Researcher Insights (OpenAlex + PubMed)")
st.caption("Enter a researcher’s full/partial name. We’ll resolve candidates from OpenAlex and then pull detailed insights.")

with st.sidebar:
    st.subheader("Search Settings")
    researcher_name = st.text_input("Researcher name", value="Ash Alizadeh", placeholder="e.g., Siddhartha Mukherjee")
    years_back = st.slider("Lookback (years)", 1, 10, DEFAULT_YEARS_BACK)
    run_btn = st.button("Search Researcher", type="primary")

if not run_btn:
    st.info("Enter a name and click **Search Researcher** to begin.")
    st.stop()

with st.spinner("Searching OpenAlex for researcher candidates…"):
    candidates_df, search_citations = search_openalex_authors(researcher_name)

if candidates_df.empty:
    st.warning("No matching researchers found on OpenAlex. Try a different spelling or full name.")
    citation_block(search_citations)
    st.stop()

st.subheader("Select Researcher")
st.dataframe(candidates_df, use_container_width=True, height=260)
download_button(candidates_df, "Download candidates CSV", "openalex_author_candidates.csv")
citation_block(search_citations)

labels = [f"{row.display_name}  | h={row.h_index} | cited_by={row.cited_by_count} | {row.last_known_institution or '—'}"
          for _, row in candidates_df.iterrows()]
choice = st.selectbox("Pick a researcher", options=labels, index=0)
picked = candidates_df.iloc[labels.index(choice)]
author_id = picked["author_id"]

now = datetime.utcnow().year
year_from = now - years_back + 1
year_to = now

colA, colB = st.columns([2, 3])

with st.spinner("Fetching OpenAlex author profile…"):
    profile, profile_citations = fetch_openalex_author_profile(author_id)

with st.spinner("Fetching OpenAlex works…"):
    works_df, works_citations = fetch_openalex_author_works(author_id, year_from=year_from, year_to=year_to)

with st.spinner("Fetching PubMed (author)…"):
    pm_df, pm_citations = fetch_pubmed_by_author(picked["display_name"], recent_years=years_back)

with colA:
    st.header("Overview")
    last_inst = (profile.get("last_known_institution") or {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Works (all-time)", f"{profile.get('works_count', 0)}")
    col2.metric("Cited by (all-time)", f"{profile.get('cited_by_count', 0)}")
    col3.metric("h-index", f"{profile.get('h_index', '—')}")
    st.write(f"**Current/Affiliation:** {last_inst.get('display_name') or '—'} "
             f"({(last_inst.get('country_code') or '').upper()})")
    st.write(f"**ORCID:** {((profile.get('ids') or {}).get('orcid')) or '—'}")
    citation_block(profile_citations)

with colB:
    st.header("Activity (recent window)")
    tr = build_yearly_trend(works_df)
    if tr.empty:
        st.info("No recent OpenAlex works in the selected window.")
    else:
        fig = px.line(tr, x="publication_year", y=["works", "citations"], markers=True,
                      title=f"Publications & Citations ({year_from}–{year_to})")
        st.plotly_chart(fig, use_container_width=True)
        citation_block(works_citations)

st.subheader("Citations vs Publications Timeline")
if not works_df.empty:
    fig_bubble = px.scatter(
        works_df,
        x="publication_year",
        y="cited_by_count",
        size="cited_by_count",
        hover_data=["title", "venue"],
        title="Publications Over Time (bubble size = citations)"
    )
    st.plotly_chart(fig_bubble, use_container_width=True)
    citation_block(works_citations)


st.subheader("Citations Distribution")
if not works_df.empty:
    fig_cite_hist = px.histogram(
        works_df,
        x="cited_by_count",
        nbins=30,
        title="Distribution of Citations per Work",
        labels={"cited_by_count": "Citations"}
    )
    st.plotly_chart(fig_cite_hist, use_container_width=True)
    citation_block(works_citations)

st.header("Where & What they publish")
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Top Topics (OpenAlex concepts)")
    top_topics = explode_counts(works_df["concepts"], top_k=15)
    if top_topics.empty:
        st.info("No concept metadata available.")
    else:
        

        fig_topics = px.bar(
        top_topics.sort_values(by="count", ascending=True),  # ✅ use by=
        x="count",
        y="item",
        orientation="h",
        title=f"Top Topics for {researcher_name}"
        )



        st.plotly_chart(fig_topics, use_container_width=True)
        citation_block(works_citations)

with c2:
    st.subheader("Top Venues")
    top_venues = works_df["venue"].value_counts().reset_index()
    top_venues.columns = ["venue", "count"]
    if top_venues.empty:
        st.info("No venue data available.")
    else:
        fig_venues = px.bar(top_venues.head(12).sort_values("count", ascending=True),
                            x="count", y="venue", orientation="h",
                            title="Top venues")
        st.plotly_chart(fig_venues, use_container_width=True)
        citation_block(works_citations)

with c3:
    st.subheader("Top Collaborators (co-authors)")
    top_collabs = explode_counts(works_df["coauthors"], top_k=15)

    top_collabs = top_collabs[top_collabs["item"].str.lower() != picked["display_name"].lower()]
    if top_collabs.empty:
        st.info("No collaborator data found.")
    else:
        fig_c = px.bar(top_collabs.sort_values("count", ascending=True),
                       x="count", y="item", orientation="h",
                       title="Most frequent co-authors")
        st.plotly_chart(fig_c, use_container_width=True)
        citation_block(works_citations)

import networkx as nx



st.subheader("Co-author Network")

if not works_df.empty:

    max_coauthors = st.slider("Max co-authors to display", 5, 50, 15)

    from collections import Counter
    all_coauthors = []
    for _, row in works_df.iterrows():
        coauthors = [c.strip() for c in (row["coauthors"] or "").split(",") if c.strip()]
        for ca in coauthors:
            if ca.lower() != picked["display_name"].lower():
                all_coauthors.append(ca)

    top_coauthors = [c for c, _ in Counter(all_coauthors).most_common(max_coauthors)]

    edges = []
    for _, row in works_df.iterrows():
        coauthors = [c.strip() for c in (row["coauthors"] or "").split(",") if c.strip()]
        for ca in coauthors:
            if ca in top_coauthors and ca.lower() != picked["display_name"].lower():
                edges.append((picked["display_name"], ca))

    G = nx.Graph()
    G.add_edges_from(edges)
    
    pos = nx.spring_layout(G, k=0.5, seed=42)
    edge_x, edge_y, node_x, node_y, node_text = [], [], [], [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x); node_y.append(y); node_text.append(node)

    fig_net = px.scatter(
        x=node_x, y=node_y, text=node_text, 
        title=f"Co-author Network (Top {max_coauthors})"
    )
    fig_net.add_scatter(
        x=edge_x, y=edge_y, mode="lines", 
        line=dict(width=0.5, color="gray"), showlegend=False
    )

    st.plotly_chart(fig_net, use_container_width=True)
    citation_block(works_citations)

st.header("Detailed Tables")

st.subheader("OpenAlex works (recent window)")
if works_df.empty:
    st.info("No recent works to show.")
else:
    st.dataframe(works_df, use_container_width=True, height=420)
    download_button(works_df, "Download works CSV", f"works_{picked['display_name'].replace(' ', '_')}.csv")
    citation_block(works_citations)

st.subheader("PubMed (recent items by author)")
if pm_df.empty:
    st.info("No recent PubMed items for this author (or author string not matched).")
else:
    st.dataframe(pm_df, use_container_width=True, height=360)
    download_button(pm_df, "Download PubMed CSV", f"pubmed_{picked['display_name'].replace(' ', '_')}.csv")
    citation_block(pm_citations)

st.subheader("Top Journals (PubMed)")
if not pm_df.empty:
    top_journals = pm_df["journal"].value_counts().head(12).reset_index()
    top_journals.columns = ["journal", "count"]
    fig_journals = px.bar(
        top_journals.sort_values("count", ascending=True),
        x="count", y="journal", orientation="h",
        title="Most Frequent PubMed Journals"
    )
    st.plotly_chart(fig_journals, use_container_width=True)
    citation_block(pm_citations)

st.header("Extra Insights")
left, right = st.columns(2)

with left:
    counts_by_year = profile.get("counts_by_year") or []
    first_year = None
    if counts_by_year:

        years = [int(x.get("year")) for x in counts_by_year if x.get("year") is not None]
        if years:
            first_year = int(np.min(years))
    if first_year:
        st.metric("Active since", f"{first_year}")
    else:

        if not works_df.empty and works_df["publication_year"].notna().any():
            st.metric("Active (min year found)", int(works_df["publication_year"].min()))
        else:
            st.metric("Active since", "—")

with right:
    if not works_df.empty:
        last_year = int(works_df["publication_year"].max())
        st.metric("Most recent publication", f"{last_year}")
    else:
        st.metric("Most recent publication", "—")

from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.subheader("Word Cloud of Titles")
if not works_df.empty:
    text = " ".join(works_df["title"].dropna().tolist())
    wc = WordCloud(width=1000, height=500, background_color="white").generate(text)
    fig_wc, ax = plt.subplots(figsize=(10,5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig_wc)


st.markdown("""
**Notes**
- OpenAlex is used for author identity, works, concepts, venues, and co-authors.
- PubMed is used for a quick check of recent items by the same author name.
- Collaborator/venue/topic counts reflect the selected recent window.
""")

