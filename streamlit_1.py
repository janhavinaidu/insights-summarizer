"""
Author Insights & Trials Dashboard (Single-file Streamlit App)

Features
- Keyword-driven data pull (e.g., "multiple myeloma", "chronic lymphocytic leukemia").
- Sources: OpenAlex (works/authors/institutions), PubMed (biomedical works), ClinicalTrials.gov (trials, samples, timelines).
- One-click ingestion -> cached locally; dashboard reads from cache (fast iteration).
- Researcher ranking (recent pubs + citations + trial involvement bonus).
- Visualizations (authors, orgs, trials timeline) + explicit citations under each chart.
- CSV downloads for each table.

Quick Start
-----------
1) Create a virtualenv and install deps from requirements below.
2) Run:  streamlit run streamlit_app.py

Requirements (put into requirements.txt)
----------------------------------------
streamlit>=1.36
requests>=2.32
pandas>=2.2
numpy>=1.26
plotly>=5.20
python-dateutil>=2.9
retrying>=1.3.4

Notes
-----
- APIs are public; PubMed (NCBI) asks for user agent and optional email. Add your email in NCBI_EMAIL below.
- By default we fetch the last 5 years. Change DEFAULT_YEARS_BACK if needed.
- ClinicalTrials.gov does not expose cost directly; we surface sponsor/funding fields as a proxy when present.
- All charts and tables display their citations (source URLs) under the component.
"""

import json
import math
import time
from datetime import datetime
from dateutil.relativedelta import relativedelta
from typing import Dict, List, Tuple
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import plotly.express as px
import requests
from retrying import retry
import streamlit as st
import os
import plotly.express as px

DEFAULT_YEARS_BACK = 5
OPENALEX_BASE = "https://api.openalex.org"
PUBMED_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CTGOV_BASE = "https://clinicaltrials.gov/api/v2/studies"
NCBI_EMAIL = "chaurasiasd_1@rknec.edu"  
MAX_OPENALEX_PAGES = 8  
OPENALEX_PER_PAGE = 200

st.set_page_config(
    page_title="Author Insights & Trials Dashboard",
    layout="wide",
)

os.makedirs("data", exist_ok=True)

def save_dataframes(kw, oa_df, pm_df, ct_df, ranked_authors_df, orgs_df):
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    safe_kw = kw.replace(" ", "_")

    oa_df.to_csv(f"data/oa_{safe_kw}_{ts}.csv", index=False)
    pm_df.to_csv(f"data/pubmed_{safe_kw}_{ts}.csv", index=False)
    ct_df.to_csv(f"data/ct_{safe_kw}_{ts}.csv", index=False)
    ranked_authors_df.to_csv(f"data/authors_{safe_kw}_{ts}.csv", index=False)
    orgs_df.to_csv(f"data/orgs_{safe_kw}_{ts}.csv", index=False)

@retry(stop_max_attempt_number=3, wait_fixed=1000)
def _get(url, params=None, headers=None):
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    return r

@st.cache_data(show_spinner=False)
def fetch_openalex_works(keyword: str, year_from: int, year_to: int) -> Tuple[pd.DataFrame, List[str]]:
    """Fetch works from OpenAlex for a keyword and year window.
    Returns a DataFrame of works and a list of source URLs used (citations).
    """
    works = []
    citations = []

    params = {
        "search": keyword,
        "filter": f"publication_year:{year_from}-{year_to},language:en",
        "per_page": OPENALEX_PER_PAGE,
        "page": 1,
        "sort": "publication_year:desc",
        "mailto": "chaurasiasd_1@rknec.edu",
    }
    headers = {
            "User-Agent": "VrukshApp/1.0 (mailto:chaurasiasd_1@rknec.edu)"
        }
    url = f"{OPENALEX_BASE}/works"

    for page in range(1, MAX_OPENALEX_PAGES + 1):
        params["page"] = page
        resp = _get(url, params=params, headers=headers)
        citations.append(resp.url)
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break
        works.extend(results)

        meta = data.get("meta", {})
        if meta.get("page", page) >= meta.get("count", 0) // OPENALEX_PER_PAGE + 1:

            if page * OPENALEX_PER_PAGE >= meta.get("count", 0):
                break
 
    rows = []
    for w in works:
        authorships = w.get("authorships", []) or []
        for a in authorships:
            author = a.get("author", {}) or {}
            insts = a.get("institutions", []) or []
            rows.append({
                "work_id": w.get("id"),
                "doi": (w.get("ids", {}) or {}).get("doi"),
                "title": w.get("title"),
                "pub_year": w.get("publication_year"),
                "cited_by": w.get("cited_by_count", 0),
                "venue": (w.get("host_venue", {}) or {}).get("display_name"),
                "venue_id": (w.get("host_venue", {}) or {}).get("id"),
                "author_id": author.get("id"),
                "author_name": author.get("display_name"),
                "institution_name": ", ".join([i.get("display_name") for i in insts if i.get("display_name")]),
                "institution_country": ", ".join(sorted({(i.get("country_code") or "").upper() for i in insts if i.get("country_code")})),
                "concepts": ", ".join([c.get("display_name") for c in (w.get("concepts") or []) if c.get("display_name")]),
            })
    df = pd.DataFrame(rows)
    df.to_csv("openalex work.csv")
    return df, list(dict.fromkeys(citations))

@st.cache_data(show_spinner=False)
def fetch_pubmed(keyword: str, year_from: int, year_to: int, retmax: int = 500) -> Tuple[pd.DataFrame, List[str]]:
    """Fetch PubMed PMIDs via esearch, then summaries via esummary.
    We only extract limited fields useful for samples text mining later.
    """

    esearch_params = {
        "db": "pubmed",
        "term": f"{keyword} AND ({year_from}:{year_to}[dp])",
        "retmax": retmax,
        "retmode": "json",
        "email": NCBI_EMAIL,
    }
    esearch_url = f"{PUBMED_EUTILS}/esearch.fcgi"
    r1 = _get(esearch_url, params=esearch_params, headers={"User-Agent": f"AuthorInsights/1.0 ({NCBI_EMAIL})"})
    ids = (r1.json().get("esearchresult", {}) or {}).get("idlist", [])
    citations = [r1.url]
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
        r2 = _get(esummary_url, params=params, headers={"User-Agent": f"AuthorInsights/1.0 ({NCBI_EMAIL})"})
        citations.append(r2.url)
        res = (r2.json().get("result", {}) or {})
        for pmid, item in res.items():
            if pmid == "uids":
                continue
            summaries.append({
                "pmid": pmid,
                "title": item.get("title"),
                "pub_year": int((item.get("pubdate") or "0")[:4] or 0) if item.get("pubdate") else None,
                "journal": item.get("fulljournalname"),
                "authors": ", ".join([a.get("name") for a in (item.get("authors") or []) if a.get("name")]),
            })
    df = pd.DataFrame(summaries)
    return df, list(dict.fromkeys(citations))

@st.cache_data(show_spinner=False)
def fetch_clinical_trials(keyword: str, year_from: int, year_to: int, max_rnk: int = 300) -> Tuple[pd.DataFrame, List[str]]:
    """Fetch trials for keyword from ClinicalTrials.gov v2 API, extracting samples and timeline fields."""
    params = {
        "query.term": keyword,
        "pageSize": max_rnk
    }
    r = _get(CTGOV_BASE, params=params)
    citations = [r.url]
    data = r.json()
    studies = data.get("studies", [])
    rows = []
    
    for s in studies:
        protocol = s.get("protocolSection", {})
        ident = protocol.get("identificationModule", {})
        design = protocol.get("designModule", {})
        sponsor = protocol.get("sponsorCollaboratorsModule", {})
        status = protocol.get("statusModule", {})
        conditions = protocol.get("conditionsModule", {})
        interventions = protocol.get("armsInterventionsModule", {})

        rows.append({
            "nct_id": ident.get("nctId"),
            "title": ident.get("briefTitle"),
            "study_type": design.get("studyType"),
            "condition": ", ".join(conditions.get("conditions", []) or []),
            "intervention": ", ".join([i.get("name", "") for i in interventions.get("interventions", [])]) if interventions else None,
            "enrollment": design.get("enrollmentInfo", {}).get("count"),
            "start_date": status.get("startDateStruct", {}).get("date"),
            "primary_completion_date": status.get("primaryCompletionDateStruct", {}).get("date"),
            "completion_date": status.get("completionDateStruct", {}).get("date"),
            "sponsor": sponsor.get("leadSponsor", {}).get("name"),
            "responsible_party": ident.get("organization", {}).get("fullName"),
            "countries": ", ".join([c.get("name", "") for c in sponsor.get("collaborators", [])]) if sponsor.get("collaborators") else None,
            "first_posted": status.get("studyFirstPostDateStruct", {}).get("date"),
            "last_update_posted": status.get("lastUpdatePostDateStruct", {}).get("date"),
        })

    df = pd.DataFrame(rows)

    def year_from_str(x):
        if not x:
            return None
        try:
            return int(str(x)[:4])
        except Exception:
            return None

    df["start_year"] = df["start_date"].apply(year_from_str)
    df = df[(df["start_year"].fillna(0) >= year_from) & (df["start_year"].fillna(9999) <= year_to)]
    
    return df, citations

def build_author_table(openalex_df: pd.DataFrame) -> pd.DataFrame:
    if openalex_df.empty:
        return pd.DataFrame(columns=["author_id", "author_name", "institution_name", "institution_country", "recent_pubs", "total_citations"]) 
    recent_cutoff = openalex_df["pub_year"].max()
    recency_window = max(recent_cutoff - 4, openalex_df["pub_year"].min())

    grp = openalex_df.groupby(["author_id", "author_name", "institution_name", "institution_country"], dropna=False)
    df = grp.agg(
        recent_pubs=("pub_year", lambda s: int((s >= recency_window).sum())),
        total_citations=("cited_by", "sum"),
        venues=("venue", lambda s: ", ".join(sorted(set([v for v in s if v])))),
    ).reset_index()
    df["recent_pubs"].fillna(0, inplace=True)
    df["total_citations"].fillna(0, inplace=True)
    return df


def rank_authors(authors_df: pd.DataFrame, trials_df: pd.DataFrame) -> pd.DataFrame:
    if authors_df.empty:
        return authors_df
    df = authors_df.copy()
   
    def norm(col):
        x = df[col].astype(float).fillna(0)
        if x.max() == 0:
            return x
        return (x - x.min()) / (x.max() - x.min())

    trial_sponsors = set([s for s in (trials_df.get("sponsor") if not trials_df.empty else []) if isinstance(s, str)])
    df["trial_bonus"] = df["institution_name"].apply(lambda x: 1.0 if any((x or "").lower().find(ts.lower()) >= 0 for ts in trial_sponsors) else 0.0)

    score = (
        0.6 * norm("recent_pubs") +
        0.3 * norm("total_citations") +
        0.1 * df["trial_bonus"]
    )
    df["rank_score"] = score
    df = df.sort_values(["rank_score", "recent_pubs", "total_citations"], ascending=False)
    return df


def build_org_table(openalex_df: pd.DataFrame) -> pd.DataFrame:
    if openalex_df.empty:
        return pd.DataFrame(columns=["institution_name", "institution_country", "works", "citations"])
    grp = openalex_df.groupby(["institution_name", "institution_country"], dropna=False)
    df = grp.agg(
        works=("work_id", "nunique"),
        citations=("cited_by", "sum"),
    ).reset_index().sort_values("works", ascending=False)
    return df


def citation_block(urls: List[str]):
    if not urls:
        return
    st.caption("Sources: " + " | ".join([f"{u}" for u in urls]))


def download_button(df: pd.DataFrame, label: str, filename: str):
    if df is None or df.empty:
        return
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename, mime="text/csv")

def plot_author_topics(oa_df, author_name):
   
    topics = []
    for c in oa_df['concepts']:
        if isinstance(c, list):
            for item in c:
                topics.append(item['display_name'])

    topic_df = pd.DataFrame(topics, columns=['topic'])
    topic_counts = topic_df['topic'].value_counts().reset_index()
    topic_counts.columns = ['topic', 'count']

    fig = px.bar(topic_counts.head(10), x="topic", y="count",
                 title=f"Top Topics for {author_name}")
    st.plotly_chart(fig, use_container_width=True)

import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud

def plot_top_coauthors(oa_df):
    coauthor_counts = oa_df['author_name'].value_counts().head(10)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=coauthor_counts.values, y=coauthor_counts.index, palette="viridis")
    plt.title("Top 10 Co-Authors")
    plt.xlabel("Number of Collaborations")
    plt.ylabel("Co-Author")
    plt.tight_layout()
    return plt

def plot_top_institutions(oa_df):
    inst_counts = oa_df['institution_name'].value_counts().head(10)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=inst_counts.values, y=inst_counts.index, palette="magma")
    plt.title("Top 10 Collaborating Institutions")
    plt.xlabel("Number of Publications")
    plt.ylabel("Institution")
    plt.tight_layout()
    return plt

def plot_concept_wordcloud(oa_df):
    all_concepts = oa_df['concepts'].dropna().str.cat(sep=", ")
    concept_list = [c.strip() for c in all_concepts.split(",") if c.strip()]
    freq = Counter(concept_list)

    wordcloud = WordCloud(width=800, height=400, background_color="white",
                          colormap="plasma").generate_from_frequencies(freq)
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Research Concepts Word Cloud")
    plt.tight_layout()
    return plt


st.title("🔬 Author Insights & Clinical Trials (Keyword Explorer)")

with st.sidebar:
    st.subheader("Query Settings")
    keyword = st.text_input("Enter a very specific biomedical keyword", placeholder="e.g., multiple myeloma", value="multiple myeloma")
    years_back = st.slider("Lookback window (years)", min_value=1, max_value=10, value=DEFAULT_YEARS_BACK, help="We will fetch data roughly within this recent window.")
    run_btn = st.button("Fetch / Refresh Data", type="primary")

now = datetime.utcnow()
year_to = now.year
year_from = year_to - years_back + 1

if run_btn:
    st.session_state["last_query"] = {
        "keyword": keyword,
        "year_from": year_from,
        "year_to": year_to,
    }

state = st.session_state.get("last_query")

if not state:
    st.info("Enter a keyword and click **Fetch / Refresh Data** to begin.")
    st.stop()

kw = state["keyword"]
yf = state["year_from"]
yt = state["year_to"]

st.markdown(f"**Current query**: `{kw}` | Years: **{yf}–{yt}**")

with st.spinner("Pulling recent works from OpenAlex…"):
    oa_df, oa_citations = fetch_openalex_works(kw, yf, yt)

with st.spinner("Pulling PubMed summaries…"):
    pm_df, pm_citations = fetch_pubmed(kw, yf, yt)

with st.spinner("Pulling clinical trials…"):
    ct_df, ct_citations = fetch_clinical_trials(kw, yf, yt)


authors_df = build_author_table(oa_df)
ranked_authors_df = rank_authors(authors_df, ct_df)
orgs_df = build_org_table(oa_df)

save_dataframes(kw, oa_df, pm_df, ct_df, ranked_authors_df, orgs_df)


def plot_collaboration_network(oa_df, top_n=15):
    
    edges = []
    for authors in oa_df['author_name']:
        names = [a['author']['display_name'] for a in authors if a.get('author')]
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                edges.append((names[i], names[j]))

    G = nx.Graph()
    G.add_edges_from(edges)

    degrees = dict(G.degree())
    top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:top_n]
    H = G.subgraph(top_nodes)

    plt.figure(figsize=(8,6))
    pos = nx.spring_layout(H, k=0.5)
    nx.draw(H, pos, with_labels=True, node_size=800, node_color="skyblue", font_size=8)
    st.pyplot(plt)


st.header("Overview")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("OpenAlex works (normalized rows)", value=f"{oa_df['work_id'].nunique() if not oa_df.empty else 0}")
with col2:
    st.metric("Unique authors", value=f"{authors_df['author_id'].nunique() if not authors_df.empty else 0}")
with col3:
    st.metric("PubMed records", value=f"{len(pm_df) if not pm_df.empty else 0}")
with col4:
    st.metric("Clinical trials (filtered)", value=f"{len(ct_df) if not ct_df.empty else 0}")

citation_block(list(dict.fromkeys(oa_citations + pm_citations + ct_citations)))



st.header("Top Researchers (ranked)")

if ranked_authors_df.empty:
    st.warning("No authors found in the selected window. Try a different keyword or expand the years.")
else:
    top_n = min(15, len(ranked_authors_df))
    chart_df = ranked_authors_df.head(top_n).sort_values("rank_score", ascending=True)
    fig = px.bar(
        chart_df,
        x="rank_score",
        y="author_name",
        orientation="h",
        hover_data=["recent_pubs", "total_citations", "institution_name"],
        title=f"Top {top_n} researchers for '{kw}'",
    )
    st.plotly_chart(fig, use_container_width=True)
    citation_block(oa_citations)

    st.subheader("Researchers table")
    st.dataframe(ranked_authors_df.reset_index(drop=True), use_container_width=True, height=450)
    download_button(ranked_authors_df, "Download researchers CSV", f"researchers_{kw.replace(' ', '_')}.csv")


st.header("Active Organizations")
if orgs_df.empty:
    st.info("No organizations extracted from OpenAlex authorships.")
else:
    top_orgs = orgs_df.head(20)
    fig2 = px.bar(
        top_orgs.sort_values("works", ascending=True),
        x="works",
        y="institution_name",
        color_discrete_sequence=None,
        title="Top organizations by number of works (OpenAlex)",
    )
    st.plotly_chart(fig2, use_container_width=True)
    citation_block(oa_citations)

    st.subheader("Organizations table")
    st.dataframe(orgs_df, use_container_width=True, height=400)
    download_button(orgs_df, "Download organizations CSV", f"organizations_{kw.replace(' ', '_')}.csv")



st.header("Clinical Trials (samples & timelines)")
if ct_df.empty:
    st.info("No trials found within the selected year window.")
else:

    timeline_df = ct_df.copy()
    def to_date(x):
        try:
            return pd.to_datetime(x)
        except Exception:
            return None
    timeline_df["start"] = timeline_df["start_date"].apply(to_date)
    timeline_df["end"] = timeline_df["completion_date"].apply(to_date)

    timeline_df.loc[timeline_df["end"].isna(), "end"] = timeline_df.loc[timeline_df["end"].isna(), "primary_completion_date"].apply(to_date)

    tplot = timeline_df.dropna(subset=["start"]).copy()
    tplot["title_short"] = tplot["title"].str.slice(0, 60)

    if not tplot.empty:
        fig3 = px.timeline(
            tplot,
            x_start="start",
            x_end="end",
            y="title_short",
            color="study_type",
            hover_data=["nct_id", "enrollment", "countries", "sponsor"],
            title="Trial timelines",
        )
        fig3.update_yaxes(autorange="reversed")
        st.plotly_chart(fig3, use_container_width=True)
        citation_block(ct_citations)

    st.subheader("Trials table")
    st.dataframe(ct_df, use_container_width=True, height=450)
    download_button(ct_df, "Download trials CSV", f"trials_{kw.replace(' ', '_')}.csv")


st.header("PubMed records (lite view)")
if pm_df.empty:
    st.info("No PubMed results fetched for this query.")
else:
    st.dataframe(pm_df.head(300), use_container_width=True, height=400)
    citation_block(pm_citations)
    download_button(pm_df, "Download PubMed CSV", f"pubmed_{kw.replace(' ', '_')}.csv")

st.subheader("Collaboration Insights")

st.write("### Top Co-Authors")
fig1 = plot_top_coauthors(oa_df)
st.pyplot(fig1)

st.write("### Top Institutions")
fig2 = plot_top_institutions(oa_df)
st.pyplot(fig2)

st.write("### Research Topics Word Cloud")
fig3 = plot_concept_wordcloud(oa_df)
st.pyplot(fig3)

st.markdown("""
**Notes & Caveats**
- Researcher ranking is simple in v1: recent publications (60%), citations (30%), and a small bonus (10%) if their institution appears as a trial sponsor.
- PubMed abstracts may mention samples, but full extraction requires NLP on abstracts/full text (future enhancement).
- Costs are not explicitly available; trial sponsors and study types act as rough proxies.
- All charts/tables list their source URLs under them for citation.
""")
