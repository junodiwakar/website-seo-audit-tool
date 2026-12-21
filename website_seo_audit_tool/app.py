import re
import io
import time
import hashlib
from urllib.parse import urlparse, urljoin
from collections import defaultdict

import requests
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from lxml import etree
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SEO Duplicate & Cannibalization Auditor", page_icon="🔎", layout="wide")

DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SEOAuditBot/1.0; +https://example.com/bot)"}
TIMEOUT = 18
MAX_PARAGRAPH_CHARS = 1200

def clean_text(value):
    return re.sub(r"\s+", " ", value or "").strip()

def normalized(value):
    return re.sub(r"[^a-z0-9]+", " ", clean_text(value).lower()).strip()

def fetch_url(url):
    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return response

def parse_sitemap(sitemap_url, max_urls=500):
    """Read sitemap indexes and URL sets; return unique page URLs."""
    found, seen_sitemaps = [], set()
    def read_one(loc):
        if loc in seen_sitemaps or len(found) >= max_urls:
            return
        seen_sitemaps.add(loc)
        try:
            resp = fetch_url(loc)
            root = etree.fromstring(resp.content)
            ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            tag = etree.QName(root).localname.lower()
            if tag == "sitemapindex":
                for node in root.xpath(".//*[local-name()='sitemap']/*[local-name()='loc']"):
                    read_one(clean_text(node.text))
            elif tag == "urlset":
                for node in root.xpath(".//*[local-name()='url']/*[local-name()='loc']"):
                    u = clean_text(node.text)
                    if u and u not in found:
                        found.append(u)
                        if len(found) >= max_urls:
                            break
        except Exception as exc:
            st.warning(f"Could not read sitemap {loc}: {exc}")
    read_one(sitemap_url)
    return found[:max_urls]

def extract_page(url):
    row = {
        "URL": url, "Status": None, "Title": "", "Meta Description": "",
        "H1": "", "Canonical": "", "Word Count": 0, "Content": "",
        "Paragraphs": [], "Sentences": [], "Main Keywords": ""
    }
    try:
        response = fetch_url(url)
        row["Status"] = response.status_code
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav"]):
            tag.decompose()
        title = soup.find("title")
        desc = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        h1 = soup.find("h1")
        canonical = soup.find("link", rel=lambda x: x and "canonical" in x)
        row["Title"] = clean_text(title.get_text(" ", strip=True)) if title else ""
        row["Meta Description"] = clean_text(desc.get("content", "")) if desc else ""
        row["H1"] = clean_text(h1.get_text(" ", strip=True)) if h1 else ""
        row["Canonical"] = urljoin(url, canonical.get("href", "")) if canonical and canonical.get("href") else ""
        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = clean_text(main.get_text(" ", strip=True))
        row["Content"] = text
        row["Word Count"] = len(text.split())
        paras = []
        for p in main.find_all(["p", "li"]):
            txt = clean_text(p.get_text(" ", strip=True))
            if len(txt) >= 80 and len(txt) <= MAX_PARAGRAPH_CHARS:
                paras.append(txt)
        row["Paragraphs"] = paras
        row["Sentences"] = [clean_text(x) for x in re.split(r"(?<=[.!?])\s+", text) if len(clean_text(x)) >= 55]
    except Exception as exc:
        row["Status"] = "ERROR"
        row["Content"] = ""
        row["Error"] = str(exc)
    return row

def duplicate_field_report(df, field):
    records = []
    valid = df[df[field].fillna("").astype(str).str.strip() != ""]
    for value, group in valid.groupby(valid[field].map(normalized)):
        if len(group) > 1:
            for _, r in group.iterrows():
                records.append({"Issue": f"Duplicate {field}", "Value": r[field],
                                "URL": r["URL"], "Affected URLs": " | ".join(group["URL"].tolist()),
                                "Count": len(group)})
    return pd.DataFrame(records)

def pairwise_similarity(df, min_score=0.55):
    docs = [clean_text(x) for x in df["Content"].fillna("")]
    usable = [i for i, d in enumerate(docs) if len(d.split()) >= 30]
    if len(usable) < 2:
        return pd.DataFrame(columns=["URL 1", "URL 2", "Similarity %", "Classification"])
    corpus = [docs[i] for i in usable]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=60000).fit_transform(corpus)
        sim = cosine_similarity(matrix)
    except ValueError:
        return pd.DataFrame(columns=["URL 1", "URL 2", "Similarity %", "Classification"])
    out = []
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            score = float(sim[a, b])
            if score >= min_score:
                out.append({"URL 1": df.iloc[usable[a]]["URL"], "URL 2": df.iloc[usable[b]]["URL"],
                            "Similarity %": round(score * 100, 1),
                            "Classification": "High" if score >= .8 else "Moderate"})
    return pd.DataFrame(out).sort_values("Similarity %", ascending=False) if out else pd.DataFrame(columns=["URL 1", "URL 2", "Similarity %", "Classification"])

def paragraph_matches(df, threshold=0.82):
    items = []
    for idx, row in df.iterrows():
        for p in row["Paragraphs"]:
            items.append((row["URL"], p))
    if len(items) < 2:
        return pd.DataFrame(columns=["URL 1", "URL 2", "Matching Paragraph", "Similarity %"])
    texts = [x[1] for x in items]
    try:
        mat = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000).fit_transform(texts)
        sim = cosine_similarity(mat)
    except ValueError:
        return pd.DataFrame(columns=["URL 1", "URL 2", "Matching Paragraph", "Similarity %"])
    out, seen = [], set()
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][0] == items[j][0]:
                continue
            score = float(sim[i, j])
            if score >= threshold:
                key = tuple(sorted([items[i][0], items[j][0]])) + (hashlib.md5(items[i][1].encode()).hexdigest()[:8],)
                if key not in seen:
                    seen.add(key)
                    out.append({"URL 1": items[i][0], "URL 2": items[j][0],
                                "Matching Paragraph": items[i][1][:500],
                                "Similarity %": round(score * 100, 1)})
    return pd.DataFrame(out).sort_values("Similarity %", ascending=False) if out else pd.DataFrame(columns=["URL 1", "URL 2", "Matching Paragraph", "Similarity %"])

def sentence_matches(df):
    owners = defaultdict(set)
    sentence_text = {}
    for _, row in df.iterrows():
        for sentence in row["Sentences"]:
            key = normalized(sentence)
            if len(key.split()) >= 9:
                owners[key].add(row["URL"])
                sentence_text[key] = sentence
    rows = []
    for key, urls in owners.items():
        if len(urls) > 1:
            rows.append({"Matching Sentence": sentence_text[key], "URLs": " | ".join(sorted(urls)), "Page Count": len(urls)})
    return pd.DataFrame(rows).sort_values("Page Count", ascending=False) if rows else pd.DataFrame(columns=["Matching Sentence", "URLs", "Page Count"])

def extract_keywords(text, top_n=12):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]{2,}", (text or "").lower())
    counts = defaultdict(int)
    for w in words:
        if w not in ENGLISH_STOP_WORDS and len(w) > 2:
            counts[w] += 1
    return [w for w, _ in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]]

def cannibalization_report(df):
    rows = []
    keywords = [extract_keywords(x, 15) for x in df["Content"].fillna("")]
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            a, b = set(keywords[i]), set(keywords[j])
            union = a | b
            if not union:
                continue
            overlap = len(a & b) / len(union)
            if overlap >= 0.25:
                rows.append({"URL 1": df.iloc[i]["URL"], "URL 2": df.iloc[j]["URL"],
                             "Shared Topic Terms": ", ".join(sorted(a & b)),
                             "Keyword Overlap %": round(overlap * 100, 1),
                             "Title 1": df.iloc[i]["Title"], "Title 2": df.iloc[j]["Title"]})
    return pd.DataFrame(rows).sort_values("Keyword Overlap %", ascending=False) if rows else pd.DataFrame(columns=["URL 1", "URL 2", "Shared Topic Terms", "Keyword Overlap %", "Title 1", "Title 2"])

def build_excel(tables):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    buffer.seek(0)
    return buffer.getvalue()

st.title("🔎 Website SEO Duplicate & Cannibalization Auditor")
st.caption("Sitemap-based crawler • duplicate metadata • content similarity • paragraph matches • topic overlap • Excel export")

with st.sidebar:
    st.header("Audit settings")
    sitemap_url = st.text_input("XML sitemap URL", placeholder="https://example.com/sitemap.xml")
    max_urls = st.number_input("Maximum URLs to crawl", min_value=2, max_value=2000, value=200, step=25)
    page_delay = st.slider("Delay between page requests (seconds)", 0.0, 2.0, 0.2, 0.1)
    content_threshold = st.slider("Duplicate page similarity threshold", 20, 95, 55, 5) / 100
    paragraph_threshold = st.slider("Paragraph similarity threshold", 50, 99, 82, 1) / 100
    run = st.button("Start SEO audit", type="primary", use_container_width=True)

st.info("Use a sitemap you own or are authorized to audit. Crawl limits and request delays help reduce load on the website.")

if run:
    if not sitemap_url.strip().lower().startswith(("http://", "https://")):
        st.error("Enter a valid sitemap URL beginning with http:// or https://.")
        st.stop()
    with st.spinner("Reading sitemap..."):
        urls = parse_sitemap(sitemap_url.strip(), int(max_urls))
    if not urls:
        st.error("No page URLs were found. Check the sitemap URL, XML format, or access permissions.")
        st.stop()
    st.success(f"Found {len(urls)} URLs. Starting crawl.")
    progress = st.progress(0)
    status = st.empty()
    rows = []
    for i, url in enumerate(urls):
        status.write(f"Crawling {i+1}/{len(urls)}: {url}")
        rows.append(extract_page(url))
        progress.progress((i + 1) / len(urls))
        if page_delay:
            time.sleep(page_delay)
    df = pd.DataFrame(rows)
    dup_title = duplicate_field_report(df, "Title")
    dup_h1 = duplicate_field_report(df, "H1")
    dup_meta = duplicate_field_report(df, "Meta Description")
    page_dupes = pairwise_similarity(df, content_threshold)
    para_dupes = paragraph_matches(df, paragraph_threshold)
    sentence_dupes = sentence_matches(df)
    cannibal = cannibalization_report(df)
    errors = df[df["Status"].astype(str).isin(["ERROR"])][["URL", "Status"] + (["Error"] if "Error" in df.columns else [])]
    overview = pd.DataFrame([
        ["URLs discovered", len(urls)], ["Pages crawled successfully", int((df["Status"] == 200).sum())],
        ["Crawl errors", len(errors)], ["Duplicate title rows", len(dup_title)],
        ["Duplicate H1 rows", len(dup_h1)], ["Duplicate meta rows", len(dup_meta)],
        ["Similar page pairs", len(page_dupes)], ["Duplicate paragraph pairs", len(para_dupes)],
        ["Repeated sentences", len(sentence_dupes)], ["Potential cannibalization pairs", len(cannibal)]
    ], columns=["Metric", "Value"])
    st.session_state["audit_tables"] = {
        "Overview": overview, "Page Inventory": df.drop(columns=["Paragraphs", "Sentences", "Content"], errors="ignore"),
        "Duplicate Titles": dup_title, "Duplicate H1s": dup_h1, "Duplicate Meta": dup_meta,
        "Page Similarity": page_dupes, "Paragraph Matches": para_dupes,
        "Repeated Sentences": sentence_dupes, "Cannibalization": cannibal, "Crawl Errors": errors
    }
    st.session_state["audit_content"] = df
    st.session_state["audit_complete"] = True
    status.success("Audit completed.")

if st.session_state.get("audit_complete"):
    tables = st.session_state["audit_tables"]
    overview = tables["Overview"]
    st.subheader("Audit overview")
    cols = st.columns(5)
    for col, (_, metric) in zip(cols, overview.iloc[[0, 1, 3, 6, 9]].iterrows()):
        col.metric(metric["Metric"], int(metric["Value"]))
    tab_names = list(tables.keys())
    tabs = st.tabs(tab_names)
    for tab, name in zip(tabs, tab_names):
        with tab:
            frame = tables[name]
            st.dataframe(frame, use_container_width=True, hide_index=True)
            if frame.empty:
                st.caption("No issues detected by this check at the selected threshold.")
    st.subheader("Similarity overview")
    sim = tables["Page Similarity"]
    if not sim.empty:
        st.bar_chart(sim.set_index("URL 1")["Similarity %"].head(15))
    xlsx = build_excel(tables)
    st.download_button("⬇️ Download detailed Excel report", data=xlsx,
                       file_name="website_seo_audit_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary")
    st.caption("Important: Topic overlap is a heuristic screening signal, not proof of Google keyword cannibalization. Review Search Console queries, intent, rankings and landing-page selection before merging or changing pages.")
else:
    st.markdown("""
    ### What this tool checks
    - **Website-wide duplicate pages:** compares extracted page text across sitemap URLs using TF-IDF similarity.
    - **Paragraph-level duplication:** finds similar paragraphs across different URLs.
    - **Duplicate metadata:** flags repeated title tags, H1 headings and meta descriptions.
    - **Repeated sentences:** highlights exact normalized sentences reused across pages.
    - **Potential cannibalization:** identifies URL pairs with overlapping topic terms for manual review.
    - **Dashboard and Excel:** presents issue tables and exports a multi-sheet audit workbook.

    ### Recommended workflow
    1. Enter your XML sitemap URL.
    2. Set a crawl limit and similarity thresholds.
    3. Start the audit and wait for crawling to finish.
    4. Review high-similarity pairs and verify whether the pages genuinely serve the same search intent.
    5. Download the Excel report for prioritization and tracking.
    """)
