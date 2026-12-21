WEBSITE SEO DUPLICATE & CANNIBALIZATION AUDITOR

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open Command Prompt in the extracted folder.
4. Run:
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
5. Open the local address shown in the terminal (usually http://localhost:8501).
6. Paste your XML sitemap URL and click Start SEO audit.

NOTES
- Crawl only websites you own or have permission to audit.
- Start with 100-200 URLs for a first test.
- Large websites may take time; the app crawls pages sequentially.
- Page and paragraph similarity are algorithmic signals, not a legal plagiarism verdict.
- Cannibalization detection is heuristic topic overlap. Validate with Google Search Console query/page data before making SEO changes.
- Some sites block automated requests, require JavaScript rendering, or return bot protection pages. This version uses standard HTTP requests and does not execute JavaScript.
