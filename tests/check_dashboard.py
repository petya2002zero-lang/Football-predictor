"""Open every dashboard page with the current data. Run by the daily job before publishing."""
import sys

from streamlit.testing.v1 import AppTest

PAGES = ["Matches", "Top picks", "Model vs odds", "Track record", "League tables", "My bets"]

at = AppTest.from_file("dashboard.py", default_timeout=60).run()
failed = False
for page in PAGES:
    at.sidebar.radio[0].set_value(page).run()
    problems = [e.value for e in at.exception] + [e.value for e in at.error]
    title = at.header[0].value if at.header else "(no title)"
    print(f"{page}: {title}; warnings: {[w.value[:90] for w in at.warning]}; tables: {len(at.dataframe)}")
    if page == "Matches":
        print("  " + "; ".join(c.value for c in at.sidebar.caption), "|", "; ".join(c.value for c in at.main.caption[:1]))
    if problems or not at.header:
        failed = True
        print(f"::error::Dashboard page '{page}' is broken: {problems}")
sys.exit(failed)
