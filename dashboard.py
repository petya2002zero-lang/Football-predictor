"""Football forecasts. Display only: every number comes from data/*.json."""
import json
import os
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

DATA = Path(os.getenv("PREDICTOR_DATA", Path(__file__).parent / "data"))
ARCHIVE = Path(__file__).parent / "data" / "archive" / "old_vs_new.json"
TZ = ZoneInfo("Europe/Budapest")
TIER_ICON = {"Emerald": "🟢", "Diamond+": "💎", "Diamond": "🔷", "Standard": "", "Thin data": "⚠️"}
TIER_ORDER = ["Emerald", "Diamond+", "Diamond", "Standard", "Thin data"]

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")


@st.cache_data(ttl=600)
def read(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


app, ev = read(str(DATA / "app.json")), read(str(DATA / "evaluation.json"))
if not app:
    st.error("No forecasts yet. Run the daily job in GitHub Actions, or `python -m predictor update`.")
    st.stop()

now = datetime.now(timezone.utc)
gate = (ev or {}).get("gate", {})
tested = (ev or {}).get("tiers", {})


def when(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def pct(x):
    return f"{x:.0%}"


def signed(x):
    return f"{x:+.1%}"


def table(rows, **kw):
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, **kw)


# --------------------------------------------------------------------------
# status, shown on every page
# --------------------------------------------------------------------------
updated = when(app["updated_at"])
last_result = datetime.fromisoformat(app["last_result"]).replace(tzinfo=timezone.utc)
with st.sidebar:
    st.title("⚽ Football Predictor")
    page = st.radio("Page", ["Matches", "Top picks", "Model vs odds", "Track record", "League tables", "My bets"],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Updated {updated.astimezone(TZ):%d %b %Y, %H:%M}")
    st.caption(f"Results up to {last_result:%d %b %Y}")
    st.caption(f"Source: {app['source']}")

if (now - updated).total_seconds() > 36 * 3600:
    st.error(f"These forecasts are out of date. The last successful update was {updated.astimezone(TZ):%d %b, %H:%M}. "
             "Check the Actions page on GitHub.")
elif (updated - last_result).days > 14:
    st.warning(f"The newest result is from {last_result:%d %b %Y}, so current form is not included.")


def day_rank_time(m):
    """Day first, then tier from Emerald down, then kickoff time. Matches without a time come last in their tier."""
    ko = when(m["kickoff"]).astimezone(TZ)
    return ko.date(), TIER_ORDER.index(m["tier"]), not m["has_time"], ko, -m["pick_prob"]


matches = sorted((m for m in app["upcoming"] if when(m["kickoff"]) > now), key=day_rank_time)


def tested_text(tier):
    t = tested.get(tier)
    return f"{pct(t['won'])} of {t['picks']:,} test picks won" if t else ""


def kickoff_text(m):
    ko = when(m["kickoff"]).astimezone(TZ)
    return f"{ko:%a %d %b}" + (f", {ko:%H:%M}" if m["has_time"] else "")


st.markdown("""<style>
.fx{display:flex;flex-wrap:wrap;gap:.75rem 1.5rem;align-items:center}
.fx-teams{flex:3 1 220px}.fx-pick{flex:2 1 190px}
.fx-odds{flex:3 1 240px;display:flex;gap:.5rem}.fx-odds>div{flex:1}
.fx b{font-weight:600}.fx .n{font-size:1.5rem;line-height:1.3;font-variant-numeric:tabular-nums}
.fx small,.fx-more{color:#a3b3a8;font-size:.82rem}.fx small{display:block}.fx-more{margin-top:.6rem;padding-bottom:.9rem}
</style>""", unsafe_allow_html=True)


def card(m):
    outcomes = "".join(
        f"<div><small>{label}</small><div class='n'>{pct(m['p_' + k])}</div>"
        + (f"<small>odds say {pct(m['market'][k])}</small>" if m["market"] else "") + "</div>"
        for label, k in (("Home", "h"), ("Draw", "d"), ("Away", "a")))
    note = "Few recent matches for one of the clubs" if m["thin_data"] else f"{m['tier']} · {tested_text(m['tier'])}"
    with st.container(border=True):
        st.markdown(
            f"<div class='fx'><div class='fx-teams'><b>{escape(m['home'])} – {escape(m['away'])}</b>"
            f"<small>{escape(m['league'])} · {kickoff_text(m)}</small></div>"
            f"<div class='fx-odds'>{outcomes}</div>"
            f"<div class='fx-pick'>{TIER_ICON[m['tier']]} <b>{m['pick']}</b> {pct(m['pick_prob'])}<small>{note}</small></div></div>"
            f"<div class='fx-more'>Expected goals {m['xg_h']:.1f} – {m['xg_a']:.1f} · most likely score {m['score']} · "
            f"Over 1.5 {pct(m['p_o15'])} · Over 2.5 {pct(m['p_o25'])} · Over 3.5 {pct(m['p_o35'])} · "
            f"both score {pct(m['p_btts'])}</div>", unsafe_allow_html=True)


NO_MATCHES = "No upcoming matches listed. The source usually adds fixtures on Tuesdays and Fridays."

if page == "Matches":
    st.header("Upcoming matches")
    if not matches:
        st.info(NO_MATCHES)
    else:
        a, b = st.columns([3, 2])
        leagues = a.multiselect("Leagues", sorted({m["league"] for m in matches}), placeholder="All leagues")
        find = b.text_input("Club", placeholder="Search").strip().lower()
        shown = [m for m in matches if (not leagues or m["league"] in leagues)
                 and (not find or find in f"{m['home']} {m['away']}".lower())]
        st.caption(f"{len(shown)} matches")
        for m in shown[:60]:
            card(m)
        if len(shown) > 60:
            st.info("Showing the first 60. Choose a league to see the rest.")

elif page == "Top picks":
    st.header("Top picks")
    st.caption("The most likely outcome per match: win, draw, Over 2.5 or Under 2.5. "
               "Likely does not mean profitable; the odds already reflect it.")
    if tested:
        table([{"Tier": f"{TIER_ICON[t]} {t}", "Model said": pct(tested[t]["claimed"]), "Really won": pct(tested[t]["won"]),
                "Test picks": tested[t]["picks"]} for t in TIER_ORDER if t in tested])
    top = [m for m in matches if m["tier"] in ("Emerald", "Diamond+", "Diamond")]
    if not top:
        st.info("No pick reaches 60% right now." if matches else NO_MATCHES)
    for m in top:
        card(m)

elif page == "Model vs odds":
    st.header("Model vs odds")
    market = (ev or {}).get("market")
    if gate.get("staking_ok"):
        st.success("In testing, these bets made a profit beyond what luck explains. That does not guarantee the future.")
    else:
        st.warning("For paper betting only. The model has not shown that it can make money at the odds of an average "
                   "bookmaker, so no stakes are suggested.")
    def returned(r):
        return f"{signed(r['roi'])} (95% range {signed(r['roi_range'][0])} to {signed(r['roi_range'][1])})"
    best = (ev or {}).get("best_price")
    if market and "roi" in market:
        st.write(f"At the average bookmaker's odds, {market['value_bets']:,} test bets returned {returned(market)}.")
    if best:
        st.write(f"At the best odds of all compared bookmakers, {best['bets']:,} test bets returned {returned(best)}.")
        if "clean_test" in best:
            c = best["clean_test"]
            st.write(f"On seasons from {ev['clean_test']['from_season']}, never used to choose the model's settings: "
                     f"{c['bets']:,} bets, {returned(c)}.")
        st.caption("The best odds are often gone within minutes, need accounts at many bookmakers, and bookmakers limit "
                   "customers who win. Real returns will be lower than tested ones.")
    rows = []
    for m in matches:
        for v in m["value"]:
            row = {"Kickoff": kickoff_text(m), "Match": f"{m['home']} – {m['away']}",
                   "League": m["league"], "Bet": v["bet"], "Best odds": v["odds"], "Average odds": v["average_odds"],
                   "Claimed edge": v["ev"]}
            if gate.get("staking_ok"):
                row["Quarter Kelly stake"] = pct(v["ev"] / (v["odds"] - 1) / 4)
            rows.append(row)
    if rows:
        rows.sort(key=lambda r: -r["Claimed edge"])
        for r in rows:
            r["Claimed edge"] = signed(r["Claimed edge"])
        table(rows)
    else:
        st.info("No differences to show." if any(m["odds"] for m in matches) else "No odds available for the listed matches.")

elif page == "Track record":
    st.header("Track record")
    live = app["live"]
    st.subheader("Live: saved before kickoff")
    if not live["matches"]:
        st.info("No finished matches yet. This fills up as predicted matches are played.")
    else:
        st.write(f"{live['matches']:,} matches, 1X2 log-loss {live['log_loss']:.3f}.")
        if "priced" in live:
            p = live["priced"]
            st.write(f"On the {p['matches']:,} with odds: model {p['model_log_loss']:.3f}, bookmaker {p['market_log_loss']:.3f}.")
        if "paper_bets" in live:
            st.write(f"Paper bets from Model vs odds, at the best odds: {live['paper_bets']['bets']}, return {signed(live['paper_bets']['roi'])}.")
        table([{"Tier": t, "Model said": pct(live["tiers"][t]["claimed"]), "Really won": pct(live["tiers"][t]["won"]),
                "Picks": live["tiers"][t]["picks"]} for t in TIER_ORDER if t in live["tiers"]])
        table([{"Date": r["kickoff"], "League": r["league"], "Match": r["match"], "Score": r["score"],
                "Pick": f"{r['pick']} {pct(r['pick_prob'])}", "Tier": r["tier"], "Won": "✅" if r["won"] else "❌"}
               for r in live["recent"]], height=400)
    if ev:
        st.subheader("Test on past seasons")
        st.caption(f"{ev['matches']:,} matches, {ev['from']} to {ev['to']}. Each week was predicted using earlier matches only. "
                   "Log-loss scores the percentages themselves; lower is better.")
        k = ev.get("market")
        rows = [{"Forecast": "This model", "Log-loss": ev["model_1x2"]["log_loss"], "Right outcome": pct(ev["model_1x2"]["accuracy"])},
                {"Forecast": "Always guess the average rates", "Log-loss": ev["average_rates_1x2"]["log_loss"],
                 "Right outcome": pct(ev["average_rates_1x2"]["accuracy"])}]
        table(rows)
        if k:
            st.write(f"On the {k['matches']:,} matches with odds: model {k['model_log_loss']:.4f}, bookmakers {k['market_log_loss']:.4f}.")
        if "clean_test" in ev:
            c = ev["clean_test"]
            st.write(f"On seasons from {c['from_season']}, never used to choose the model's settings ({c['matches']:,} matches): "
                     f"model {c['model']:.4f}, bookmakers {c['market']:.4f}.")
            st.caption("The bookmakers' forecast is their average odds a few days before the match, with their margin removed.")
        if ev.get("by_season"):
            with st.expander("Season by season"):
                table([{"Season": s["season"], "Matches": s["matches"], "Model": s["model"], "Bookmakers": s["market"]}
                       for s in reversed(ev["by_season"])])
        a, b = st.columns(2)
        with a:
            st.markdown("**When the model says X%, how often does it happen?**")
            table([{"Model said": pct(c["claimed"]), "Happened": pct(c["happened"]), "Cases": c["n"]} for c in ev["calibration_1x2"]])
        with b:
            st.markdown("**By league (log-loss)**")
            table([{"League": k, "Model": v["log_loss"], "Average rates": v["average_rates"], "Matches": v["matches"]}
                   for k, v in sorted(ev["by_division"].items(), key=lambda kv: kv[1]["log_loss"] - kv[1]["average_rates"])])
    old = read(str(ARCHIVE))
    if old:
        st.subheader("Old app vs new model")
        st.caption(f"The same {old['matches']} matches, {old['period']}: {old['divisions']}.")
        table([{"Forecast": r["forecast"], "Log-loss": r["log_loss"], "Right outcome": pct(r["accuracy"])} for r in old["rows"]])

elif page == "League tables":
    st.header("League tables")
    if not app["tables"]:
        st.info("No results for this season yet.")
    else:
        name = st.selectbox("League", sorted(app["tables"]))
        df = pd.DataFrame(app["tables"][name])
        df.index = range(1, len(df) + 1)
        st.dataframe(df.rename(columns={"team": "Club", "played": "P", "won": "W", "drawn": "D", "lost": "L", "gf": "GF",
                                        "ga": "GA", "gd": "GD", "points": "Pts"}), use_container_width=True, height=38 * (len(df) + 1))
        st.caption("Calculated from results. Points deductions and head-to-head rules are not included.")

elif page == "My bets":
    st.header("My bets")
    st.info("Your bets are not stored in the app. Download the file before you leave, and load it next time.")
    cols = ["date", "match", "bet", "odds", "stake", "result"]
    up = st.file_uploader("Load my bets", type="csv")
    if up is not None and st.session_state.get("loaded") != up.file_id:
        try:
            df = pd.read_csv(up)
            df["bet"] = df["bet"] if "bet" in df.columns else df["pick"]  # files from the old app
            st.session_state.bets = df.reindex(columns=cols)
            st.session_state.loaded = up.file_id
        except (KeyError, ValueError) as exc:
            st.error(f"This file could not be read as a bet list: {exc}")
    if "bets" not in st.session_state:
        st.session_state.bets = pd.DataFrame({c: pd.Series(dtype=float if c in ("odds", "stake") else str) for c in cols})
    bets = st.data_editor(st.session_state.bets, num_rows="dynamic", use_container_width=True, hide_index=True, column_config={
        "date": "Date", "match": "Match", "bet": "Bet",
        "odds": st.column_config.NumberColumn("Odds", min_value=1.01, format="%.2f"),
        "stake": st.column_config.NumberColumn("Stake", min_value=0.0),
        "result": st.column_config.SelectboxColumn("Result", options=["Pending", "Won", "Lost", "Void"])})
    done = bets[bets["result"].isin(["Won", "Lost"])].dropna(subset=["odds", "stake"])
    staked = done["stake"].sum()
    profit = (done["stake"] * (done["odds"] - 1)).where(done["result"] == "Won", -done["stake"]).sum()
    a, b, c = st.columns(3)
    a.metric("Settled bets", len(done))
    b.metric("Profit", f"{profit:+.2f}")
    c.metric("Return", signed(profit / staked) if staked else "–")
    st.download_button("Download my bets", bets.to_csv(index=False).encode(), "my_bets.csv", "text/csv")
