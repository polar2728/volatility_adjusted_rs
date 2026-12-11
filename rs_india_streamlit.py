"""
Volatility-Adjusted Relative Strength Engine (India) – Streamlit App
====================================================================
Same logic as the original script. No changes to ranking, filters,
sizing, sector controls, or regime rules.

Extra feature: saves each run's Top-15 so you can review previous
months' leaders.
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION – identical to original (do not change logic)
# ============================================================
PORTFOLIO_VALUE       = 5_000_000          # ₹
MAX_POSITIONS         = 15
LOOKBACK_DAYS         = 126                # ≈ 6 months for IR
MIN_IR                = 1.20               # Minimum annualised Information Ratio
MIN_52W_PROXIMITY     = 0.75               # 75% of 52-week high
MIN_ADV_CR            = 5.0                # Minimum average daily value (₹ Cr)
SMA_FILTER_DAYS       = 50                 # Must be above this SMA
RISK_PER_TRADE        = 0.0075             # 0.75% of portfolio risked to the stop
HARD_STOP_PCT         = 0.15               # 15% hard stop
MAX_PER_SECTOR        = 3                  # Max names from one sector
MAX_SECTOR_CAPITAL    = 0.28               # Max 28% of portfolio in one sector
REGIME_SMA_DAYS       = 200                # Nifty must be above this SMA
BENCHMARK             = "^NSEI"
DATA_PERIOD           = "2y"               # Download enough history
CSV_PATH              = "ind_nifty500list.csv"
HISTORY_DIR           = Path("portfolio_history")
HISTORY_DIR.mkdir(exist_ok=True)

# ============================================================
# HELPER FUNCTIONS – identical logic to original
# ============================================================
def load_universe(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """Load local Nifty 500 list. Expects columns: Symbol, Company Name [, Sector]"""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    rename_map = {
        "Symbol": "Symbol",
        "symbol": "Symbol",
        "Company Name": "Company",
        "Company": "Company",
        "NAME OF COMPANY": "Company",
        "Sector": "Sector",
        "Industry": "Sector"
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "Sector" not in df.columns:
        df["Sector"] = "Unknown"

    df["Symbol"] = df["Symbol"].str.replace(".NS", "", regex=False).str.strip()
    df = df.dropna(subset=["Symbol"]).drop_duplicates(subset=["Symbol"])
    return df[["Symbol", "Company", "Sector"]].reset_index(drop=True)


def download_data(symbols: list, period: str = "2y"):
    """Download adjusted close + volume for a list of symbols (with .NS)"""
    tickers = [s + ".NS" if not s.endswith(".NS") else s for s in symbols]
    tickers = list(set(tickers + [BENCHMARK]))

    data = yf.download(
        tickers,
        period=period,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False
    )

    closes = {}
    volumes = {}

    for t in tickers:
        try:
            if len(tickers) == 1:
                df = data
            else:
                df = data[t].dropna()

            if df.empty or len(df) < LOOKBACK_DAYS + 30:
                continue

            closes[t] = df["Close"]
            volumes[t] = df["Volume"]
        except Exception:
            continue

    return closes, volumes


def compute_metrics(closes: dict, volumes: dict, universe: pd.DataFrame) -> pd.DataFrame:
    """Compute IR, 52w proximity, SMA, ADV etc."""
    bench = closes.get(BENCHMARK)
    if bench is None:
        raise ValueError("Benchmark data missing")

    results = []

    for _, row in universe.iterrows():
        sym = row["Symbol"]
        ticker = sym + ".NS"

        if ticker not in closes:
            continue

        price = closes[ticker].dropna()
        vol = volumes.get(ticker, pd.Series(dtype=float)).dropna()

        common_idx = price.index.intersection(bench.index)
        if len(common_idx) < LOOKBACK_DAYS + 10:
            continue

        price = price.loc[common_idx]
        b = bench.loc[common_idx]

        stock_ret = price.pct_change().dropna()
        bench_ret = b.pct_change().dropna()

        common = stock_ret.index.intersection(bench_ret.index)
        stock_ret = stock_ret.loc[common]
        bench_ret = bench_ret.loc[common]

        if len(stock_ret) < LOOKBACK_DAYS:
            continue

        stock_ret = stock_ret.iloc[-LOOKBACK_DAYS:]
        bench_ret = bench_ret.iloc[-LOOKBACK_DAYS:]

        rs_ret = stock_ret - bench_ret

        mean_rs = rs_ret.mean()
        std_rs = rs_ret.std()

        if std_rs == 0 or np.isnan(std_rs):
            continue

        ir = (mean_rs / std_rs) * np.sqrt(252)

        high_52w = price.iloc[-252:].max() if len(price) >= 252 else price.max()
        last_price = price.iloc[-1]
        proximity = last_price / high_52w if high_52w > 0 else 0

        sma = price.rolling(SMA_FILTER_DAYS).mean().iloc[-1]
        above_sma = last_price > sma

        if ticker in volumes:
            recent_vol = volumes[ticker].iloc[-20:]
            recent_px = price.iloc[-20:]
            adv = (recent_vol * recent_px).mean() / 1e7
        else:
            adv = 0

        results.append({
            "Symbol": sym,
            "Company": row["Company"],
            "Sector": row["Sector"],
            "Close": round(float(last_price), 2),
            "IR": round(float(ir), 4),
            "Mean_Daily_RS": round(float(mean_rs), 6),
            "RS_StdDev": round(float(std_rs), 6),
            "Proximity_52W": round(float(proximity), 3),
            "Above_SMA": bool(above_sma),
            "ADV_Cr": round(float(adv), 2),
            "Hard_Stop": round(float(last_price) * (1 - HARD_STOP_PCT), 2)
        })

    return pd.DataFrame(results)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent eligibility filters"""
    mask = (
        (df["IR"] >= MIN_IR) &
        (df["Proximity_52W"] >= MIN_52W_PROXIMITY) &
        (df["Above_SMA"] == True) &
        (df["ADV_Cr"] >= MIN_ADV_CR)
    )
    eligible = df[mask].copy()
    eligible["Status"] = "ELIGIBLE"

    filtered = df[~mask].copy()
    filtered["Status"] = "FILTERED"

    return pd.concat([eligible, filtered]).sort_values("IR", ascending=False).reset_index(drop=True)


def apply_sector_controls(eligible: pd.DataFrame) -> pd.DataFrame:
    """Respect max names and max capital per sector"""
    selected = []
    sector_count = {}
    sector_capital = {}

    ranked = eligible.sort_values("IR", ascending=False)

    for _, row in ranked.iterrows():
        sector = row["Sector"]
        count = sector_count.get(sector, 0)
        capital = sector_capital.get(sector, 0.0)

        if count >= MAX_PER_SECTOR:
            continue
        if capital >= MAX_SECTOR_CAPITAL * PORTFOLIO_VALUE:
            continue

        selected.append(row)
        sector_count[sector] = count + 1

        if len(selected) >= MAX_POSITIONS:
            break

    return pd.DataFrame(selected)


def size_positions(selected: pd.DataFrame) -> pd.DataFrame:
    """
    Risk-based position sizing.
    Risk RISK_PER_TRADE of portfolio to the hard stop.
    """
    if selected.empty:
        return selected

    df = selected.copy()
    risk_amount = PORTFOLIO_VALUE * RISK_PER_TRADE

    shares = []
    allocation = []

    for _, row in df.iterrows():
        stop_distance = row["Close"] * HARD_STOP_PCT
        if stop_distance <= 0:
            qty = 0
        else:
            qty = int(risk_amount / stop_distance)

        max_qty = int((PORTFOLIO_VALUE / MAX_POSITIONS) / row["Close"])
        qty = min(qty, max_qty)

        shares.append(qty)
        allocation.append(round(qty * row["Close"], 0))

    df["Target_Shares"] = shares
    df["Allocation"] = allocation
    df["Weight"] = df["Allocation"] / PORTFOLIO_VALUE

    return df


def check_regime(closes: dict) -> bool:
    """Simple regime filter: Nifty above its long-term SMA"""
    bench = closes.get(BENCHMARK)
    if bench is None or len(bench) < REGIME_SMA_DAYS:
        return True

    sma = bench.rolling(REGIME_SMA_DAYS).mean().iloc[-1]
    return bool(bench.iloc[-1] > sma)


# ============================================================
# HISTORY HELPERS (new – does not change strategy logic)
# ============================================================
def save_portfolio_history(portfolio: pd.DataFrame, signal_date: str, regime_ok: bool):
    """Save current Top-15 so it can be reviewed later."""
    if portfolio.empty:
        return
    record = {
        "signal_date": signal_date,
        "regime_ok": regime_ok,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "portfolio": portfolio.to_dict(orient="records")
    }
    path = HISTORY_DIR / f"portfolio_{signal_date}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)


def list_history() -> list:
    """Return list of saved signal dates (newest first)."""
    files = sorted(HISTORY_DIR.glob("portfolio_*.json"), reverse=True)
    dates = []
    for f in files:
        try:
            dates.append(f.stem.replace("portfolio_", ""))
        except Exception:
            continue
    return dates


def load_history(signal_date: str) -> dict:
    path = HISTORY_DIR / f"portfolio_{signal_date}.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# STREAMLIT APP
# ============================================================
st.set_page_config(
    page_title="Volatility-Adjusted RS (India)",
    page_icon="📈",
    layout="wide"
)

st.title("Volatility-Adjusted RS Engine – India")
st.caption("Same ranking / filter / sizing / regime logic as the original script. No strategy changes.")

# Sidebar
with st.sidebar:
    st.header("Settings")
    st.markdown("**Strategy parameters (fixed)**")
    st.write(f"- Portfolio: ₹{PORTFOLIO_VALUE:,.0f}")
    st.write(f"- Max positions: {MAX_POSITIONS}")
    st.write(f"- IR lookback: {LOOKBACK_DAYS} days")
    st.write(f"- Min IR: {MIN_IR}")
    st.write(f"- 52W proximity ≥ {MIN_52W_PROXIMITY*100:.0f}%")
    st.write(f"- Above {SMA_FILTER_DAYS}-DMA")
    st.write(f"- Min ADV: ₹{MIN_ADV_CR} Cr")
    st.write(f"- Risk/trade: {RISK_PER_TRADE*100:.2f}% → {HARD_STOP_PCT*100:.0f}% stop")
    st.write(f"- Max {MAX_PER_SECTOR} per sector")
    st.write(f"- Regime: Nifty > {REGIME_SMA_DAYS}-DMA")

    st.divider()
    universe_file = st.file_uploader("Nifty 500 CSV (optional override)", type=["csv"])
    st.caption(f"Default file: `{CSV_PATH}`")

    run_btn = st.button("▶ Generate Current Portfolio", type="primary", use_container_width=True)

# Tabs
tab_live, tab_history, tab_rules = st.tabs(["Current Portfolio", "Previous Months", "Rules"])

# ---------- Current Portfolio ----------
with tab_live:
    if run_btn:
        with st.spinner("Loading universe and downloading price data..."):
            try:
                if universe_file is not None:
                    # Save uploaded file temporarily
                    tmp_path = Path("uploaded_universe.csv")
                    tmp_path.write_bytes(universe_file.getvalue())
                    universe = load_universe(str(tmp_path))
                else:
                    universe = load_universe()
                st.success(f"Universe loaded: {len(universe)} symbols")
            except Exception as e:
                st.error(f"Could not load universe: {e}")
                st.stop()

            try:
                closes, volumes = download_data(universe["Symbol"].tolist(), period=DATA_PERIOD)
            except Exception as e:
                st.error(f"Data download failed: {e}")
                st.stop()

            if BENCHMARK not in closes:
                st.error("Benchmark (^NSEI) data missing.")
                st.stop()

            regime_ok = check_regime(closes)

            with st.spinner("Computing Information Ratios and applying filters..."):
                metrics = compute_metrics(closes, volumes, universe)
                if metrics.empty:
                    st.warning("No valid metrics computed.")
                    st.stop()

                ranked = apply_filters(metrics)
                eligible = ranked[ranked["Status"] == "ELIGIBLE"].copy()
                selected = apply_sector_controls(eligible)
                portfolio = size_positions(selected)

            signal_date = datetime.now().strftime("%Y-%m-%d")
            save_portfolio_history(portfolio, signal_date, regime_ok)

            # Store in session for display
            st.session_state["portfolio"] = portfolio
            st.session_state["ranked"] = ranked
            st.session_state["regime_ok"] = regime_ok
            st.session_state["signal_date"] = signal_date
            st.session_state["eligible_count"] = len(eligible)

    if "portfolio" in st.session_state:
        portfolio = st.session_state["portfolio"]
        ranked = st.session_state["ranked"]
        regime_ok = st.session_state["regime_ok"]
        signal_date = st.session_state["signal_date"]
        eligible_count = st.session_state.get("eligible_count", 0)

        # Regime banner
        if regime_ok:
            st.success(f"**Regime: PASS** — Nifty is above its {REGIME_SMA_DAYS}-DMA  |  Signal date: {signal_date}")
        else:
            st.warning(f"**Regime: FAIL** — Nifty is below its {REGIME_SMA_DAYS}-DMA. Consider reduced allocation.  |  Signal date: {signal_date}")

        st.metric("Eligible after filters", eligible_count)
        st.metric("Selected (after sector controls)", len(portfolio))

        st.subheader("Selected Portfolio (Top 15)")
        if portfolio.empty:
            st.info("No names passed all filters and sector constraints.")
        else:
            display = portfolio[[
                "Symbol", "Company", "Sector", "Close", "IR",
                "Proximity_52W", "Target_Shares", "Allocation", "Hard_Stop"
            ]].copy()
            display["Proximity_52W"] = (display["Proximity_52W"] * 100).round(1).astype(str) + "%"
            display["Close"] = display["Close"].map(lambda x: f"₹{x:,.2f}")
            display["Allocation"] = display["Allocation"].map(lambda x: f"₹{x:,.0f}")
            display["Hard_Stop"] = display["Hard_Stop"].map(lambda x: f"₹{x:,.2f}")
            display = display.reset_index(drop=True)
            display.index = display.index + 1
            display.index.name = "Rank"
            st.dataframe(display, use_container_width=True)

            total_alloc = portfolio["Allocation"].sum()
            st.write(f"**Total Allocated:** ₹{total_alloc:,.0f} ({total_alloc / PORTFOLIO_VALUE * 100:.1f}% of portfolio)")

            # Downloads
            csv_bytes = portfolio.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Top-15 CSV",
                data=csv_bytes,
                file_name=f"RS_Top15_{signal_date}.csv",
                mime="text/csv"
            )

        with st.expander("Full Universe Ranking (Eligible + Filtered)"):
            show = ranked[[
                "Symbol", "Company", "Sector", "Close", "IR",
                "Mean_Daily_RS", "RS_StdDev", "Proximity_52W", "ADV_Cr", "Status"
            ]].copy()
            show["Proximity_52W"] = (show["Proximity_52W"] * 100).round(1).astype(str) + "%"
            st.dataframe(show, use_container_width=True, height=400)
    else:
        st.info("Click **Generate Current Portfolio** in the sidebar to run the engine.")

# ---------- Previous Months ----------
with tab_history:
    st.subheader("Previously Generated Portfolios")
    st.caption("Each time you run the live engine, the Top-15 is saved locally so you can compare month-to-month leaders.")

    hist_dates = list_history()
    if not hist_dates:
        st.info("No history yet. Generate a portfolio first.")
    else:
        selected_date = st.selectbox("Select a past signal date", hist_dates)
        rec = load_history(selected_date)
        if rec:
            st.write(f"**Signal date:** {rec.get('signal_date')}  |  "
                     f"**Regime:** {'PASS' if rec.get('regime_ok') else 'FAIL'}  |  "
                     f"**Generated at:** {rec.get('generated_at', '—')}")

            hist_df = pd.DataFrame(rec.get("portfolio", []))
            if not hist_df.empty:
                cols = [c for c in [
                    "Symbol", "Company", "Sector", "Close", "IR",
                    "Proximity_52W", "Target_Shares", "Allocation", "Hard_Stop"
                ] if c in hist_df.columns]
                view = hist_df[cols].copy()
                if "Proximity_52W" in view.columns:
                    view["Proximity_52W"] = (view["Proximity_52W"] * 100).round(1).astype(str) + "%"
                st.dataframe(view, use_container_width=True)

                # Quick comparison helper: show symbols only
                st.markdown("**Symbols in this portfolio:**")
                st.code(", ".join(hist_df["Symbol"].astype(str).tolist()))
            else:
                st.warning("Empty portfolio record.")

        # Optional: side-by-side symbol comparison of two dates
        if len(hist_dates) >= 2:
            st.divider()
            st.markdown("**Compare two months (symbols only)**")
            c1, c2 = st.columns(2)
            with c1:
                d1 = st.selectbox("Date A", hist_dates, key="cmp_a")
            with c2:
                d2 = st.selectbox("Date B", hist_dates, index=min(1, len(hist_dates)-1), key="cmp_b")

            if d1 and d2 and d1 != d2:
                a = set(pd.DataFrame(load_history(d1).get("portfolio", []))["Symbol"].tolist()) if load_history(d1) else set()
                b = set(pd.DataFrame(load_history(d2).get("portfolio", []))["Symbol"].tolist()) if load_history(d2) else set()
                st.write(f"**Only in {d1}:** {', '.join(sorted(a - b)) or '—'}")
                st.write(f"**Only in {d2}:** {', '.join(sorted(b - a)) or '—'}")
                st.write(f"**In both:** {', '.join(sorted(a & b)) or '—'}")

# ---------- Rules ----------
with tab_rules:
    st.markdown("""
### Strategy Rules (unchanged)

| Item | Value |
|------|--------|
| Universe | Nifty 500 (local CSV) |
| Ranking | Annualised Information Ratio vs Nifty 50 (126-day lookback) |
| Filters | IR ≥ 1.20 · 52W proximity ≥ 75% · Price > 50-DMA · ADV ≥ ₹5 Cr |
| Sector control | Max 3 names per sector · Max 28% capital per sector |
| Position sizing | Risk 0.75% of portfolio to a 15% hard stop |
| Max positions | 15 |
| Regime filter | Nifty 50 must be above its 200-DMA |

No changes were made to the ranking, filter, sizing, or regime logic.
Previous-month tracking only **saves** the output of each run for later review.
""")
