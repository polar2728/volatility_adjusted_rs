"""
Volatility-Adjusted Relative Strength Engine (India) - Streamlit App v3
=======================================================================
v3 = v2 (bug fixes, action list, stop status, track record, data-quality panel) plus the
settings that held up in the improvement study (rs_backtest.py --study):

  A. Idle cash is parked in a liquid ETF / overnight fund (the app shows how much).
  D. The tight 15% stop is gone; position size stays at 6% of the portfolio per name
     (before: risk 0.90% / 15% stop = 6%, so size is unchanged).
  F. STOP = 30-WEEK SMA (this version): a name is sold when its close falls below its 30-week
     (150-session) average, and is only bought while it closes above it. The level moves with the
     average. NOTE: this exact stop is NEW and is not covered by the study numbers below (those
     tested a fixed 30% stop). Test it with:  python rs_backtest.py --market india --study --stack AFB
  B. (optional, sidebar, default OFF) signal = average of the 126-day and 252-day IR.
  Unchanged: filters, sector caps, Top-15, hard regime switch (Nifty > 200-DMA else cash).

Study evidence (after costs and tax, backtest with survivorship bias - see the Data & Rules tab):
  India 2010-26: 16.9% -> 21.1% a year with A+D; max drawdown -41.9% -> -35.6%.
  India 2018-26 and US 2018-26: A and D improved results in every sub-period as well.
Months saved by v2 keep their original 15% stop in the track record and stop status.

REVIEW NOTES - bugs fixed vs v1
  1. MAX_SECTOR_CAPITAL was never enforced (sector_capital was never updated).
  2. A universe CSV with no Sector column made every stock "Unknown" -> portfolio capped at 3 names.
     Blank/NaN sectors were also never counted.  Unknown sectors are now uncapped (with a warning).
  3. A stock too expensive for the position size got 0 shares but still used a Top-15 slot.
  4. Suspended / stale stocks were ranked on months-old prices.  Now skipped.
  5. Signal date and month key came from the clock, not the data (a 1 Dec run on 30 Nov data was
     filed under December; a run during market hours used an unfinished candle).  Now taken from
     the last completed benchmark bar.
  6. yfinance downloads failed silently for some tickers, shrinking the universe unnoticed.
     Now chunked, retried, and the coverage is reported.
  7. ADV used volume and price series that were not aligned on dates.
  8. History: empty result left a stale file; non-atomic writes; relative paths broke when launched
     from another folder; a stale run could overwrite a newer record.
  9. Regime FAIL still showed a full "buy" list; the backtest goes to cash.  Now a sidebar switch
     (default: cash, same as the backtest).
 10. "DUMMY..." placeholder rows in the NSE CSV and duplicate Sector/Industry columns.
"""

import io
import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION - strategy parameters identical to v1
# ============================================================
PORTFOLIO_VALUE_DEFAULT = 5_000_000          # Rs (editable in the sidebar)
MAX_POSITIONS         = 15
LOOKBACK_DAYS         = 126                  # ~6 months for IR
MIN_IR                = 1.20
MIN_52W_PROXIMITY     = 0.75
MIN_ADV_CR            = 5.0                  # Rs crore, 20-day average traded value
SMA_FILTER_DAYS       = 50
POSITION_WEIGHT       = 0.06                 # fixed 6% of portfolio per name (v2: 0.90% risk / 15% stop = 6%)
STOP_SMA_WEEKS        = 30                   # trend stop: close below the 30-week average
STOP_SMA_DAYS         = STOP_SMA_WEEKS * 5   # daily stand-in for the weekly average (150 sessions)
HARD_STOP_PCT         = 0.30                 # fixed-% stop of months saved by the earlier v3 (v2 used 15%)
LEGACY_STOP_PCT       = 0.15                 # stop of months saved by v2 (no 'stop_pct' in the record)
BLEND_LOOKBACKS       = (126, 252)           # optional signal: average IR over these windows
CASH_YIELD            = 0.055                # yield assumed on idle cash in the study (liquid ETF / overnight fund)
LIQUID_ETF            = "LIQUIDBEES"
MAX_PER_SECTOR        = 3
MAX_SECTOR_CAPITAL    = 0.28
REGIME_SMA_DAYS       = 200
BENCHMARK             = "^NSEI"
DATA_PERIOD           = "2y"
CSV_NAME              = "ind_nifty500list.csv"

# data-quality settings (new)
MAX_STALE_BARS        = 5                    # skip a stock whose last bar is >5 sessions behind the index
MIN_COVERAGE_WARN     = 0.90                 # warn if fewer than 90% of universe symbols downloaded
DOWNLOAD_CHUNK        = 75
DOWNLOAD_RETRIES      = 2
CACHE_TTL_SEC         = 1800
MARKET_FINAL_HHMM     = (15, 45)             # before this (IST) today's bar is treated as unfinished
IST = ZoneInfo("Asia/Kolkata")
APP_VERSION           = 3
UNKNOWN_SECTORS       = {"", "unknown", "nan", "none", "-"}

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()


def _find_history_dir() -> Path:
    env = os.environ.get("RS_HISTORY_DIR")
    if env:
        p = Path(env)
    elif (Path.cwd() / "portfolio_history").exists():      # keeps v1 history working
        p = Path.cwd() / "portfolio_history"
    else:
        p = BASE_DIR / "portfolio_history"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _find_csv() -> Path:
    for p in (Path.cwd() / CSV_NAME, BASE_DIR / CSV_NAME):
        if p.exists():
            return p
    return Path.cwd() / CSV_NAME


HISTORY_DIR = _find_history_dir()
CSV_PATH = _find_csv()


# ============================================================
# SMALL HELPERS
# ============================================================
def inr(x) -> str:
    """Indian digit grouping: 12,34,567."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    neg = x < 0
    s = str(int(round(abs(x))))
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if neg else "") + "₹" + s


def pct(x, d=1) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def month_key(dt=None) -> str:
    if dt is None:
        dt = datetime.now(IST)
    if isinstance(dt, str):
        dt = datetime.strptime(dt[:10], "%Y-%m-%d")
    return dt.strftime("%Y-%m")


def is_unknown_sector(s) -> bool:
    return str(s).strip().lower() in UNKNOWN_SECTORS


# ============================================================
# UNIVERSE
# ============================================================
def load_universe(src) -> pd.DataFrame:
    """src = path or file-like. Needs a Symbol column; Company and Sector/Industry optional."""
    df = pd.read_csv(src)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n.lower() in low:
                return low[n.lower()]
        return None

    c_sym = pick("Symbol")
    if c_sym is None:
        raise ValueError("CSV needs a 'Symbol' column")
    c_comp = pick("Company Name", "Company", "NAME OF COMPANY")
    c_sec = pick("Sector", "Industry")

    out = pd.DataFrame({
        "Symbol": df[c_sym].astype(str).str.replace(".NS", "", regex=False).str.strip(),
        "Company": df[c_comp].astype(str).str.strip() if c_comp else df[c_sym].astype(str),
        "Sector": df[c_sec].astype(str).str.strip() if c_sec else "Unknown",
    })
    out.loc[out["Sector"].map(is_unknown_sector), "Sector"] = "Unknown"
    out = out[(out["Symbol"] != "") & (out["Symbol"].str.lower() != "nan")]
    out = out[~out["Symbol"].str.upper().str.startswith("DUMMY")]      # NSE placeholder rows
    return out.drop_duplicates("Symbol").reset_index(drop=True)


# ============================================================
# DATA DOWNLOAD (chunked, retried, coverage-reported)
# ============================================================
def _norm_series(s: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = s.copy()
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def parse_download(data, tickers, min_rows):
    closes, volumes = {}, {}
    if data is None or len(data) == 0:
        return closes, volumes
    multi = isinstance(data.columns, pd.MultiIndex)
    present = set(data.columns.get_level_values(0)) if multi else set()
    for t in tickers:
        try:
            if multi:
                if t not in present:
                    continue
                df = data[t]
            else:
                df = data
            df = df.dropna(subset=["Close"])
            if len(df) < min_rows:
                continue
            closes[t] = _norm_series(df["Close"].astype(float))
            vol = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)
            volumes[t] = _norm_series(vol.fillna(0).astype(float))
        except Exception:
            continue
    return closes, volumes


def fetch_all(symbols, period, min_rows, chunk=DOWNLOAD_CHUNK, retries=DOWNLOAD_RETRIES):
    tickers = [BENCHMARK] + sorted({s + ".NS" for s in symbols})
    closes, volumes = {}, {}
    pending = tickers
    for attempt in range(retries + 1):
        if not pending:
            break
        if attempt:
            time.sleep(1.5)
        for i in range(0, len(pending), chunk):
            part = pending[i:i + chunk]
            try:
                data = yf.download(part, period=period, group_by="ticker", auto_adjust=True,
                                   threads=True, progress=False)
            except Exception:
                continue
            c, v = parse_download(data, part, min_rows)
            closes.update(c)
            volumes.update(v)
        pending = [t for t in tickers if t not in closes]
    missing = [t[:-3] for t in pending if t != BENCHMARK]
    return closes, volumes, missing


@st.cache_data(ttl=CACHE_TTL_SEC, show_spinner=False)
def fetch_cached(symbols: tuple, period: str, min_rows: int):
    return fetch_all(list(symbols), period, min_rows)


def drop_unfinished_bar(closes: dict, volumes: dict, now=None):
    """If today's candle is still forming (before ~15:45 IST), drop it. Returns new dicts."""
    now = now or datetime.now(IST)
    today = pd.Timestamp(now.date())
    unfinished = now.weekday() < 5 and (now.hour, now.minute) < MARKET_FINAL_HHMM
    dropped = False
    c2, v2 = {}, {}
    for t, s in closes.items():
        if unfinished and len(s) and s.index[-1] >= today:
            s = s.iloc[:-1]
            dropped = True
        c2[t] = s
    for t, s in volumes.items():
        if unfinished and len(s) and s.index[-1] >= today:
            s = s.iloc[:-1]
        v2[t] = s
    return c2, v2, dropped


# ============================================================
# STRATEGY (same rules as v1)
# ============================================================
def compute_metrics(closes: dict, volumes: dict, universe: pd.DataFrame, blend: bool = False):
    bench = closes.get(BENCHMARK)
    if bench is None or bench.empty:
        raise ValueError("Benchmark data missing")
    diag = {"no_data": 0, "short": 0, "stale": 0, "flat": 0, "ok": 0}
    results = []

    for row in universe.itertuples(index=False):
        ticker = row.Symbol + ".NS"
        raw = closes.get(ticker)
        if raw is None or raw.dropna().empty:
            diag["no_data"] += 1
            continue
        price = raw.dropna()
        if int((bench.index > price.index[-1]).sum()) > MAX_STALE_BARS:
            diag["stale"] += 1                                  # suspended / not updating
            continue

        common_idx = price.index.intersection(bench.index)
        if len(common_idx) < (BLEND_LOOKBACKS[1] if blend else LOOKBACK_DAYS) + 10:
            diag["short"] += 1
            continue
        price, b = price.loc[common_idx], bench.loc[common_idx]

        stock_ret, bench_ret = price.pct_change().dropna(), b.pct_change().dropna()
        common = stock_ret.index.intersection(bench_ret.index)
        stock_ret, bench_ret = stock_ret.loc[common], bench_ret.loc[common]
        if len(stock_ret) < LOOKBACK_DAYS:
            diag["short"] += 1
            continue
        rs = stock_ret.iloc[-LOOKBACK_DAYS:] - bench_ret.iloc[-LOOKBACK_DAYS:]
        mean_rs, std_rs = rs.mean(), rs.std()
        if std_rs == 0 or np.isnan(std_rs):
            diag["flat"] += 1
            continue
        ir = ir126 = (mean_rs / std_rs) * np.sqrt(252)
        ir252 = np.nan
        if blend:                                              # optional: average of the 126- and 252-day IR
            if len(stock_ret) < BLEND_LOOKBACKS[1]:
                diag["short"] += 1
                continue
            rs2 = stock_ret.iloc[-BLEND_LOOKBACKS[1]:] - bench_ret.iloc[-BLEND_LOOKBACKS[1]:]
            if rs2.std() == 0 or np.isnan(rs2.std()):
                diag["flat"] += 1
                continue
            ir252 = (rs2.mean() / rs2.std()) * np.sqrt(252)
            ir = (ir126 + ir252) / 2

        high_52w = price.iloc[-252:].max()
        last = float(price.iloc[-1])
        prox = last / high_52w if high_52w > 0 else 0
        above_sma = bool(last > price.rolling(SMA_FILTER_DAYS).mean().iloc[-1])
        sma30w = price.rolling(STOP_SMA_DAYS).mean().iloc[-1]
        above_30w = bool(last > sma30w) if not np.isnan(sma30w) else False

        vol = volumes.get(ticker)                               # aligned on the same dates (v1 was not)
        if vol is not None:
            v = vol.reindex(price.index).iloc[-20:]
            adv = float((v * price.iloc[-20:]).mean() / 1e7)
            adv = 0.0 if np.isnan(adv) else adv
        else:
            adv = 0.0

        diag["ok"] += 1
        results.append({
            "Symbol": row.Symbol, "Company": row.Company, "Sector": row.Sector,
            "Close": round(last, 2), "IR": round(float(ir), 4),
            "IR_126": round(float(ir126), 4), "IR_252": (round(float(ir252), 4) if blend else None),
            "Mean_Daily_RS": round(float(mean_rs), 6), "RS_StdDev": round(float(std_rs), 6),
            "Proximity_52W": round(float(prox), 3), "Above_SMA": above_sma,
            "ADV_Cr": round(adv, 2), "Above_30W": above_30w,
            "Stop_Level": (round(float(sma30w), 2) if not np.isnan(sma30w) else None),
        })
    return pd.DataFrame(results), diag


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    mask = ((df["IR"] >= MIN_IR) & (df["Proximity_52W"] >= MIN_52W_PROXIMITY)
            & (df["Above_SMA"]) & (df["Above_30W"]) & (df["ADV_Cr"] >= MIN_ADV_CR))
    df = df.copy()
    df["Status"] = np.where(mask, "ELIGIBLE", "FILTERED")
    return df.sort_values("IR", ascending=False).reset_index(drop=True)


def size_positions(df: pd.DataFrame, pv: float) -> pd.DataFrame:
    """Fixed POSITION_WEIGHT of the portfolio per name (6%), capped at 1/MAX_POSITIONS."""
    if df.empty:
        return df
    df = df.copy()
    w = min(POSITION_WEIGHT, 1.0 / MAX_POSITIONS)
    shares = []
    for close in df["Close"]:
        qty = int(pv * w / close) if close > 0 else 0
        shares.append(max(qty, 0))
    df["Target_Shares"] = shares
    df["Allocation"] = (df["Target_Shares"] * df["Close"]).round(0)
    df["Weight"] = df["Allocation"] / pv
    return df


def select_portfolio(eligible: pd.DataFrame, pv: float):
    """Sector name cap + sector capital cap + max positions. Returns (portfolio, skipped list)."""
    if eligible.empty:
        return pd.DataFrame(), []
    sized = size_positions(eligible.sort_values("IR", ascending=False), pv)
    selected, skipped = [], []
    count, cap_used = {}, {}
    for _, r in sized.iterrows():
        if len(selected) >= MAX_POSITIONS:
            if len(skipped) < 60:
                skipped.append({"Symbol": r["Symbol"], "IR": r["IR"], "Reason": f"Top-{MAX_POSITIONS} already full"})
            continue
        if r["Target_Shares"] <= 0:
            skipped.append({"Symbol": r["Symbol"], "IR": r["IR"], "Reason": "Share price too high for position size (0 shares)"})
            continue
        sec = r["Sector"]
        if not is_unknown_sector(sec):
            if count.get(sec, 0) >= MAX_PER_SECTOR:
                skipped.append({"Symbol": r["Symbol"], "IR": r["IR"], "Reason": f"Sector cap: {MAX_PER_SECTOR} names in {sec}"})
                continue
            if cap_used.get(sec, 0.0) + r["Allocation"] > MAX_SECTOR_CAPITAL * pv:
                skipped.append({"Symbol": r["Symbol"], "IR": r["IR"], "Reason": f"Sector capital cap {MAX_SECTOR_CAPITAL:.0%} in {sec}"})
                continue
            count[sec] = count.get(sec, 0) + 1
            cap_used[sec] = cap_used.get(sec, 0.0) + r["Allocation"]
        selected.append(r)
    port = pd.DataFrame(selected).reset_index(drop=True)
    if not port.empty:
        port.insert(0, "Rank", np.arange(1, len(port) + 1))
    return port, skipped


def check_regime(bench: pd.Series):
    if bench is None or len(bench) < REGIME_SMA_DAYS:
        return True, {"close": np.nan, "sma": np.nan, "gap": np.nan, "note": "insufficient data - assumed PASS"}
    sma, last = float(bench.rolling(REGIME_SMA_DAYS).mean().iloc[-1]), float(bench.iloc[-1])
    return bool(last > sma), {"close": last, "sma": sma, "gap": last / sma - 1}


# ============================================================
# HISTORY (atomic writes, data-date month keys)
# ============================================================
def _records_json(df: pd.DataFrame) -> list:
    return [] if df is None or df.empty else json.loads(df.to_json(orient="records"))


def list_history_months() -> list:
    months = set()
    for f in HISTORY_DIR.glob("portfolio_*.json"):
        key = f.stem.replace("portfolio_", "")
        if len(key) in (7, 10):
            months.add(key[:7])
    return sorted(months, reverse=True)


def load_history_month(month: str) -> dict:
    path = HISTORY_DIR / f"portfolio_{month}.json"
    if not path.exists():
        cands = sorted(HISTORY_DIR.glob(f"portfolio_{month}-*.json"), reverse=True)   # legacy daily files
        if not cands:
            return {}
        path = cands[0]
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    rec.setdefault("month", month)
    return rec


def load_all_records() -> list:
    """All saved months, oldest first."""
    return [r for r in (load_history_month(m) for m in sorted(list_history_months())) if r]


def save_history(rec: dict) -> str:
    """Returns 'saved' or 'kept-newer'. Writes atomically."""
    path = HISTORY_DIR / f"portfolio_{rec['month']}.json"
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if str(old.get("signal_date", ""))[:10] > str(rec["signal_date"])[:10]:
                return "kept-newer"
        except Exception:
            pass
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return "saved"


def delete_history_month(month: str) -> bool:
    deleted = False
    p = HISTORY_DIR / f"portfolio_{month}.json"
    if p.exists():
        p.unlink()
        deleted = True
    for q in HISTORY_DIR.glob(f"portfolio_{month}-*.json"):
        q.unlink()
        deleted = True
    return deleted


def is_deployed(rec: dict, cash_on_fail: bool) -> bool:
    return bool(rec.get("regime_ok", True)) or not cash_on_fail


# ============================================================
# POSITIONS, ACTIONS, STOP STATUS
# ============================================================
def open_positions_from_history(records: list, cash_on_fail: bool) -> dict:
    """Replay saved months (oldest first). A name stays open while it keeps being selected;
    continuing names are not re-traded (same as the backtest default)."""
    pos = {}
    for rec in records:
        if not is_deployed(rec, cash_on_fail):
            pos = {}
            continue
        names = {r["Symbol"]: r for r in rec.get("portfolio", [])}
        pos = {s: p for s, p in pos.items() if s in names}
        for s, r in names.items():
            if s not in pos:
                pos[s] = {"Symbol": s, "Company": r.get("Company", s), "Sector": r.get("Sector", ""),
                          "Entry_Month": rec["month"], "Entry_Date": str(rec.get("signal_date"))[:10],
                          "Entry_Close": r.get("Close"), "Shares": int(r.get("Target_Shares", 0)),
                          "Stop_Mode": rec.get("stop_mode", "pct"), "Stop_Pct": float(rec.get("stop_pct", LEGACY_STOP_PCT))}
    return pos


def positions_status(pos: dict, closes: dict, as_of) -> pd.DataFrame:
    """Live status vs the hard stop. Entry price is read from the same adjusted series as today's
    price, so splits/bonuses cannot fake a loss."""
    rows = []
    for s, p in pos.items():
        ser = closes.get(s + ".NS")
        if ser is None or ser.empty:
            rows.append({**p, "Last": np.nan, "Return": np.nan, "Stop_Level": np.nan, "To_Stop": np.nan,
                         "Stop_Hit_On": None, "Status": "NO DATA"})
            continue
        ed = pd.Timestamp(p["Entry_Date"])
        before = ser[ser.index <= ed]
        entry = float(before.iloc[-1]) if len(before) else float(ser.iloc[0])
        path = ser[(ser.index > ed) & (ser.index <= as_of)]
        last = float(path.iloc[-1]) if len(path) else entry
        if p.get("Stop_Mode", "pct") == "sma":                         # 30-week SMA trend stop (moves with the average)
            sma = ser.rolling(STOP_SMA_DAYS).mean()
            cur = sma[sma.index <= as_of].dropna()
            level = float(cur.iloc[-1]) if len(cur) else np.nan
            below = path[path < sma.reindex(path.index)]
            hit = below
        else:
            level = entry * (1 - p.get("Stop_Pct", HARD_STOP_PCT))
            hit = path[path <= level]
        hit_on = hit.index[0].date().isoformat() if len(hit) else None
        rows.append({**p, "Entry_Adj": entry, "Last": last, "Return": last / entry - 1,
                     "Stop_Level": level, "To_Stop": (last / level - 1 if level == level else np.nan), "Stop_Hit_On": hit_on,
                     "Status": "STOP HIT" if hit_on else ("NEAR STOP" if (level == level and last / level - 1 < 0.05) else "OK")})
    return pd.DataFrame(rows)


def build_actions(cur: pd.DataFrame, positions: dict, deployed: bool, stopped: dict) -> pd.DataFrame:
    rows = []
    cur_syms = set(cur["Symbol"]) if (deployed and not cur.empty) else set()
    if deployed and not cur.empty:
        for r in cur.itertuples(index=False):
            if r.Symbol in stopped:
                act, sh, note = "RE-ENTER", r.Target_Shares, f"stopped out {stopped[r.Symbol]}, back in Top-15"
            elif r.Symbol in positions:
                act, sh, note = "HOLD", positions[r.Symbol]["Shares"], f"held since {positions[r.Symbol]['Entry_Month']}"
            else:
                act, sh, note = "BUY", r.Target_Shares, "new entry"
            rows.append({"Action": act, "Rank": r.Rank, "Symbol": r.Symbol, "Company": r.Company, "Sector": r.Sector,
                         "Shares": int(sh), "Price": r.Close, "Value": float(sh) * r.Close,
                         "Stop": getattr(r, "Stop_Level", getattr(r, "Hard_Stop", np.nan)), "Note": note})
    for s, p in positions.items():
        if s in cur_syms:
            continue
        if s in stopped:
            rows.append({"Action": "ALREADY STOPPED", "Rank": np.nan, "Symbol": s, "Company": p["Company"],
                         "Sector": p["Sector"], "Shares": 0, "Price": np.nan, "Value": 0.0, "Stop": np.nan,
                         "Note": f"stop hit {stopped[s]}; position should already be closed"})
        else:
            rows.append({"Action": "SELL", "Rank": np.nan, "Symbol": s, "Company": p["Company"],
                         "Sector": p["Sector"], "Shares": int(p["Shares"]), "Price": np.nan, "Value": np.nan,
                         "Stop": np.nan, "Note": f"left Top-15 (held since {p['Entry_Month']})"})
    if not rows:
        return pd.DataFrame()
    order = {"SELL": 0, "ALREADY STOPPED": 1, "BUY": 2, "RE-ENTER": 3, "HOLD": 4}
    df = pd.DataFrame(rows)
    return df.assign(_o=df["Action"].map(order)).sort_values(["_o", "Rank"]).drop(columns="_o").reset_index(drop=True)


# ============================================================
# TRACK RECORD (saved months, gross of costs and tax)
# ============================================================
def evaluate_period(rows: list, start, end, closes: dict, pv: float, stop_on: bool, stop_pct: float = HARD_STOP_PCT, stop_mode: str = "pct"):
    out, port_ret = [], 0.0
    for r in rows:
        s = closes.get(r["Symbol"] + ".NS")
        w = float(r.get("Allocation", 0)) / pv
        if s is None or s.empty or not len(s[s.index <= start]):
            out.append({"Symbol": r["Symbol"], "Weight": w, "Return": np.nan, "Result": "NO DATA", "Exit_On": None})
            continue
        entry = float(s[s.index <= start].iloc[-1])
        path = s[(s.index > start) & (s.index <= end)]
        if stop_mode == "sma":
            hit = path[path < s.rolling(STOP_SMA_DAYS).mean().reindex(path.index)]
        else:
            hit = path[path <= entry * (1 - stop_pct)]
        if stop_on and len(hit):
            ret, res, ex = float(hit.iloc[0]) / entry - 1, "STOPPED", hit.index[0].date().isoformat()
        else:
            ret = (float(path.iloc[-1]) / entry - 1) if len(path) else 0.0
            res, ex = "Held", None
        port_ret += w * ret
        out.append({"Symbol": r["Symbol"], "Weight": w, "Return": ret, "Result": res, "Exit_On": ex})
    return port_ret, out


def track_record(records: list, closes: dict, cash_on_fail: bool, stop_on: bool, default_pv: float):
    bench = closes.get(BENCHMARK)
    if bench is None or bench.empty:
        return pd.DataFrame(), {}
    last_date = bench.index[-1]
    recs = [r for r in records if r.get("signal_date")]
    rows, detail = [], {}
    for i, rec in enumerate(recs):
        start = pd.Timestamp(str(rec["signal_date"])[:10])
        end = pd.Timestamp(str(recs[i + 1]["signal_date"])[:10]) if i + 1 < len(recs) else last_date
        if end <= start:
            continue
        pv = float(rec.get("portfolio_value", default_pv))
        deployed = is_deployed(rec, cash_on_fail)
        if deployed and rec.get("portfolio"):
            pr, det = evaluate_period(rec["portfolio"], start, end, closes, pv, stop_on, float(rec.get("stop_pct", LEGACY_STOP_PCT)), rec.get("stop_mode", "pct"))
        else:
            pr, det = 0.0, []
        b0, b1 = bench[bench.index <= start], bench[bench.index <= end]
        br = float(b1.iloc[-1] / b0.iloc[-1] - 1) if len(b0) and len(b1) else np.nan
        rows.append({"Month": rec["month"], "Start": start.date(), "End": end.date(),
                     "Status": "Invested" if deployed and rec.get("portfolio") else "Cash",
                     "Names": len(rec.get("portfolio", [])) if deployed else 0,
                     "Invested": sum(d["Weight"] for d in det),
                     "Stops": sum(d["Result"] == "STOPPED" for d in det),
                     "Strategy": pr, "Nifty": br, "Excess": pr - br,
                     "Open": end == last_date and (i + 1 == len(recs))})
        detail[rec["month"]] = det
    return pd.DataFrame(rows), detail


# ============================================================
# SESSION RESULT BUILDERS
# ============================================================
def res_from_record(rec: dict) -> dict:
    pf = pd.DataFrame(rec.get("portfolio", []))
    if not pf.empty and "Rank" not in pf.columns:
        pf.insert(0, "Rank", np.arange(1, len(pf) + 1))
    return {"portfolio": pf, "ranked": pd.DataFrame(), "regime_ok": bool(rec.get("regime_ok", True)),
            "regime": rec.get("regime", {}), "signal_date": rec.get("signal_date"),
            "month": rec.get("month"), "pv": float(rec.get("portfolio_value", PORTFOLIO_VALUE_DEFAULT)),
            "eligible_count": rec.get("eligible_count"), "diag": rec.get("diagnostics", {}),
            "skipped": rec.get("skipped", []), "pos_status": pd.DataFrame(), "from_history": True,
            "blend": bool(rec.get("blend", False)), "stop_pct": float(rec.get("stop_pct", LEGACY_STOP_PCT)),
            "stop_mode": rec.get("stop_mode", "pct")}


def run_engine(universe: pd.DataFrame, pv: float, cash_on_fail: bool, status, blend: bool = False, as_of=None):
    symbols = tuple(universe["Symbol"].tolist())
    status.write(f"Downloading {len(symbols)} symbols (cached for {CACHE_TTL_SEC // 60} min)...")
    closes, volumes, missing = fetch_cached(symbols, DATA_PERIOD, (BLEND_LOOKBACKS[1] if blend else LOOKBACK_DAYS) + 30)
    if BENCHMARK not in closes:
        raise RuntimeError("Benchmark (^NSEI) data missing - Yahoo may be rate-limiting; try again shortly.")
    if as_of is not None:                                  # reproduce a past signal (e.g. a missed month-end)
        cut = pd.Timestamp(as_of)
        closes = {t: s[s.index <= cut] for t, s in closes.items()}
        volumes = {t: s[s.index <= cut] for t, s in volumes.items()}
        closes = {t: s for t, s in closes.items() if len(s)}
        volumes = {t: s for t, s in volumes.items() if len(s)}
        dropped = False
        if BENCHMARK not in closes:
            raise RuntimeError("No benchmark data on or before the chosen date.")
    else:
        closes, volumes, dropped = drop_unfinished_bar(closes, volumes)
    bench = closes[BENCHMARK]
    signal_ts = bench.index[-1]
    signal_date = signal_ts.date().isoformat()

    status.write("Computing information ratios and filters...")
    regime_ok, regime = check_regime(bench)
    metrics, diag = compute_metrics(closes, volumes, universe, blend)
    if metrics.empty:
        raise RuntimeError("No valid metrics computed (check the universe file and data download).")
    ranked = apply_filters(metrics)
    eligible = ranked[ranked["Status"] == "ELIGIBLE"]
    portfolio, skipped = select_portfolio(eligible, pv)

    diag.update({"universe": len(universe), "downloaded": len(universe) - len(missing),
                 "missing": missing, "unfinished_bar_dropped": dropped,
                 "all_unknown_sector": bool(universe["Sector"].map(is_unknown_sector).all())})

    month = month_key(signal_date)
    positions = open_positions_from_history([r for r in load_all_records() if r["month"] < month], cash_on_fail)
    pos_status = positions_status(positions, closes, signal_ts)

    rec = {"app_version": APP_VERSION, "stop_mode": "sma", "stop_sma_days": STOP_SMA_DAYS, "position_weight": POSITION_WEIGHT, "blend": bool(blend),
           "month": month, "signal_date": signal_date, "regime_ok": regime_ok,
           "regime": regime, "portfolio_value": pv, "eligible_count": int(len(eligible)),
           "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
           "diagnostics": diag, "skipped": skipped[:40], "portfolio": _records_json(portfolio)}
    outcome = save_history(rec)
    return {"portfolio": portfolio, "ranked": ranked, "regime_ok": regime_ok, "regime": regime,
            "signal_date": signal_date, "month": month, "pv": pv, "eligible_count": len(eligible), "blend": bool(blend),
            "diag": diag, "skipped": skipped, "pos_status": pos_status, "from_history": False,
            "save_outcome": outcome}


# ============================================================
# UI
# ============================================================
def render_current(cash_on_fail: bool):
    res = st.session_state.get("res")
    if not res:
        st.info("No portfolio yet. Click **Generate / Refresh Current Portfolio** in the sidebar.")
        return
    pf, ranked, pv = res["portfolio"], res["ranked"], res["pv"]
    regime_ok, rg, diag = res["regime_ok"], res.get("regime", {}) or {}, res.get("diag", {}) or {}
    deployed = regime_ok or not cash_on_fail
    tag = "  *(loaded from saved month)*" if res.get("from_history") else ""

    detail = ""
    if rg.get("sma") == rg.get("sma") and rg.get("sma") is not None:
        detail = f" Nifty {rg['close']:,.0f} vs {REGIME_SMA_DAYS}-DMA {rg['sma']:,.0f} ({rg['gap'] * 100:+.1f}%)."
    if regime_ok:
        st.success(f"**Regime: PASS** - data as of {res['signal_date']}.{detail}{tag}")
    elif cash_on_fail:
        st.error(f"**Regime: FAIL - stay in cash.**{detail} Data as of {res['signal_date']}. "
                 f"The list below is what the ranking would hold; it is **not actionable** while the regime fails.{tag}")
    else:
        st.warning(f"**Regime: FAIL** (cash switch is off in the sidebar).{detail} Data as of {res['signal_date']}.{tag}")

    if res.get("save_outcome") == "kept-newer":
        st.warning("A newer record already exists for this month, so it was not overwritten (data looked older).")
    if diag.get("all_unknown_sector"):
        st.warning("The universe file has no usable Sector/Industry column, so sector caps are NOT applied.")
    if diag.get("universe") and diag.get("downloaded", 0) / max(diag["universe"], 1) < MIN_COVERAGE_WARN:
        st.warning(f"Only {diag['downloaded']} of {diag['universe']} symbols downloaded - ranking is based on a partial "
                   f"universe. Click Refresh again (see the Data & Rules tab for the missing list).")
    if diag.get("unfinished_bar_dropped"):
        st.caption("Today's unfinished candle was ignored; signals use the last completed session.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible after filters", res["eligible_count"] if res["eligible_count"] is not None else "-")
    c2.metric("Selected", len(pf))
    invested = float(pf["Allocation"].sum()) if not pf.empty else 0.0
    c3.metric("Invested" if deployed else "Target allocation", pct(invested / pv, 1) if deployed else "0% (cash)")
    c4.metric("Month key", res["month"])

    # ---- idle cash (improvement A)
    idle = pv - (invested if deployed else 0.0)
    if idle > 0:
        st.info(f"**Idle cash ≈ {inr(idle)} ({idle / pv * 100:.0f}% of the portfolio).** Park it in a liquid ETF ({LIQUID_ETF}) or an "
                f"overnight fund and sell it to fund purchases. The study assumed {CASH_YIELD:.1%} a year, taxed at your slab; "
                f"this was worth roughly 1.3-1.5 points a year of the improvement. Check the ETF's spread and your own slab first.")
    # ---- action list vs previous month
    records = load_all_records()
    positions = open_positions_from_history([r for r in records if r["month"] < res["month"]], cash_on_fail)
    ps = res.get("pos_status", pd.DataFrame())
    stopped = {}
    if isinstance(ps, pd.DataFrame) and not ps.empty and "Stop_Hit_On" in ps:
        stopped = {r.Symbol: r.Stop_Hit_On for r in ps.itertuples() if r.Stop_Hit_On}
    acts = build_actions(pf, positions, deployed, stopped)
    st.subheader("What to do this month")
    if acts.empty:
        st.info("Nothing to trade." if not positions else "No actions.")
    else:
        if not positions and deployed:
            st.caption("No earlier saved month found, so everything shows as a new BUY.")
        st.dataframe(acts, width="stretch", hide_index=True, column_config={
            "Price": st.column_config.NumberColumn(format="₹%.2f"), "Stop": st.column_config.NumberColumn(format="₹%.2f"),
            "Value": st.column_config.NumberColumn(format="₹%.0f"), "Rank": st.column_config.NumberColumn(format="%d")})
        st.caption("HOLD names are not re-traded (winners run; only exits and entries trade), matching the backtest default. "
                   "Shares shown for HOLD are the original entry quantity.")
        st.download_button("Download action list (CSV)", acts.to_csv(index=False).encode(),
                           file_name=f"RS_actions_{res['signal_date']}.csv", mime="text/csv")

    # ---- stop status
    if isinstance(ps, pd.DataFrame) and not ps.empty:
        st.subheader("Open positions from last month: stop-loss status")
        show = ps[["Symbol", "Company", "Entry_Month", "Entry_Date", "Shares", "Last", "Return", "Stop_Level", "To_Stop",
                   "Stop_Hit_On", "Status"]].copy()
        st.dataframe(show, width="stretch", hide_index=True, column_config={
            "Last": st.column_config.NumberColumn(format="₹%.2f"), "Stop_Level": st.column_config.NumberColumn(format="₹%.2f"),
            "Return": st.column_config.NumberColumn(format="percent"), "To_Stop": st.column_config.NumberColumn(format="percent")})
        n_hit = int((ps["Status"] == "STOP HIT").sum())
        if n_hit:
            st.error(f"{n_hit} position(s) have closed below their stop since entry: below the {STOP_SMA_WEEKS}-week SMA for months saved "
                     f"with the trend stop, or below the fixed stop ({HARD_STOP_PCT:.0%} / {LEGACY_STOP_PCT:.0%}) for older months. "
                     f"The backtest sells at the next open after such a close.")
    elif res.get("from_history") and positions:
        st.caption("Run a live refresh to see stop-loss status of open positions.")

    # ---- portfolio table
    st.subheader(f"Selected Portfolio (Top {MAX_POSITIONS})" + ("" if deployed else " - reference only"))
    if pf.empty:
        st.info("No names passed all filters and sector constraints.")
    else:
        cols = [c for c in ["Rank", "Symbol", "Company", "Sector", "Close", "IR", "Proximity_52W", "ADV_Cr", "Target_Shares",
                            "Allocation", "Weight", "Stop_Level", "Hard_Stop"] if c in pf.columns]
        st.dataframe(pf[cols], width="stretch", hide_index=True, column_config={
            "Close": st.column_config.NumberColumn(format="₹%.2f"), "Hard_Stop": st.column_config.NumberColumn(format="₹%.2f"),
            "Stop_Level": st.column_config.NumberColumn("30W SMA (stop)", format="₹%.2f"),
            "Allocation": st.column_config.NumberColumn(format="₹%.0f"), "IR": st.column_config.NumberColumn(format="%.2f"),
            "Proximity_52W": st.column_config.NumberColumn("52W prox.", format="percent"),
            "Weight": st.column_config.NumberColumn(format="percent"), "ADV_Cr": st.column_config.NumberColumn("ADV (Cr)", format="%.1f")})
        st.write(f"**Total allocated:** {inr(invested)} ({invested / pv * 100:.1f}% of {inr(pv)})")
        sec = pf.groupby("Sector")["Allocation"].sum().sort_values(ascending=False) / pv
        st.caption("Sector exposure (share of portfolio)")
        st.bar_chart(sec)
        st.download_button("Download Top-15 CSV", pf.to_csv(index=False).encode(),
                           file_name=f"RS_Top15_{res['signal_date']}.csv", mime="text/csv")

    if res.get("skipped"):
        with st.expander("Eligible names that were not selected, and why"):
            st.dataframe(pd.DataFrame(res["skipped"]), width="stretch", hide_index=True)
    if isinstance(ranked, pd.DataFrame) and not ranked.empty:
        with st.expander("Full universe ranking (eligible + filtered)"):
            cols_wanted = [
                "Symbol", "Company", "Sector", "Close", "IR", "Mean_Daily_RS", "RS_StdDev",
                "Proximity_52W", "Above_SMA", "Above_30W", "ADV_Cr", "Status",
            ]
            show = ranked[[c for c in cols_wanted if c in ranked.columns]]
            st.dataframe(show, width="stretch", height=400, hide_index=True)


def render_track(cash_on_fail: bool, pv_default: float):
    st.subheader("Track record of saved months")
    st.caption("Each saved month is bought at its signal-date close at the saved weights and held to the next saved month "
               "(the latest one to today). **Gross of fees, slippage and tax** - use the backtest for after-tax numbers. "
               "Returns come from one dividend/split-adjusted price series, so corporate actions cannot distort them.")
    records = [r for r in load_all_records() if r.get("signal_date")]
    if len(records) < 1:
        st.info("Save at least one month first.")
        return
    months = [r["month"] for r in records]
    if len(months) > 1 and any(pd.Period(a) + 1 != pd.Period(b) for a, b in zip(months, months[1:])):
        st.warning("Some months are missing from history, so some periods span more than one month.")
    stop_on = st.checkbox(f"Apply each month's stop ({STOP_SMA_WEEKS}-week SMA for new months, fixed {HARD_STOP_PCT:.0%} / {LEGACY_STOP_PCT:.0%} for older ones; exit at the close of the breach day)", value=True, key="trk_stop")
    if st.button("Compute track record"):
        first = pd.Timestamp(str(records[0]["signal_date"])[:10])
        yrs = (pd.Timestamp.now() - first).days / 365.25
        period = "2y" if yrs < 1.8 else ("5y" if yrs < 4.8 else "10y")
        syms = tuple(sorted({r["Symbol"] for rec in records for r in rec.get("portfolio", [])}))
        with st.spinner("Downloading prices for every name ever selected..."):
            closes, _, missing = fetch_cached(syms, period, 2)
        if BENCHMARK not in closes:
            st.error("Benchmark data missing; try again shortly.")
            return
        closes, _, _ = drop_unfinished_bar(closes, {})
        st.session_state["track"] = (track_record(records, closes, cash_on_fail, stop_on, pv_default), missing)
    if "track" not in st.session_state:
        return
    (tbl, detail), missing = st.session_state["track"]
    if tbl.empty:
        st.info("Nothing to evaluate yet (need a signal date earlier than the latest data).")
        return
    if missing:
        st.warning("No price data for: " + ", ".join(missing[:20]) + " (counted as 0% return).")
    eq = pd.DataFrame({"Strategy": (1 + tbl["Strategy"]).cumprod() * 100, "Nifty 50": (1 + tbl["Nifty"].fillna(0)).cumprod() * 100})
    eq.index = pd.to_datetime(tbl["End"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Strategy (gross)", pct(eq["Strategy"].iloc[-1] / 100 - 1))
    c2.metric("Nifty 50", pct(eq["Nifty 50"].iloc[-1] / 100 - 1))
    c3.metric("Months beating Nifty", f"{int((tbl['Excess'] > 0).sum())} of {len(tbl)}")
    c4.metric("Stop-outs", int(tbl["Stops"].sum()))
    st.line_chart(eq)
    st.dataframe(tbl, width="stretch", hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ["Invested", "Strategy", "Nifty", "Excess"]})
    pick = st.selectbox("Month detail", tbl["Month"].tolist(), index=len(tbl) - 1)
    det = pd.DataFrame(detail.get(pick, []))
    if det.empty:
        st.caption("Cash that month (regime fail) or no data.")
    else:
        st.dataframe(det.sort_values("Return", ascending=False), width="stretch", hide_index=True, column_config={
            "Weight": st.column_config.NumberColumn(format="percent"), "Return": st.column_config.NumberColumn(format="percent")})


def render_history(cash_on_fail: bool):
    st.subheader("Month-end portfolios")
    st.caption("One record per calendar month of the **data date**. Re-running in the same month overwrites it unless the "
               "existing record has newer data.")
    months = list_history_months()
    if not months:
        st.info("No history yet. Generate a portfolio first.")
        return
    sel = st.selectbox("Select month", months, index=0, format_func=lambda m: f"{m}  (latest)" if m == months[0] else m)
    rec = load_history_month(sel)
    if rec:
        st.write(f"**Month:** {rec.get('month', sel)}  |  **Data date:** {rec.get('signal_date', '-')}  |  "
                 f"**Regime:** {'PASS' if rec.get('regime_ok', True) else 'FAIL'}  |  **Generated:** {rec.get('generated_at', '-')}")
        hdf = pd.DataFrame(rec.get("portfolio", []))
        if hdf.empty:
            st.warning("This month's record has no selected names.")
        else:
            cols = [c for c in ["Rank", "Symbol", "Company", "Sector", "Close", "IR", "Proximity_52W", "Target_Shares",
                                "Allocation", "Stop_Level", "Hard_Stop"] if c in hdf.columns]
            st.dataframe(hdf[cols], width="stretch", hide_index=True, column_config={
                "Proximity_52W": st.column_config.NumberColumn(format="percent")})
            st.code(", ".join(hdf["Symbol"].astype(str)))
        if st.button("Show this month on Current Portfolio tab"):
            st.session_state["res"] = res_from_record(rec)
            st.success("Loaded. Switch to the **Current Portfolio** tab.")
        st.divider()
        ok = st.checkbox(f"I understand this will permanently delete {sel}")
        if st.button("Delete this month", disabled=not ok):
            if delete_history_month(sel):
                cur = st.session_state.get("res")
                if cur and cur.get("month") == sel:
                    st.session_state.pop("res", None)
                st.session_state.pop("track", None)
                st.success(f"Deleted {sel}")
                st.rerun()
    if len(months) >= 2:
        st.divider()
        st.markdown("**Compare two months**")
        a, b = st.columns(2)
        m1 = a.selectbox("Month A (newer)", months, key="cmp_a")
        m2 = b.selectbox("Month B (older)", months, index=1, key="cmp_b")
        if m1 != m2:
            A, B = [pd.DataFrame(load_history_month(m).get("portfolio", [])) for m in (m1, m2)]
            sa = set(A["Symbol"]) if not A.empty else set()
            sb = set(B["Symbol"]) if not B.empty else set()
            st.write(f"**New in {m1}:** {', '.join(sorted(sa - sb)) or '-'}")
            st.write(f"**Dropped since {m2}:** {', '.join(sorted(sb - sa)) or '-'}")
            st.write(f"**In both:** {', '.join(sorted(sa & sb)) or '-'}")


def render_rules(pv: float):
    res = st.session_state.get("res") or {}
    diag = res.get("diag") or {}
    st.markdown(f"""
### Strategy rules (v3)
| Item | Value |
|---|---|
| Universe | Nifty 500 (local CSV) |
| Ranking | Annualised Information Ratio vs Nifty 50, {LOOKBACK_DAYS}-day lookback (optional: average of the {BLEND_LOOKBACKS[0]}- and {BLEND_LOOKBACKS[1]}-day IR) |
| Filters | IR ≥ {MIN_IR} · 52W proximity ≥ {MIN_52W_PROXIMITY:.0%} · Price > {SMA_FILTER_DAYS}-DMA · 20-day ADV ≥ ₹{MIN_ADV_CR} Cr |
| Sector control | Max {MAX_PER_SECTOR} names and max {MAX_SECTOR_CAPITAL:.0%} of capital per sector (now actually enforced) |
| Sizing | Fixed {POSITION_WEIGHT:.0%} of the portfolio per name (unchanged from v2, where it came from 0.90% risk / 15% stop) |
| Stop | **{STOP_SMA_WEEKS}-week SMA** ({STOP_SMA_DAYS}-session average as a stand-in): sell after a close below it; buy only names closing above it. The level moves up with the average (v2: fixed 15%) |
| Idle cash | Park in a liquid ETF / overnight fund ({LIQUID_ETF}); study assumed {CASH_YIELD:.1%} a year |
| Regime | Nifty 50 above its {REGIME_SMA_DAYS}-DMA, else cash (switchable in the sidebar) |

The stop is **not** placed by this app. The level shown is today's {STOP_SMA_WEEKS}-week average; it rises as the average rises, and a broker GTT order does not
follow it, so either re-set the GTT each month or sell manually after a close below the level (the backtest sells at the next open).

**Evidence (improvement study, after costs and tax, hypothetically liquidated at the end):**
India 2010-26 16.9% → 21.1% a year with a fixed 30% stop plus cash yield, max drawdown -41.9% → -35.6%; the same two changes also
helped in India 2018-26 and in the US, in every sub-period. The stop level itself hardly mattered (25%, 30%, 35% and no stop were
within 1 point of each other); dropping the tight 15% stop is what helped.

**The {STOP_SMA_WEEKS}-week SMA stop used by this version has NOT been through that study.** It is a different rule: it can exit much earlier than a 30% stop
(any break of the trend) and it also changes which names are eligible. Run `python rs_backtest.py --market india --study --stack AFB`
(and with `--start 2010-01-01` and `--market us`) and compare F with the 30% stop before trusting it with real money.

**Read with care:** the backtest universe contains only today's index members, so absolute returns are inflated, and
survivorship especially flatters ideas that remove protection. That is why a 30% stop is kept rather than no stop. Past results are not a forecast.
""")
    st.markdown("### Data quality of the last live run")
    if not diag:
        st.caption("Run a live refresh to see this.")
        return
    cols = st.columns(5)
    cols[0].metric("Universe", diag.get("universe", "-"))
    cols[1].metric("Downloaded", diag.get("downloaded", "-"))
    cols[2].metric("Ranked", diag.get("ok", "-"))
    cols[3].metric("Stale skipped", diag.get("stale", 0))
    cols[4].metric("Too short", diag.get("short", 0))
    if diag.get("missing"):
        with st.expander(f"{len(diag['missing'])} symbols with no data"):
            st.write(", ".join(diag["missing"]))
    st.caption(f"History folder: `{HISTORY_DIR}` · Universe file: `{CSV_PATH}`")


def main():
    st.set_page_config(page_title="Volatility-Adjusted RS (India)", page_icon="📈", layout="wide")
    st.title("Volatility-Adjusted RS Engine - India")
    st.caption("v3: stop = 30-week SMA (was a fixed 15%), idle cash in a liquid ETF, optional 12-month signal blend. The SMA stop is not yet backtested - see Data & Rules.")

    if "res" not in st.session_state:                     # latest saved month by default
        months = list_history_months()
        if months:
            rec = load_history_month(months[0])
            if rec and rec.get("portfolio") is not None:
                st.session_state["res"] = res_from_record(rec)

    with st.sidebar:
        st.header("Settings")
        pv = st.number_input("Portfolio value (₹)", min_value=100_000, max_value=1_000_000_000,
                             value=PORTFOLIO_VALUE_DEFAULT, step=100_000)
        cash_on_fail = st.checkbox("Go to cash when regime fails (matches backtest)", value=True)
        blend = st.checkbox("12-month signal blend (126 + 252 day IR) - optional", value=False,
                            help="Averages the 126- and 252-day information ratio. Helped in the India backtests; neutral on returns in the US test. "
                                 "Needs about 1 year of history per stock, so a few newer listings drop out.")
        st.markdown("**Strategy parameters (fixed)**")
        st.write(f"- Max positions: {MAX_POSITIONS}\n- IR lookback: {LOOKBACK_DAYS} days, min IR {MIN_IR}\n"
                 f"- 52W proximity ≥ {MIN_52W_PROXIMITY:.0%}, above {SMA_FILTER_DAYS}-DMA\n- Min ADV: ₹{MIN_ADV_CR} Cr\n"
                 f"- {POSITION_WEIGHT:.0%} per name, stop = {STOP_SMA_WEEKS}-week SMA\n- Max {MAX_PER_SECTOR} per sector, "
                 f"{MAX_SECTOR_CAPITAL:.0%} capital\n- Regime: Nifty > {REGIME_SMA_DAYS}-DMA")
        st.divider()
        back = st.checkbox("Run as of a past date (missed month-end)", value=False,
                           help="Uses only prices up to that date, so the list matches what you would have got then. "
                                "Saved under that date's month. Trade at the next open.")
        as_of = None
        if back:
            _t = datetime.now(IST).date()
            _d = _t.replace(day=1) - timedelta(days=1)
            while _d.weekday() >= 5:
                _d -= timedelta(days=1)
            as_of = st.date_input("Signal as of", value=_d, max_value=_t)
            st.caption("Use the last trading day of the month. Entries and exits then happen at the next open you can actually trade.")
        up = st.file_uploader("Nifty 500 CSV (optional override)", type=["csv"])
        st.caption(f"Default file: `{CSV_PATH.name}`")
        run_btn = st.button("▶ Generate / Refresh Current Portfolio", type="primary", width="stretch")
        st.caption("Uses live data and saves under the month of the last completed session.")
        if st.button("Clear cached prices", width="stretch"):
            st.cache_data.clear()
            st.toast("Price cache cleared")

    if run_btn:
        try:
            universe = load_universe(io.BytesIO(up.getvalue()) if up is not None else CSV_PATH)
        except Exception as e:
            st.error(f"Could not load universe: {e}")
            st.stop()
        try:
            with st.status("Running...", expanded=True) as status:
                st.session_state["res"] = run_engine(universe, float(pv), cash_on_fail, status, blend, as_of)
                st.session_state.pop("track", None)
                status.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            st.error(str(e))
            st.stop()

    tabs = st.tabs(["Current Portfolio", "Track Record", "Previous Months", "Data & Rules"])
    with tabs[0]:
        render_current(cash_on_fail)
    with tabs[1]:
        render_track(cash_on_fail, float(pv))
    with tabs[2]:
        render_history(cash_on_fail)
    with tabs[3]:
        render_rules(float(pv))


main()
