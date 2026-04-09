"""
SpotGamma Options Flow Analysis System v2
==========================================
Layer 1 — Macro Structure (6 sub-judgments):
    1. Equity Regime (SPY/QQQ/IWM/DIA)
    2. Vol Regime (VIX structure + IV/RV surface)
    3. Rates Regime (TLT + HYG)
    4. Sector Rotation (SMH/XLF/XLE/XLK/XLV/XLU/XBI/ARKK)
    5. Macro Cross-Asset (GLD/SLV/USO/UNG/IBIT)
    6. Institutional Positioning (DPI aggregation)

Layer 2 — Individual Stock Scoring (-100 to +100)

Usage: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import io

# ══════════════════════════════════════════════════════════════════════
# Page Config
# ══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SpotGamma Flow System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; max-width: 1200px; }
    [data-testid="stSidebar"] { width: 300px; }
    div[data-testid="stMetricValue"] { font-size: 20px; }
    .signal-bull { background:rgba(15,110,86,0.1); color:#085041; padding:2px 8px; border-radius:4px; font-size:12px; display:inline-block; margin:2px 3px 2px 0; }
    .signal-bear { background:rgba(163,45,45,0.1); color:#791F1F; padding:2px 8px; border-radius:4px; font-size:12px; display:inline-block; margin:2px 3px 2px 0; }
    .signal-warn { background:rgba(186,117,23,0.1); color:#854F0B; padding:2px 8px; border-radius:4px; font-size:12px; display:inline-block; margin:2px 3px 2px 0; }
    .signal-info { background:rgba(55,138,221,0.1); color:#0C447C; padding:2px 8px; border-radius:4px; font-size:12px; display:inline-block; margin:2px 3px 2px 0; }
    .regime-box { border-radius:8px; padding:14px 18px; margin-bottom:10px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# Constants & Watchlists
# ══════════════════════════════════════════════════════════════════════

MACRO_WATCHLIST = {
    "equity_index": {"label": "Equity Index", "symbols": ["SPY", "QQQ", "IWM", "DIA"]},
    "volatility":   {"label": "Volatility", "symbols": ["VIX", "UVXY"]},
    "rates":        {"label": "Rates & Credit", "symbols": ["TLT", "HYG", "LQD"]},
    "sector":       {"label": "Sector ETFs", "symbols": ["SMH", "XLF", "XLE", "XLK", "XLV", "XLU", "XBI", "ARKK"]},
    "commodity":    {"label": "Commodities", "symbols": ["GLD", "SLV", "USO", "UNG"]},
    "crypto":       {"label": "Crypto", "symbols": ["IBIT", "ETHE"]},
    "mag7":         {"label": "Mag 7", "symbols": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]},
}

ALL_MACRO_SYMS = set()
for v in MACRO_WATCHLIST.values():
    ALL_MACRO_SYMS.update(v["symbols"])


# ══════════════════════════════════════════════════════════════════════
# Data Loading & Parsing
# ══════════════════════════════════════════════════════════════════════

def parse_sg_num(val):
    """Parse SpotGamma number format ('-xxx means negative)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s in ("", "—", "N/A"):
        return np.nan
    if s.startswith("'"):
        s = s[1:]
    try:
        return float(s)
    except ValueError:
        return np.nan


def find_col(df, candidates):
    """Find the first matching column name from a list of candidates.
    Also tries fuzzy match (lowercase, stripped, no special chars)."""
    for c in candidates:
        if c in df.columns:
            return c
    # Fuzzy match
    def normalize(s):
        return "".join(ch for ch in s.lower() if ch.isalnum())
    for c in candidates:
        cn = normalize(c)
        for real_col in df.columns:
            if normalize(real_col) == cn:
                return real_col
    return None


# Canonical column mapping: internal_name → list of possible CSV column names
COL_MAP = {
    "Symbol":              ["Symbol", "Ticker", "symbol", "ticker", "SYMBOL"],
    "Current Price":       ["Current Price", "Price", "Last", "Close", "current price", "Last Price"],
    "Previous Close":      ["Previous Close", "Prev Close", "previous close", "PreviousClose"],
    "Stock Volume":        ["Stock Volume", "Volume", "stock volume", "StockVolume"],
    "52 Week High":        ["52 Week High", "52WeekHigh", "52 Wk High", "52wk high"],
    "52 Week Low":         ["52 Week Low", "52WeekLow", "52 Wk Low", "52wk low"],
    "Earnings Date":       ["Earnings Date", "EarningsDate", "earnings date"],
    "Key Gamma Strike":    ["Key Gamma Strike", "KeyGammaStrike", "key gamma strike"],
    "Key Delta Strike":    ["Key Delta Strike", "KeyDeltaStrike", "key delta strike"],
    "Hedge Wall":          ["Hedge Wall", "HedgeWall", "hedge wall"],
    "Call Wall":           ["Call Wall", "CallWall", "call wall"],
    "Put Wall":            ["Put Wall", "PutWall", "put wall"],
    "Options Impact":      ["Options Impact", "OptionsImpact", "options impact"],
    "Call Gamma":          ["Call Gamma", "CallGamma", "call gamma"],
    "Put Gamma":           ["Put Gamma", "PutGamma", "put gamma"],
    "Next Exp Gamma":      ["Next Exp Gamma", "NextExpGamma", "next exp gamma"],
    "Next Exp Delta":      ["Next Exp Delta", "NextExpDelta", "next exp delta"],
    "Top Gamma Exp":       ["Top Gamma Exp", "TopGammaExp", "top gamma exp"],
    "Top Delta Exp":       ["Top Delta Exp", "TopDeltaExp", "top delta exp"],
    "Call Volume":         ["Call Volume", "CallVolume", "call volume"],
    "Put Volume":          ["Put Volume", "PutVolume", "put volume"],
    "Next Exp Call Vol":   ["Next Exp Call Vol", "NextExpCallVol"],
    "Next Exp Put Vol":    ["Next Exp Put Vol", "NextExpPutVol"],
    "Put/Call OI Ratio":   ["Put/Call OI Ratio", "Put/Call OI\xa0Ratio", "PutCallOIRatio", "P/C OI Ratio", "Put Call OI Ratio"],
    "Volume Ratio":        ["Volume Ratio", "VolumeRatio", "volume ratio"],
    "Gamma Ratio":         ["Gamma Ratio", "GammaRatio", "gamma ratio"],
    "Delta Ratio":         ["Delta Ratio", "DeltaRatio", "delta ratio"],
    "NE Skew":             ["NE Skew", "NESkew", "ne skew", "NE_Skew"],
    "Skew":                ["Skew", "skew"],
    "1 M RV":              ["1 M RV", "1MRV", "1 m rv", "1M RV"],
    "1 M IV":              ["1 M IV", "1MIV", "1 m iv", "1M IV"],
    "IV Rank":             ["IV Rank", "IVRank", "iv rank"],
    "Garch Rank":          ["Garch Rank", "GarchRank", "garch rank", "GARCH Rank"],
    "Skew Rank":           ["Skew Rank", "SkewRank", "skew rank"],
    "Options Implied Move":["Options Implied Move", "OptionsImpliedMove", "options implied move", "Implied Move"],
    "DPI":                 ["DPI", "dpi"],
    "% DPI Volume":        ["% DPI Volume", "%DPIVolume", "% dpi volume", "DPI Volume %"],
    "5 day DPI":           ["5 day DPI", "5DayDPI", "5 Day DPI", "5dayDPI", "5day DPI"],
    "5d % DPI Volume":     ["5d % DPI Volume", "5d%DPIVolume", "5d DPI Volume %"],
    "isWatchlisted":       ["isWatchlisted", "IsWatchlisted", "Watchlisted"],
}


def load_data(uploaded_file):
    """Load and preprocess SpotGamma CSV with robust column detection."""
    if uploaded_file is None:
        return None

    raw = uploaded_file.read()
    text = None
    for enc in ["utf-8-sig", "utf-8", "latin-1", "cp1252"]:
        try:
            text = raw.decode(enc)
            break
        except Exception:
            continue
    if text is None:
        return None

    # Handle potential BOM and whitespace issues
    text = text.lstrip("\ufeff")

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as e:
        st.error(f"CSV parse error: {e}")
        return None

    if df.empty:
        return None

    # ── Step 1: Normalize column names ──
    # Remove NBSP, BOM chars, extra whitespace
    df.columns = [
        c.replace("\xa0", " ").replace("\ufeff", "").strip()
        for c in df.columns
    ]

    # ── Step 2: Map columns to canonical names ──
    rename_map = {}
    for canonical, candidates in COL_MAP.items():
        found = find_col(df, candidates)
        if found and found != canonical:
            rename_map[found] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)

    # ── Step 3: Verify we have the minimum required columns ──
    # We need at least Symbol and Current Price
    if "Symbol" not in df.columns:
        # Try to find any column that looks like a ticker column
        for col in df.columns:
            sample = df[col].dropna().head(5).astype(str)
            if sample.str.match(r'^[A-Z]{1,5}$').all():
                df = df.rename(columns={col: "Symbol"})
                break

    if "Symbol" not in df.columns:
        st.error("Cannot find a 'Symbol' or 'Ticker' column in the CSV. "
                 f"Available columns: {list(df.columns)[:10]}...")
        return None

    if "Current Price" not in df.columns:
        st.error("Cannot find a 'Current Price' column. "
                 f"Available columns: {list(df.columns)[:10]}...")
        return None

    # ── Step 4: Parse SpotGamma's special '-prefix negatives ──
    prefix_cols = ["Call Gamma", "Put Gamma", "Delta Ratio", "NE Skew", "Skew"]
    for col in prefix_cols:
        if col in df.columns:
            df[col] = df[col].apply(parse_sg_num)

    # ── Step 5: Convert numeric columns ──
    float_cols = [
        "Current Price", "Previous Close", "Stock Volume",
        "52 Week High", "52 Week Low",
        "Key Gamma Strike", "Key Delta Strike",
        "Hedge Wall", "Call Wall", "Put Wall", "Options Impact",
        "Next Exp Gamma", "Next Exp Delta",
        "Call Volume", "Put Volume",
        "Next Exp Call Vol", "Next Exp Put Vol",
        "Put/Call OI Ratio", "Volume Ratio", "Gamma Ratio",
        "1 M RV", "1 M IV", "IV Rank", "Garch Rank", "Skew Rank",
        "Options Implied Move",
        "DPI", "% DPI Volume", "5 day DPI", "5d % DPI Volume",
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Step 6: Normalize percentages (0-1 → 0-100) ──
    pct_01 = {
        "IV Rank": "IV Rank %",
        "Garch Rank": "Garch Rank %",
        "Skew Rank": "Skew Rank %",
        "Next Exp Gamma": "NE Gamma %",
        "Next Exp Delta": "NE Delta %",
    }
    for src, dst in pct_01.items():
        if src in df.columns:
            df[dst] = df[src].apply(lambda x: x * 100 if not pd.isna(x) and x <= 1.01 else x)

    # DPI normalization
    if "5 day DPI" in df.columns:
        df["5d DPI %"] = df["5 day DPI"].apply(
            lambda x: x * 100 if not pd.isna(x) and x <= 1.01 else x
        )
    if "DPI" in df.columns:
        df["DPI %"] = df["DPI"].apply(
            lambda x: x * 100 if not pd.isna(x) and x <= 1.01 else x
        )

    # ── Step 7: Computed columns ──
    df["Symbol"] = df["Symbol"].astype(str).str.strip()

    if "Previous Close" in df.columns:
        df["Change %"] = (
            (df["Current Price"] - df["Previous Close"])
            / df["Previous Close"].replace(0, np.nan)
            * 100
        )
    else:
        df["Change %"] = 0.0

    return df


# ══════════════════════════════════════════════════════════════════════
# Helper: Get Regime for a Single Row
# ══════════════════════════════════════════════════════════════════════

def get_regime(row):
    price = row.get("Current Price", np.nan)
    hw = row.get("Hedge Wall", np.nan)
    cw = row.get("Call Wall", np.nan)
    if pd.isna(price) or pd.isna(hw):
        return "unknown"
    if price > hw:
        if not pd.isna(cw) and price > cw:
            return "breakout"
        return "mean-rev"
    return "high-vol"


def get_row(df, sym):
    """Get a single row for a symbol, or None."""
    r = df[df["Symbol"] == sym]
    if len(r) == 0:
        return None
    return r.iloc[0]


def safe(val, fmt=".1f", suffix="", prefix=""):
    """Safely format a value."""
    if pd.isna(val):
        return "—"
    return f"{prefix}{val:{fmt}}{suffix}"


def regime_icon(regime):
    m = {
        "breakout": "🟢 Breakout",
        "mean-rev": "🔵 Mean-Rev",
        "high-vol": "🔴 High-Vol",
        "unknown":  "⚪ N/A",
    }
    return m.get(regime, "⚪ N/A")


# ══════════════════════════════════════════════════════════════════════
# LAYER 1: Six Sub-Judgments
# ══════════════════════════════════════════════════════════════════════

# ─── 1. Equity Regime ───

def judge_equity_regime(df):
    spy = get_row(df, "SPY")
    qqq = get_row(df, "QQQ")
    iwm = get_row(df, "IWM")
    dia = get_row(df, "DIA")

    regimes = {}
    for sym, row in [("SPY", spy), ("QQQ", qqq), ("IWM", iwm), ("DIA", dia)]:
        regimes[sym] = get_regime(row) if row is not None else "unknown"

    signals = []
    conclusion = "unknown"

    spy_r = regimes.get("SPY", "unknown")
    qqq_r = regimes.get("QQQ", "unknown")
    iwm_r = regimes.get("IWM", "unknown")
    dia_r = regimes.get("DIA", "unknown")

    # Count breakouts and high-vols
    all_r = [spy_r, qqq_r, iwm_r]
    breakout_count = sum(1 for r in all_r if r == "breakout")
    highvol_count = sum(1 for r in all_r if r == "high-vol")
    above_hw_count = sum(1 for r in all_r if r in ("breakout", "mean-rev"))

    if breakout_count == 3:
        conclusion = "full-breakout"
        signals.append("SPY + QQQ + IWM 全部突破 Call Wall — 全面 dealer squeeze")
    elif spy_r == "breakout" and qqq_r == "breakout" and iwm_r != "breakout":
        conclusion = "largecap-breakout"
        signals.append("SPY + QQQ 突破 CW 但 IWM 滞后 — 大盘权重股驱动，广度不足")
    elif above_hw_count == 3 and breakout_count < 3:
        conclusion = "mean-reversion"
        signals.append("三大指数均在 Hedge Wall 之上但未全面突破 — 均值回归环境")
    elif spy_r in ("breakout", "mean-rev") and qqq_r in ("breakout", "mean-rev") and iwm_r == "high-vol":
        conclusion = "risk-divergence"
        signals.append("⚠️ SPY/QQQ 稳定但 IWM 跌破 HW — 大小盘分裂，底层风险积聚")
    elif highvol_count >= 2:
        conclusion = "risk-off"
        signals.append("两个以上指数跌破 Hedge Wall — Risk-Off 高波动体制")
    else:
        conclusion = "mixed"
        signals.append(f"SPY:{spy_r} / QQQ:{qqq_r} / IWM:{iwm_r} — 信号混杂")

    # DIA cross-check
    if dia is not None:
        if spy_r == "breakout" and dia_r == "high-vol":
            signals.append("⚠️ SPY breakout 但 DIA 跌破 HW — 科技单边驱动，结构脆弱")
        elif dia_r == "breakout" and qqq_r != "breakout":
            signals.append("DIA breakout 但 QQQ 未突破 — 价值>成长轮动")

    # Add individual details
    details = {}
    for sym, row in [("SPY", spy), ("QQQ", qqq), ("IWM", iwm), ("DIA", dia)]:
        if row is not None:
            details[sym] = {
                "regime": regimes[sym],
                "price": row.get("Current Price", np.nan),
                "chg": row.get("Change %", np.nan),
                "hw": row.get("Hedge Wall", np.nan),
                "cw": row.get("Call Wall", np.nan),
                "pw": row.get("Put Wall", np.nan),
                "kg": row.get("Key Gamma Strike", np.nan),
                "im": row.get("Options Implied Move", np.nan),
            }

    return conclusion, signals, details, regimes


# ─── 2. Vol Regime ───

def judge_vol_regime(df):
    vix = get_row(df, "VIX")
    spy = get_row(df, "SPY")
    qqq = get_row(df, "QQQ")

    signals = []
    conclusion = "normal"

    # VIX level
    vix_price = np.nan
    if vix is not None:
        vix_price = vix.get("Current Price", np.nan)
        vix_chg = vix.get("Change %", np.nan)
        vix_hw = vix.get("Hedge Wall", np.nan)
        vix_regime = get_regime(vix)
        vix_ne_gamma = vix.get("NE Gamma %", np.nan)

        if not pd.isna(vix_price):
            if vix_price < 15:
                conclusion = "low-vol"
                signals.append(f"VIX {vix_price:.1f} < 15 — 极低波动，市场自满，尾部风险被低估")
            elif vix_price < 20:
                conclusion = "normal"
                signals.append(f"VIX {vix_price:.1f} — 正常波动环境")
            elif vix_price < 25:
                conclusion = "elevated"
                signals.append(f"VIX {vix_price:.1f} — 波动率抬升，保持警惕")
            elif vix_price < 30:
                conclusion = "high"
                signals.append(f"VIX {vix_price:.1f} — 高波动，恐慌边缘，趋势交易优先")
            else:
                conclusion = "crisis"
                signals.append(f"VIX {vix_price:.1f} ≥ 30 — 危机级波动，全面风控模式")

        # VIX regime
        if vix_regime == "high-vol" and not pd.isna(vix_hw):
            signals.append(f"VIX below its Hedge Wall ({vix_hw:.1f}) — VIX 被压制，利好股市")
        elif vix_regime == "breakout":
            signals.append("VIX 突破 Call Wall — 恐慌加速，股市下行压力巨大")
            if conclusion not in ("high", "crisis"):
                conclusion = "elevated"

        # VIX gamma concentration
        if not pd.isna(vix_ne_gamma) and vix_ne_gamma > 25:
            signals.append(f"⚡ VIX {vix_ne_gamma:.0f}% gamma 即将到期 — OPEX 前后 vol 可能剧变")

        if not pd.isna(vix_chg):
            if vix_chg < -10:
                signals.append(f"VIX 单日 {vix_chg:.1f}% — 恐慌快速消退 (vol crush)")
            elif vix_chg > 15:
                signals.append(f"VIX 单日 +{vix_chg:.1f}% — 恐慌急速升温")

    # SPY/QQQ IV surface
    for sym, row in [("SPY", spy), ("QQQ", qqq)]:
        if row is None:
            continue
        iv_rank = row.get("IV Rank %", np.nan)
        garch_rank = row.get("Garch Rank %", np.nan)
        skew_rank = row.get("Skew Rank %", np.nan)
        rv = row.get("1 M RV", np.nan)
        iv = row.get("1 M IV", np.nan)

        if not pd.isna(iv_rank) and not pd.isna(garch_rank):
            if iv_rank > 70 and garch_rank < 30:
                signals.append(f"{sym} IV Rank {iv_rank:.0f}% 但 Garch {garch_rank:.0f}% — IV 高估 (长周期贵、短周期平稳)，卖 vol 机会")
            elif iv_rank < 25 and garch_rank < 25:
                signals.append(f"{sym} IV Rank {iv_rank:.0f}% + Garch {garch_rank:.0f}% — 期权双低，买方机会")
            elif garch_rank > 60:
                signals.append(f"{sym} Garch Rank {garch_rank:.0f}% — 短期已进入爆发期")

        if not pd.isna(iv) and not pd.isna(rv):
            premium = iv - rv
            if premium > 0.08:
                signals.append(f"{sym} IV ({iv:.1%}) > RV ({rv:.1%}) — 隐含波动率溢价 {premium:.1%}，卖方有优势")
            elif premium < -0.03:
                signals.append(f"{sym} RV ({rv:.1%}) > IV ({iv:.1%}) — 期权被低估 {abs(premium):.1%}")

        if not pd.isna(skew_rank) and skew_rank < 15:
            signals.append(f"⚠️ {sym} Skew Rank {skew_rank:.0f}% — Put 保护极其便宜，适合买尾部对冲")

    # Refined conclusion
    if conclusion == "normal":
        # Check if IV surface shows suppression
        spy_ivr = spy.get("IV Rank %", np.nan) if spy is not None else np.nan
        if not pd.isna(spy_ivr) and spy_ivr < 20 and not pd.isna(vix_price) and vix_price < 18:
            conclusion = "vol-suppressed"

    return conclusion, signals


# ─── 3. Rates Regime ───

def judge_rates_regime(df):
    tlt = get_row(df, "TLT")
    hyg = get_row(df, "HYG")

    signals = []
    conclusion = "unknown"

    tlt_r = get_regime(tlt) if tlt is not None else "unknown"
    hyg_r = get_regime(hyg) if hyg is not None else "unknown"

    # Core 2x2 matrix
    if tlt_r in ("breakout", "mean-rev") and hyg_r in ("breakout", "mean-rev"):
        if tlt_r == "breakout" and hyg_r == "breakout":
            conclusion = "easing-bid"
            signals.append("TLT + HYG 均突破 — Easing Bid (降息预期+信用缓解)，最利好成长股")
        else:
            conclusion = "easing-bid"
            signals.append("TLT + HYG 均在 HW 之上 — 利率和信用环境友好")
    elif tlt_r in ("breakout", "mean-rev") and hyg_r == "high-vol":
        conclusion = "flight-to-quality"
        signals.append("⚠️ TLT 强势但 HYG 跌破 HW — Flight to Quality (避险)，信用在恶化")
    elif tlt_r == "high-vol" and hyg_r in ("breakout", "mean-rev"):
        conclusion = "growth-confidence"
        signals.append("TLT 弱(利率上行) 但 HYG 稳定 — Growth Confidence，经济强劲，价值股受益")
    elif tlt_r == "high-vol" and hyg_r == "high-vol":
        conclusion = "rate-stress"
        signals.append("🔴 TLT + HYG 双双跌破 HW — Rate Stress (利率+信用双杀)，最差环境")
    else:
        conclusion = "mixed"
        signals.append(f"TLT: {tlt_r} / HYG: {hyg_r}")

    # TLT institutional flow
    if tlt is not None:
        tlt_dpi = tlt.get("5d DPI %", np.nan)
        if not pd.isna(tlt_dpi) and tlt_dpi > 55:
            signals.append(f"TLT 5d DPI {tlt_dpi:.0f}% — 机构大量买入国债，避险确认")
        tlt_chg = tlt.get("Change %", np.nan)
        if not pd.isna(tlt_chg):
            if tlt_chg > 1.5:
                signals.append(f"TLT 单日 +{tlt_chg:.1f}% — 利率快速下行")
            elif tlt_chg < -1.5:
                signals.append(f"TLT 单日 {tlt_chg:.1f}% — 利率快速上行，成长股承压")

    return conclusion, signals


# ─── 4. Sector Rotation ───

def judge_sector_rotation(df):
    sectors = {
        "SMH":  "Semiconductor",
        "XLK":  "Tech",
        "XLF":  "Financials",
        "XLE":  "Energy",
        "XLV":  "Healthcare",
        "XLU":  "Utilities",
        "XBI":  "Biotech",
        "ARKK": "Innovation/Speculative",
    }

    signals = []
    conclusion = "unknown"
    sector_data = {}

    for sym, label in sectors.items():
        row = get_row(df, sym)
        if row is None:
            continue
        regime = get_regime(row)
        chg = row.get("Change %", np.nan)
        dpi5 = row.get("5d DPI %", np.nan)
        sector_data[sym] = {"label": label, "regime": regime, "chg": chg, "dpi5": dpi5}

    if not sector_data:
        return "unknown", ["No sector data available"], {}

    # Classify sectors
    offense = ["SMH", "XLK", "XBI", "ARKK"]
    cyclical = ["XLF", "XLE"]
    defense = ["XLV", "XLU"]

    offense_breakout = sum(1 for s in offense if sector_data.get(s, {}).get("regime") == "breakout")
    cyclical_breakout = sum(1 for s in cyclical if sector_data.get(s, {}).get("regime") == "breakout")
    defense_breakout = sum(1 for s in defense if sector_data.get(s, {}).get("regime") == "breakout")
    offense_highvol = sum(1 for s in offense if sector_data.get(s, {}).get("regime") == "high-vol")
    defense_highvol = sum(1 for s in defense if sector_data.get(s, {}).get("regime") == "high-vol")

    # Determine rotation direction
    if offense_breakout >= 2 and defense_highvol >= 1:
        conclusion = "offense-tech"
        signals.append("进攻板块 (Tech/Semi/Speculative) Breakout + 防御板块弱 — 资金涌向成长/科技")
    elif cyclical_breakout >= 2:
        conclusion = "offense-cyclical"
        signals.append("周期板块 (XLF/XLE) Breakout — 资金轮动到价值/周期股")
        if offense_highvol >= 2:
            signals.append("⚠️ 科技板块同时走弱 — 典型的 Growth→Value 轮动，QQQ 上行空间受限")
    elif defense_breakout >= 2 and offense_highvol >= 2:
        conclusion = "defense"
        signals.append("🔴 防御板块 (XLV/XLU) 领涨 + 进攻板块崩溃 — Late-cycle 防御信号")
    elif offense_breakout + cyclical_breakout + defense_breakout >= 5:
        conclusion = "broad-riskon"
        signals.append("🟢 广泛板块 Breakout — Broad Risk-On，全面上涨")
    elif offense_highvol + sum(1 for s in cyclical if sector_data.get(s, {}).get("regime") == "high-vol") >= 3:
        conclusion = "broad-riskoff"
        signals.append("🔴 广泛板块 High-Vol — Broad Risk-Off，全面下跌")
    else:
        conclusion = "mixed"
        signals.append("板块信号混杂，无明确轮动方向")

    # Key individual signals
    smh = sector_data.get("SMH", {})
    if smh.get("regime") == "breakout":
        signals.append(f"SMH Breakout — 半导体 (AI核心) 强势，QQQ 多头有支撑")
    elif smh.get("regime") == "high-vol":
        signals.append(f"⚠️ SMH 跌破 HW — 半导体崩溃，QQQ 支撑很弱")

    arkk = sector_data.get("ARKK", {})
    xbi = sector_data.get("XBI", {})
    if arkk.get("regime") == "breakout" and xbi.get("regime") == "breakout":
        signals.append("ARKK + XBI 双双 Breakout — 投机情绪极度乐观，散户 FOMO")

    # DPI confirmation
    dpi_leaders = [(s, d["dpi5"]) for s, d in sector_data.items() if not pd.isna(d.get("dpi5", np.nan)) and d["dpi5"] > 55]
    if dpi_leaders:
        dpi_leaders.sort(key=lambda x: x[1], reverse=True)
        top_dpi = [f"{s}({v:.0f}%)" for s, v in dpi_leaders[:3]]
        signals.append(f"机构暗池资金集中流入: {', '.join(top_dpi)}")

    return conclusion, signals, sector_data


# ─── 5. Macro Cross-Asset ───

def judge_cross_asset(df):
    gld = get_row(df, "GLD")
    slv = get_row(df, "SLV")
    uso = get_row(df, "USO")
    ung = get_row(df, "UNG")
    ibit = get_row(df, "IBIT")
    tlt = get_row(df, "TLT")

    signals = []
    conclusion = "neutral"

    gld_r = get_regime(gld) if gld is not None else "unknown"
    slv_r = get_regime(slv) if slv is not None else "unknown"
    uso_r = get_regime(uso) if uso is not None else "unknown"
    ibit_r = get_regime(ibit) if ibit is not None else "unknown"
    tlt_r = get_regime(tlt) if tlt is not None else "unknown"

    gld_chg = gld.get("Change %", np.nan) if gld is not None else np.nan
    slv_chg = slv.get("Change %", np.nan) if slv is not None else np.nan
    uso_chg = uso.get("Change %", np.nan) if uso is not None else np.nan
    ibit_chg = ibit.get("Change %", np.nan) if ibit is not None else np.nan

    # Precious metals
    pm_strong = gld_r in ("breakout", "mean-rev") and slv_r in ("breakout", "mean-rev")
    pm_breakout = gld_r == "breakout" or slv_r == "breakout"

    # Cross-asset narratives
    if pm_breakout and tlt_r in ("breakout", "mean-rev"):
        conclusion = "safe-haven"
        signals.append("🥇 GLD/SLV 强势 + TLT 强势 — Safe Haven Bid (全面避险)")
    elif pm_breakout and uso_r in ("breakout", "mean-rev"):
        conclusion = "inflation"
        signals.append("GLD 强 + USO 强 — Inflation Trade (通胀预期上行)")
    elif pm_breakout and uso_r == "high-vol":
        conclusion = "stagflation"
        signals.append("⚠️ GLD 涨 + USO 崩 — Stagflation Fear (滞胀风险)")
    elif not pd.isna(uso_chg) and uso_chg < -5 and gld_r in ("mean-rev", "unknown"):
        conclusion = "demand-shock"
        signals.append(f"🔴 USO {uso_chg:.1f}% 暴跌 + GLD 平稳 — Demand Shock (衰退信号)")
    elif not pd.isna(uso_chg) and uso_chg > 5 and pm_breakout:
        conclusion = "supply-crisis"
        signals.append(f"USO +{uso_chg:.1f}% + GLD 涨 — Supply Crisis (地缘政治风险)")
    else:
        conclusion = "neutral"

    # Individual commodity signals
    if not pd.isna(gld_chg) and abs(gld_chg) > 2:
        signals.append(f"GLD {'+'if gld_chg>0 else ''}{gld_chg:.1f}% — 黄金{'走强，避险/通胀资金流入' if gld_chg > 0 else '走弱，风险偏好回升'}")
    if not pd.isna(uso_chg) and abs(uso_chg) > 3:
        signals.append(f"USO {'+'if uso_chg>0 else ''}{uso_chg:.1f}% — 原油{'暴涨，供应担忧/通胀' if uso_chg > 0 else '暴跌，需求担忧'}")

    # Crypto cross-check
    qqq = get_row(df, "QQQ")
    qqq_r = get_regime(qqq) if qqq is not None else "unknown"
    if qqq_r == "breakout" and ibit_r == "high-vol":
        signals.append("⚠️ QQQ breakout 但 IBIT 跌破 HW — 上涨可能非流动性驱动")
    elif ibit_r == "breakout" and qqq_r == "breakout":
        signals.append("IBIT + QQQ 双双 Breakout — 流动性充裕，risk-on 全面确认")

    if not pd.isna(ibit_chg) and abs(ibit_chg) > 3:
        signals.append(f"IBIT {'+'if ibit_chg>0 else ''}{ibit_chg:.1f}% — Crypto {'强势' if ibit_chg > 0 else '走弱'}")

    return conclusion, signals


# ─── 6. Institutional Positioning ───

def judge_institutional(df):
    signals = []
    conclusion = "neutral"

    # Index-level DPI
    index_dpis = {}
    for sym in ["SPY", "QQQ", "IWM"]:
        row = get_row(df, sym)
        if row is not None:
            dpi5 = row.get("5d DPI %", np.nan)
            if not pd.isna(dpi5):
                index_dpis[sym] = dpi5

    if index_dpis:
        avg_dpi = np.mean(list(index_dpis.values()))
        all_above_55 = all(v > 55 for v in index_dpis.values())
        all_below_45 = all(v < 45 for v in index_dpis.values())

        idx_str = ", ".join(f"{s}:{v:.0f}%" for s, v in index_dpis.items())

        if all_above_55:
            conclusion = "heavy-accumulation"
            signals.append(f"🟢 指数 DPI 全部 > 55% ({idx_str}) — 机构全面加仓")
        elif avg_dpi > 50:
            conclusion = "accumulation"
            signals.append(f"指数 DPI 平均 {avg_dpi:.0f}% ({idx_str}) — 机构在买入")
        elif all_below_45:
            conclusion = "institutional-caution"
            signals.append(f"⚠️ 指数 DPI 全部 < 45% ({idx_str}) — 机构观望或出货")
        else:
            conclusion = "mixed"
            signals.append(f"指数 DPI 分化 ({idx_str})")

        # Dangerous: price up but DPI low
        for sym in ["SPY", "QQQ"]:
            row = get_row(df, sym)
            if row is not None:
                chg = row.get("Change %", np.nan)
                dpi5 = index_dpis.get(sym, np.nan)
                if not pd.isna(chg) and not pd.isna(dpi5):
                    if chg > 1 and dpi5 < 40:
                        signals.append(f"🔴 {sym} 上涨 {chg:.1f}% 但 DPI 仅 {dpi5:.0f}% — 价格涨但机构不参与，警惕虚涨")

    # Sector DPI scan
    sector_syms = ["SMH", "XLF", "XLE", "XLK", "XLV", "XLU"]
    sector_dpis = {}
    for sym in sector_syms:
        row = get_row(df, sym)
        if row is not None:
            dpi5 = row.get("5d DPI %", np.nan)
            if not pd.isna(dpi5):
                sector_dpis[sym] = dpi5

    if sector_dpis:
        high_dpi = {s: v for s, v in sector_dpis.items() if v > 55}
        low_dpi = {s: v for s, v in sector_dpis.items() if v < 35}
        if high_dpi:
            h_str = ", ".join(f"{s}({v:.0f}%)" for s, v in sorted(high_dpi.items(), key=lambda x: -x[1]))
            signals.append(f"板块机构加仓: {h_str}")
        if low_dpi:
            l_str = ", ".join(f"{s}({v:.0f}%)" for s, v in sorted(low_dpi.items(), key=lambda x: x[1]))
            signals.append(f"板块机构冷淡: {l_str}")

    return conclusion, signals


# ══════════════════════════════════════════════════════════════════════
# LAYER 1: Synthesis → QQQ Trading Guidance
# ══════════════════════════════════════════════════════════════════════

def synthesize_layer1(equity_c, vol_c, rates_c, sector_c, cross_c, inst_c, df):
    """Synthesize all 6 sub-judgments into QQQ trading guidance."""
    signals = []
    direction = "neutral"  # bull / lean-bull / neutral / lean-bear / bear
    strategy = []
    risk_alerts = []

    qqq = get_row(df, "QQQ")
    qqq_hw = qqq.get("Hedge Wall", np.nan) if qqq is not None else np.nan
    qqq_cw = qqq.get("Call Wall", np.nan) if qqq is not None else np.nan
    qqq_pw = qqq.get("Put Wall", np.nan) if qqq is not None else np.nan
    qqq_kg = qqq.get("Key Gamma Strike", np.nan) if qqq is not None else np.nan
    qqq_im = qqq.get("Options Implied Move", np.nan) if qqq is not None else np.nan
    qqq_price = qqq.get("Current Price", np.nan) if qqq is not None else np.nan
    qqq_ivr = qqq.get("IV Rank %", np.nan) if qqq is not None else np.nan

    # ── Direction ──
    bull_points = 0
    bear_points = 0

    # Equity regime
    eq_map = {"full-breakout": 3, "largecap-breakout": 2, "mean-reversion": 1, "mixed": 0, "risk-divergence": -1, "risk-off": -3}
    bull_points += eq_map.get(equity_c, 0)

    # Vol regime
    vol_map = {"vol-suppressed": 2, "low-vol": 1, "normal": 0, "elevated": -1, "high": -2, "crisis": -3}
    bull_points += vol_map.get(vol_c, 0)

    # Rates regime
    rates_map = {"easing-bid": 2, "growth-confidence": 1, "mixed": 0, "unknown": 0, "flight-to-quality": -1, "rate-stress": -2}
    bull_points += rates_map.get(rates_c, 0)

    # Sector rotation
    sector_map = {"offense-tech": 2, "broad-riskon": 2, "offense-cyclical": 0, "mixed": 0, "defense": -2, "broad-riskoff": -3}
    bull_points += sector_map.get(sector_c, 0)

    # Cross-asset
    cross_map = {"neutral": 0, "inflation": 0, "safe-haven": -1, "stagflation": -2, "demand-shock": -3, "supply-crisis": -1}
    bull_points += cross_map.get(cross_c, 0)

    # Institutional
    inst_map = {"heavy-accumulation": 2, "accumulation": 1, "mixed": 0, "neutral": 0, "institutional-caution": -2}
    bull_points += inst_map.get(inst_c, 0)

    # Total: range roughly -14 to +11
    if bull_points >= 6:
        direction = "bull"
    elif bull_points >= 3:
        direction = "lean-bull"
    elif bull_points <= -6:
        direction = "bear"
    elif bull_points <= -3:
        direction = "lean-bear"
    else:
        direction = "neutral"

    # ── Strategy suggestion ──
    if direction in ("bull", "lean-bull"):
        if not pd.isna(qqq_ivr) and qqq_ivr < 30:
            strategy.append("Bull Call Spread (IV cheap, directional)")
        elif not pd.isna(qqq_ivr) and qqq_ivr > 60:
            strategy.append("Bull Put Spread / Short Put (sell elevated premium)")
        else:
            strategy.append("Bull Call Spread or Long Call")

        if equity_c == "full-breakout":
            strategy.append("Trend follow — 追多，回踩 Key Gamma / CW 加仓")
        else:
            strategy.append("Mean-reversion buy dips at HW")
    elif direction in ("bear", "lean-bear"):
        if not pd.isna(qqq_ivr) and qqq_ivr > 60:
            strategy.append("Bear Call Spread (sell premium + direction)")
        else:
            strategy.append("Bear Put Spread or Long Put")
        strategy.append("Risk-off — 减仓或对冲")
    else:
        strategy.append("Iron Condor / Straddle (range-bound)")
        strategy.append("等待方向明确再入场")

    # ── Key levels for QQQ ──
    levels = {}
    if not pd.isna(qqq_hw):
        levels["Hedge Wall (pivot)"] = qqq_hw
    if not pd.isna(qqq_cw):
        levels["Call Wall (resistance)"] = qqq_cw
    if not pd.isna(qqq_pw):
        levels["Put Wall (support)"] = qqq_pw
    if not pd.isna(qqq_kg):
        levels["Key Gamma (magnet)"] = qqq_kg
    if not pd.isna(qqq_im) and not pd.isna(qqq_price):
        levels["Implied Low"] = round(qqq_price - qqq_im, 2)
        levels["Implied High"] = round(qqq_price + qqq_im, 2)

    # ── Risk alerts ──
    if equity_c == "risk-divergence":
        risk_alerts.append("大小盘分裂 — 表面平静但底层风险在积聚")
    if vol_c in ("high", "crisis"):
        risk_alerts.append("VIX 处于高位 — 所有头寸缩小 position size")
    if rates_c == "rate-stress":
        risk_alerts.append("利率+信用双杀 — 成长股承受最大压力")
    if cross_c == "stagflation":
        risk_alerts.append("滞胀信号 — 股债双杀风险")
    if inst_c == "institutional-caution":
        risk_alerts.append("机构暗池资金冷淡 — 上涨可能缺乏机构支撑")
    if sector_c == "defense":
        risk_alerts.append("资金涌向防御板块 — Late-cycle 警告")

    return {
        "direction": direction,
        "score": bull_points,
        "strategy": strategy,
        "levels": levels,
        "risk_alerts": risk_alerts,
        "sub_scores": {
            "权益体制": eq_map.get(equity_c, 0),
            "波动率": vol_map.get(vol_c, 0),
            "利率环境": rates_map.get(rates_c, 0),
            "板块轮动": sector_map.get(sector_c, 0),
            "跨资产": cross_map.get(cross_c, 0),
            "机构站位": inst_map.get(inst_c, 0),
        },
        "sub_conclusions": {
            "equity": equity_c,
            "vol": vol_c,
            "rates": rates_c,
            "sector": sector_c,
            "cross": cross_c,
            "inst": inst_c,
        },
    }


# ══════════════════════════════════════════════════════════════════════
# LAYER 2: Stock Scoring (unchanged logic from v1)
# ══════════════════════════════════════════════════════════════════════

def score_stock(row):
    price = row.get("Current Price", np.nan)
    prev = row.get("Previous Close", np.nan)
    hw = row.get("Hedge Wall", np.nan)
    cw = row.get("Call Wall", np.nan)
    pw = row.get("Put Wall", np.nan)
    kg = row.get("Key Gamma Strike", np.nan)
    call_vol = row.get("Call Volume", np.nan)
    put_vol = row.get("Put Volume", np.nan)
    vol_ratio = row.get("Volume Ratio", np.nan)
    gamma_ratio = row.get("Gamma Ratio", np.nan)
    delta_ratio = row.get("Delta Ratio", np.nan)
    ne_skew = row.get("NE Skew", np.nan)
    skew_val = row.get("Skew", np.nan)
    iv_rank = row.get("IV Rank %", np.nan)
    garch_rank = row.get("Garch Rank %", np.nan)
    dpi5 = row.get("5d DPI %", np.nan)
    ne_gamma = row.get("NE Gamma %", np.nan)
    im = row.get("Options Implied Move", np.nan)
    rv = row.get("1 M RV", np.nan)
    iv = row.get("1 M IV", np.nan)

    if pd.isna(price) or pd.isna(hw):
        return None

    if not pd.isna(delta_ratio):
        delta_ratio = abs(delta_ratio)
    chg = ((price - prev) / prev * 100) if not pd.isna(prev) and prev != 0 else 0

    score = 0
    signals = []

    # 1. Regime (±25)
    if price > hw:
        score += 10
        signals.append(("Above Hedge Wall", +10, "bull"))
        if not pd.isna(cw) and price > cw:
            score += 15
            signals.append(("Broke Call Wall ↑", +15, "bull"))
    else:
        score -= 15
        signals.append(("Below Hedge Wall ↓", -15, "bear"))
        if not pd.isna(pw) and price < pw:
            score -= 10
            signals.append(("Below Put Wall ↓↓", -10, "bear"))

    # 2. Volume flow (±12)
    if not pd.isna(call_vol) and not pd.isna(put_vol) and call_vol > 0:
        pc = put_vol / call_vol
        if pc > 1.5:
            if price > hw:
                score += 8
                signals.append((f"P/C vol {pc:.1f} + above HW (contrarian bull)", +8, "bull"))
            else:
                score -= 10
                signals.append((f"Heavy put vol {pc:.1f} + below HW", -10, "bear"))
        elif pc < 0.7:
            score += 5
            signals.append((f"Call-heavy vol {pc:.2f}", +5, "bull"))

    # 3. Volume Ratio ATM (±8)
    if not pd.isna(vol_ratio):
        if vol_ratio > 2.5:
            score += 8
            signals.append((f"Extreme ATM put delta {vol_ratio:.2f}", +8, "bull"))
        elif vol_ratio > 1.5:
            score += 5
            signals.append((f"ATM put delta high {vol_ratio:.2f}", +5, "bull"))
        elif vol_ratio < 0.5:
            score += 3
            signals.append((f"ATM call dominant {vol_ratio:.2f}", +3, "bull"))

    # 4. Gamma Ratio (±15)
    if not pd.isna(gamma_ratio):
        if gamma_ratio > 2.0:
            score -= 12
            signals.append((f"Put gamma dominant {gamma_ratio:.2f}", -12, "bear"))
        elif gamma_ratio > 1.5:
            score -= 8
            signals.append((f"Put gamma elevated {gamma_ratio:.2f}", -8, "bear"))
        elif gamma_ratio < 0.5:
            score += 12
            signals.append((f"Call gamma dominant {gamma_ratio:.2f}", +12, "bull"))
        elif gamma_ratio < 0.7:
            score += 6
            signals.append((f"Call gamma lean {gamma_ratio:.2f}", +6, "bull"))

    # 5. Delta Ratio (±10)
    if not pd.isna(delta_ratio):
        if delta_ratio > 2.0:
            score -= 8
            signals.append((f"Extreme put delta ratio {delta_ratio:.1f}", -8, "bear"))
        elif delta_ratio > 1.5:
            score -= 5
            signals.append((f"High put delta {delta_ratio:.1f}", -5, "bear"))
        elif delta_ratio < 0.5:
            score += 5
            signals.append(("Call delta dominant", +5, "bull"))

    # 6. NE Skew (±10)
    if not pd.isna(ne_skew):
        if ne_skew < -0.2:
            score += 7
            signals.append((f"Low NE Skew {ne_skew:.3f}", +7, "bull"))
        elif ne_skew < -0.1:
            score += 4
            signals.append((f"Negative NE Skew {ne_skew:.3f}", +4, "bull"))
        elif ne_skew > 0.15:
            score -= 8
            signals.append((f"High NE Skew {ne_skew:.3f}", -8, "bear"))
        elif ne_skew > 0.05:
            score -= 4
            signals.append((f"Elevated NE Skew {ne_skew:.3f}", -4, "bear"))

    # 7. Skew divergence (±5)
    if not pd.isna(ne_skew) and not pd.isna(skew_val):
        d = ne_skew - skew_val
        if d > 0.15:
            score -= 5
            signals.append(("NE Skew spike vs 30d", -5, "bear"))
        elif d < -0.15:
            score += 3
            signals.append(("NE Skew drop vs 30d", +3, "bull"))

    # 8. DPI (±10)
    if not pd.isna(dpi5):
        if dpi5 > 60:
            score += 10
            signals.append((f"Strong DPI {dpi5:.0f}%", +10, "bull"))
        elif dpi5 > 50:
            score += 6
            signals.append((f"DPI above 50% ({dpi5:.0f}%)", +6, "bull"))
        elif dpi5 < 30:
            score -= 3
            signals.append((f"Low DPI {dpi5:.0f}%", -3, "info"))

    # 9. IV context (info)
    if not pd.isna(iv_rank):
        if iv_rank > 70:
            signals.append((f"IV Rank {iv_rank:.0f}% (sell premium)", 0, "info"))
        elif iv_rank < 25:
            signals.append((f"IV Rank {iv_rank:.0f}% (cheap options)", 0, "info"))
    if not pd.isna(garch_rank) and garch_rank > 50:
        signals.append((f"Garch {garch_rank:.0f}% (volatile)", 0, "warn"))
    if not pd.isna(iv) and not pd.isna(rv) and iv - rv > 0.08:
        signals.append((f"IV>RV by {iv-rv:.1%}", 0, "info"))

    # 10. Gamma concentration (warn)
    if not pd.isna(ne_gamma) and ne_gamma > 25:
        signals.append((f"{ne_gamma:.0f}% gamma exp next", 0, "warn"))

    score = max(-100, min(100, score))
    if score >= 20: direction = "bullish"
    elif score >= 10: direction = "lean-bull"
    elif score <= -20: direction = "bearish"
    elif score <= -10: direction = "lean-bear"
    else: direction = "neutral"

    return {
        "Symbol": row.get("Symbol", ""),
        "Price": price, "Change %": chg, "Score": score,
        "Direction": direction, "Regime": get_regime(row),
        "Signals": signals,
        "Hedge Wall": hw, "Call Wall": cw, "Put Wall": pw,
        "Key Gamma": kg, "Implied Move": im,
        "Gamma Ratio": gamma_ratio, "Volume Ratio": vol_ratio,
        "IV Rank": iv_rank, "Garch Rank": garch_rank,
        "5d DPI": dpi5, "Call Vol": call_vol, "Put Vol": put_vol,
        "NE Skew": ne_skew, "Skew": skew_val,
    }


def score_all(df):
    results = []
    for _, row in df.iterrows():
        r = score_stock(row)
        if r is not None:
            results.append(r)
    return pd.DataFrame(results) if results else pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════
# UI: Render Functions
# ══════════════════════════════════════════════════════════════════════

def render_regime(regime):
    m = {"breakout": "🟢 Breakout", "mean-rev": "🔵 Mean-Rev", "high-vol": "🔴 High-Vol"}
    return m.get(regime, "⚪ N/A")


def render_conclusion_box(title, conclusion, signals, color_map=None):
    """Render a sub-judgment box."""
    default_colors = {
        "green": {"bg": "#f0fdf4", "border": "#86efac"},
        "blue": {"bg": "#eff6ff", "border": "#93c5fd"},
        "yellow": {"bg": "#fefce8", "border": "#fde047"},
        "red": {"bg": "#fef2f2", "border": "#fca5a5"},
        "gray": {"bg": "#f9fafb", "border": "#d1d5db"},
    }

    # Auto-pick color
    if color_map and conclusion in color_map:
        color = color_map[conclusion]
    else:
        color = "gray"

    c = default_colors.get(color, default_colors["gray"])

    st.markdown(f"**{title}**")
    for sig in signals:
        st.markdown(f"- {sig}")


def render_signal_tags(signals):
    html = ""
    for label, pts, stype in signals:
        css = f"signal-{stype}"
        prefix = f"<b>{'+' if pts > 0 else ''}{pts}</b> " if pts != 0 else ""
        html += f'<span class="{css}">{prefix}{label}</span> '
    return html


# ══════════════════════════════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════════════════════════════

def main():
    st.title("📊 SpotGamma 期权流分析系统")
    st.caption("第一层：宏观结构 (六维度研判) → 第二层：个股评分")

    # ── Sidebar ──
    with st.sidebar:
        st.header("📁 数据上传")
        uploaded = st.file_uploader("SpotGamma CSV (T-1收盘数据)", type=["csv"])

        st.divider()
        st.header("⚙️ 设置")
        custom_syms = st.text_input("自定义观察标的", placeholder="AMD, COIN, SOFI")
        st.divider()
        st.subheader("第二层筛选")
        score_range = st.slider("评分范围", -100, 100, (-100, 100))
        regime_filter = st.multiselect("体制筛选", ["breakout", "mean-rev", "high-vol"], default=["breakout", "mean-rev", "high-vol"])
        sort_col = st.selectbox("排序", ["Score", "Change %", "5d DPI", "IV Rank", "Gamma Ratio"])
        sort_asc = st.checkbox("升序")

    if uploaded is None:
        st.info("👆 在左侧上传 SpotGamma CSV 开始分析。")
        with st.expander("📐 系统架构"):
            st.markdown("""
**第一层 — 宏观结构 (六维度研判):**
1. **权益体制**: SPY/QQQ/IWM/DIA → 全面突破 / 大盘突破 / 均值回归 / 分裂 / 风险关闭
2. **波动率体制**: VIX 水平 + 结构 + SPY/QQQ IV曲面
3. **利率环境**: TLT × HYG → 宽松 / 避险 / 增长信心 / 压力
4. **板块轮动**: SMH/XLF/XLE/XLK/XLV/XLU/XBI/ARKK
5. **跨资产信号**: GLD/SLV/USO/UNG/IBIT
6. **机构站位**: DPI 暗池汇总

**第二层 — 个股评分 (-100 到 +100):**
10维度：体制、成交量、ATM比率、Gamma比率、Delta比率、NE偏斜、偏斜分歧、DPI、IV环境、Gamma集中度。
            """)
        return

    df = load_data(uploaded)
    if df is None or len(df) == 0:
        st.error("Failed to parse CSV. Check the file format.")
        return

    # Check key columns
    missing_critical = []
    for col in ["Symbol", "Current Price"]:
        if col not in df.columns:
            missing_critical.append(col)
    if missing_critical:
        st.error(f"Missing critical columns: {missing_critical}")
        st.info(f"Detected columns: {list(df.columns)[:15]}...")
        return

    # Count macro symbols found
    found_macro = [s for s in ALL_MACRO_SYMS if s in df["Symbol"].values]
    st.success(f"✅ {len(df)} tickers loaded | {len(found_macro)} macro watchlist symbols found")

    with st.sidebar:
        with st.expander("🔧 Debug: detected columns"):
            st.caption(f"Total columns: {len(df.columns)}")
            st.caption(f"Columns: {', '.join(df.columns[:20])}...")
            macro_status = []
            for sym in ["SPY","QQQ","IWM","DIA","VIX","TLT","HYG","SMH","XLF","XLE","XLK","XLV","XLU","XBI","ARKK","GLD","SLV","USO","IBIT"]:
                found = "✅" if sym in df["Symbol"].values else "❌"
                macro_status.append(f"{found} {sym}")
            st.caption("Watchlist: " + " | ".join(macro_status))

    # ── Tabs ──
    tab1, tab2, tab3 = st.tabs(["🌍 第一层：宏观结构", "📊 第二层：个股评分", "🔍 个股深度分析"])

    # ════════════════════════════════════════════
    # TAB 1: LAYER 1
    # ════════════════════════════════════════════
    with tab1:

        # Run all 6 sub-judgments
        eq_c, eq_sig, eq_detail, eq_regimes = judge_equity_regime(df)
        vol_c, vol_sig = judge_vol_regime(df)
        rates_c, rates_sig = judge_rates_regime(df)
        sector_c, sector_sig, sector_data = judge_sector_rotation(df)
        cross_c, cross_sig = judge_cross_asset(df)
        inst_c, inst_sig = judge_institutional(df)

        # Synthesize
        guidance = synthesize_layer1(eq_c, vol_c, rates_c, sector_c, cross_c, inst_c, df)

        # ═══════════════════════════════════════════
        # 综合研判面板 (最顶部、最显眼)
        # ═══════════════════════════════════════════

        dir_cn = {
            "bull":      ("🟢 看多", "#0F6E56", "#f0fdf4", "#dcfce7"),
            "lean-bull": ("🟡 偏多", "#854F0B", "#fefce8", "#fef9c3"),
            "neutral":   ("⚪ 中性", "#5F5E5A", "#f9fafb", "#f3f4f6"),
            "lean-bear": ("🟠 偏空", "#993C1D", "#fff7ed", "#ffedd5"),
            "bear":      ("🔴 看空", "#A32D2D", "#fef2f2", "#fee2e2"),
        }
        dir_label, dir_text_color, dir_bg, dir_border_bg = dir_cn.get(
            guidance["direction"], ("⚪ 中性", "#5F5E5A", "#f9fafb", "#f3f4f6")
        )

        st.markdown(f"""
        <div style="background:{dir_bg}; border:2px solid {dir_border_bg}; border-radius:12px; padding:20px 24px; margin-bottom:20px;">
            <div style="display:flex; align-items:center; gap:16px; margin-bottom:12px;">
                <span style="font-size:28px; font-weight:700; color:{dir_text_color};">{dir_label}</span>
                <span style="font-size:16px; color:#666;">综合得分: <b>{guidance['score']:+d}</b> / ±14</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── 六维度得分条 ──
        sub_scores = guidance["sub_scores"]
        score_html = '<div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px;">'
        for name, val in sub_scores.items():
            if val > 0:
                color = "#0F6E56"; bg = "rgba(15,110,86,0.1)"
            elif val < 0:
                color = "#A32D2D"; bg = "rgba(163,45,45,0.1)"
            else:
                color = "#888"; bg = "rgba(136,135,128,0.08)"
            score_html += f'<span style="background:{bg}; color:{color}; padding:4px 12px; border-radius:6px; font-size:13px; font-weight:500;">{name}: {val:+d}</span>'
        score_html += '</div>'
        st.markdown(score_html, unsafe_allow_html=True)

        # ── QQQ 关键价位 ──
        if guidance["levels"]:
            level_cn = {
                "Hedge Wall (pivot)": "对冲墙 (多空分界)",
                "Call Wall (resistance)": "看涨墙 (阻力)",
                "Put Wall (support)": "看跌墙 (支撑)",
                "Key Gamma (magnet)": "关键Gamma (磁吸)",
                "Implied Low": "隐含下限",
                "Implied High": "隐含上限",
            }
            st.markdown("**QQQ 关键价位:**")
            level_cols = st.columns(min(len(guidance["levels"]), 6))
            for i, (name, val) in enumerate(guidance["levels"].items()):
                with level_cols[i]:
                    cn_name = level_cn.get(name, name)
                    st.metric(cn_name, f"{val:.1f}" if isinstance(val, float) else str(val))

        # ── 策略建议 ──
        st.markdown("**📋 策略建议:**")
        for s in guidance["strategy"]:
            st.markdown(f"- {s}")

        # ── 风险警报 ──
        if guidance["risk_alerts"]:
            for alert in guidance["risk_alerts"]:
                st.warning(f"⚠️ {alert}")

        # ═══════════════════════════════════════════
        # 综合研判文字总结
        # ═══════════════════════════════════════════
        st.markdown("---")
        st.subheader("📝 综合研判")

        # Build narrative
        sub_c = guidance["sub_conclusions"]
        narrative_parts = []

        # Equity
        eq_cn = {
            "full-breakout": "SPY/QQQ/IWM 全面突破 Call Wall，做市商被迫追涨，动能极强",
            "largecap-breakout": "SPY/QQQ 突破 Call Wall 但 IWM 滞后，大盘权重股驱动，市场广度不足",
            "mean-reversion": "三大指数均在 Hedge Wall 之上运行，处于均值回归区间",
            "risk-divergence": "大盘稳定但小盘 IWM 跌破 Hedge Wall，大小盘出现分裂",
            "risk-off": "多个指数跌破 Hedge Wall，市场进入高波动趋势体制",
            "mixed": "指数体制信号混杂，方向不明确",
        }
        narrative_parts.append(f"**权益体制**: {eq_cn.get(sub_c['equity'], sub_c['equity'])}。")

        # Vol
        vol_cn = {
            "vol-suppressed": "VIX 被极度压制，波动率处于低位，期权卖方环境，但需警惕尾部风险",
            "low-vol": "VIX 偏低，波动率温和，适合卖出 premium",
            "normal": "VIX 处于正常水平，波动率环境中性",
            "elevated": "VIX 抬升，波动率偏高，需保持警惕",
            "high": "VIX 处于恐慌水平，高波动环境，趋势交易优先",
            "crisis": "VIX 达到危机级别，全面风控模式",
        }
        narrative_parts.append(f"**波动率**: {vol_cn.get(sub_c['vol'], sub_c['vol'])}。")

        # Rates
        rates_cn = {
            "easing-bid": "TLT 和 HYG 双双走强，利率下行+信用缓解，最利好成长股",
            "flight-to-quality": "TLT 走强但 HYG 走弱，资金流向安全资产，信用风险抬头",
            "growth-confidence": "TLT 走弱(利率上行)但 HYG 稳定，市场对经济增长有信心",
            "rate-stress": "TLT 和 HYG 双双走弱，利率+信用双杀，最差环境",
            "mixed": "利率信号混杂",
            "unknown": "利率数据不完整",
        }
        narrative_parts.append(f"**利率环境**: {rates_cn.get(sub_c['rates'], sub_c['rates'])}。")

        # Sector
        sector_cn = {
            "offense-tech": "科技/半导体板块领涨，资金涌向成长股，QQQ 多头有支撑",
            "offense-cyclical": "周期板块(金融/能源)领涨，Growth→Value 轮动中，QQQ 上行空间可能受限",
            "defense": "防御板块(公用/医疗)领涨、进攻板块走弱，典型 Late-cycle 信号",
            "broad-riskon": "各板块全面走强，广泛 Risk-On",
            "broad-riskoff": "各板块全面走弱，广泛 Risk-Off",
            "mixed": "板块轮动方向不明确",
            "unknown": "板块数据不完整",
        }
        narrative_parts.append(f"**板块轮动**: {sector_cn.get(sub_c['sector'], sub_c['sector'])}。")

        # Cross-asset
        cross_cn = {
            "safe-haven": "黄金+国债双双走强，全面避险模式",
            "inflation": "黄金+原油双涨，通胀交易活跃",
            "stagflation": "黄金涨但原油崩，滞胀恐慌",
            "demand-shock": "原油暴跌，需求冲击信号，衰退担忧",
            "supply-crisis": "原油+黄金同涨，供给侧危机或地缘风险",
            "neutral": "跨资产信号中性",
        }
        narrative_parts.append(f"**跨资产**: {cross_cn.get(sub_c['cross'], sub_c['cross'])}。")

        # Institutional
        inst_cn = {
            "heavy-accumulation": "指数级暗池 DPI 全面 >55%，机构在大力加仓",
            "accumulation": "指数级暗池 DPI 偏正面，机构在买入",
            "mixed": "机构暗池资金分化",
            "neutral": "机构暗池信号中性",
            "institutional-caution": "指数级暗池 DPI 偏低，机构观望或在出货",
        }
        narrative_parts.append(f"**机构站位**: {inst_cn.get(sub_c['inst'], sub_c['inst'])}。")

        for part in narrative_parts:
            st.markdown(part)

        # ═══════════════════════════════════════════
        # 六维度详细分析
        # ═══════════════════════════════════════════
        st.markdown("---")
        st.subheader("📊 六维度详细分析")

        # Row 1: Equity + Vol + Rates
        col1, col2, col3 = st.columns(3)
        with col1:
            with st.container(border=True):
                st.markdown(f"**1️⃣ 权益体制** `{eq_c}`")
                for sym in ["SPY", "QQQ", "IWM", "DIA"]:
                    d = eq_detail.get(sym)
                    if d:
                        chg_str = f"{d['chg']:+.1f}%" if not pd.isna(d.get("chg")) else ""
                        chg_color = "green" if d.get("chg", 0) >= 0 else "red"
                        st.markdown(f"{sym}: :{chg_color}[{chg_str}] | {render_regime(d['regime'])} | HW:{safe(d.get('hw'),'.0f')} CW:{safe(d.get('cw'),'.0f')}")
                for sig in eq_sig:
                    st.caption(sig)

        with col2:
            with st.container(border=True):
                st.markdown(f"**2️⃣ 波动率体制** `{vol_c}`")
                vix = get_row(df, "VIX")
                if vix is not None:
                    vix_p = vix.get("Current Price", np.nan)
                    vix_chg = vix.get("Change %", np.nan)
                    st.metric("VIX", safe(vix_p, ".2f"), delta=f"{vix_chg:+.1f}%" if not pd.isna(vix_chg) else None, delta_color="inverse")
                for sig in vol_sig:
                    st.caption(sig)

        with col3:
            with st.container(border=True):
                st.markdown(f"**3️⃣ 利率环境** `{rates_c}`")
                for sym in ["TLT", "HYG"]:
                    row = get_row(df, sym)
                    if row is not None:
                        p = row.get("Current Price", np.nan)
                        c = row.get("Change %", np.nan)
                        r = get_regime(row)
                        color = "green" if not pd.isna(c) and c >= 0 else "red"
                        st.markdown(f"{sym}: ${safe(p,'.2f')} :{color}[{c:+.1f}%] | {render_regime(r)}")
                    else:
                        st.caption(f"{sym}: 无数据")
                for sig in rates_sig:
                    st.caption(sig)

        # Row 2: Sector + Cross-Asset + Institutional
        col4, col5, col6 = st.columns(3)
        with col4:
            with st.container(border=True):
                st.markdown(f"**4️⃣ 板块轮动** `{sector_c}`")
                if sector_data:
                    sorted_sectors = sorted(sector_data.items(), key=lambda x: x[1].get("chg", 0) if not pd.isna(x[1].get("chg", np.nan)) else 0, reverse=True)
                    for sym, d in sorted_sectors:
                        chg = d.get("chg", np.nan)
                        chg_str = f"{chg:+.1f}%" if not pd.isna(chg) else ""
                        chg_color = "green" if not pd.isna(chg) and chg >= 0 else "red"
                        dpi_str = f"DPI:{d['dpi5']:.0f}%" if not pd.isna(d.get("dpi5", np.nan)) else ""
                        st.markdown(f"`{sym}` {d.get('label','')} :{chg_color}[{chg_str}] {render_regime(d['regime'])} {dpi_str}")
                else:
                    st.caption("板块 ETF 数据不在当前 CSV 中")
                for sig in sector_sig:
                    st.caption(sig)

        with col5:
            with st.container(border=True):
                st.markdown(f"**5️⃣ 跨资产信号** `{cross_c}`")
                for sym in ["GLD", "SLV", "USO", "UNG", "IBIT"]:
                    row = get_row(df, sym)
                    if row is not None:
                        p = row.get("Current Price", np.nan)
                        c = row.get("Change %", np.nan)
                        r = get_regime(row)
                        color = "green" if not pd.isna(c) and c >= 0 else "red"
                        st.markdown(f"`{sym}` ${safe(p,'.2f')} :{color}[{c:+.1f}%] {render_regime(r)}")
                for sig in cross_sig:
                    st.caption(sig)

        with col6:
            with st.container(border=True):
                st.markdown(f"**6️⃣ 机构站位** `{inst_c}`")
                for sym in ["SPY", "QQQ", "IWM"]:
                    row = get_row(df, sym)
                    if row is not None:
                        dpi5 = row.get("5d DPI %", np.nan)
                        dpi1 = row.get("DPI %", np.nan)
                        color = "green" if not pd.isna(dpi5) and dpi5 > 50 else "red"
                        st.markdown(f"`{sym}` 5日DPI: :{color}[{safe(dpi5,'.0f')}%] | 当日: {safe(dpi1,'.0f')}%")
                for sig in inst_sig:
                    st.caption(sig)

        # ── Mag 7 总览 ──
        st.markdown("---")
        st.subheader("Mag 7 总览")
        mag7_syms = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]
        mag7_cols = st.columns(min(7, len(mag7_syms)))
        for i, sym in enumerate(mag7_syms):
            row = get_row(df, sym)
            with mag7_cols[i % 7]:
                if row is not None:
                    p = row.get("Current Price", np.nan)
                    c = row.get("Change %", np.nan)
                    r = get_regime(row)
                    dpi5 = row.get("5d DPI %", np.nan)
                    ivr = row.get("IV Rank %", np.nan)
                    st.markdown(f"**{sym}**")
                    color = "green" if not pd.isna(c) and c >= 0 else "red"
                    st.markdown(f"${safe(p,'.2f')} :{color}[{c:+.1f}%]")
                    st.caption(f"{render_regime(r)}")
                    st.caption(f"IV:{safe(ivr,'.0f')}% DPI:{safe(dpi5,'.0f')}%")
                else:
                    st.markdown(f"**{sym}**\n\n无数据")

    # ════════════════════════════════════════════
    # TAB 2: LAYER 2
    # ════════════════════════════════════════════
    with tab2:
        st.subheader("个股期权流评分")

        scored = score_all(df)
        if scored.empty:
            st.warning("无法评分，请检查数据格式。")
            return

        # Apply filters
        filtered = scored[
            (scored["Score"] >= score_range[0])
            & (scored["Score"] <= score_range[1])
            & (scored["Regime"].isin(regime_filter))
        ].sort_values(sort_col, ascending=sort_asc, na_position="last")

        # Summary
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("总计", len(scored))
        c2.metric("看多 (≥+20)", len(scored[scored["Score"] >= 20]))
        c3.metric("看空 (≤-20)", len(scored[scored["Score"] <= -20]))
        c4.metric("突破", len(scored[scored["Regime"] == "breakout"]))
        c5.metric("高波动", len(scored[scored["Regime"] == "high-vol"]))

        st.caption(f"显示 {len(filtered)} / {len(scored)} 只")

        for _, s in filtered.iterrows():
            chg = s["Change %"]
            color = "green" if chg >= 0 else "red"
            chg_s = f"{chg:+.1f}%"
            score = s["Score"]
            score_s = f"+{score}" if score > 0 else str(score)
            dpi_s = f"DPI:{s['5d DPI']:.0f}%" if not pd.isna(s["5d DPI"]) else ""
            gr_s = f"GR:{s['Gamma Ratio']:.2f}" if not pd.isna(s["Gamma Ratio"]) else ""

            header = f"**{s['Symbol']}** | 评分: {score_s} | :{color}[{chg_s}] | {render_regime(s['Regime'])} | {gr_s} {dpi_s}"

            with st.expander(header):
                st.caption(f"看跌墙:{safe(s['Put Wall'],'.0f')} | 对冲墙:{safe(s['Hedge Wall'],'.0f')} | 看涨墙:{safe(s['Call Wall'],'.0f')} | 关键Gamma:{safe(s['Key Gamma'],'.0f')} | 价格:${s['Price']:.2f}")
                if not pd.isna(s.get("Implied Move")):
                    st.caption(f"隐含波动范围: [{s['Price']-s['Implied Move']:.1f}, {s['Price']+s['Implied Move']:.1f}]")

                mc = st.columns(5)
                mc[0].metric("IV排名", safe(s["IV Rank"], ".0f", "%"))
                mc[1].metric("Garch排名", safe(s["Garch Rank"], ".0f", "%"))
                mc[2].metric("成交量比率", safe(s["Volume Ratio"], ".2f"))
                mc[3].metric("Call成交量", f"{int(s['Call Vol']):,}" if not pd.isna(s["Call Vol"]) else "—")
                mc[4].metric("Put成交量", f"{int(s['Put Vol']):,}" if not pd.isna(s["Put Vol"]) else "—")

                st.markdown(render_signal_tags(s["Signals"]), unsafe_allow_html=True)

    # ════════════════════════════════════════════
    # TAB 3: DEEP DIVE
    # ════════════════════════════════════════════
    with tab3:
        st.subheader("个股深度分析")
        all_syms = sorted(df["Symbol"].unique())
        default_idx = all_syms.index("QQQ") if "QQQ" in all_syms else 0
        sel = st.selectbox("选择标的", all_syms, index=default_idx)

        row = get_row(df, sel)
        if row is None:
            st.warning("无数据。")
            return
        result = score_stock(row)
        if result is None:
            st.warning("无法评分（缺少关键数据）。")
            return

        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            st.markdown(f"## {sel} — ${result['Price']:.2f}")
            color = "green" if result["Change %"] >= 0 else "red"
            st.markdown(f":{color}[{result['Change %']:+.2f}%]")
        with c2:
            dir_cn_map = {"bullish":"看多","lean-bull":"偏多","neutral":"中性","lean-bear":"偏空","bearish":"看空"}
            st.metric("评分", f"{result['Score']:+d}", delta=dir_cn_map.get(result["Direction"], result["Direction"]))
        with c3:
            st.markdown(f"**体制:** {render_regime(result['Regime'])}")

        st.markdown("---")

        st.subheader("关键价位")
        levels = []
        for name, key, cn in [("看跌墙", "Put Wall", "Put Wall"), ("对冲墙", "Hedge Wall", "Hedge Wall"), ("看涨墙", "Call Wall", "Call Wall"), ("关键Gamma", "Key Gamma", "Key Gamma")]:
            v = result.get(key, np.nan)
            if not pd.isna(v):
                diff_pct = (result["Price"] - v) / result["Price"] * 100
                status = "上方 ✓" if result["Price"] > v else "下方 ⚠️"
                levels.append({"价位": name, "数值": v, "距现价": f"{diff_pct:+.1f}%", "状态": status})
        if not pd.isna(result.get("Implied Move")):
            levels.append({"价位": "隐含下限", "数值": round(result["Price"] - result["Implied Move"], 2), "距现价": f"-${result['Implied Move']:.2f}", "状态": ""})
            levels.append({"价位": "隐含上限", "数值": round(result["Price"] + result["Implied Move"], 2), "距现价": f"+${result['Implied Move']:.2f}", "状态": ""})
        st.dataframe(pd.DataFrame(levels), use_container_width=True, hide_index=True)

        st.subheader("期权流指标")
        mc = st.columns(4)
        mc[0].metric("IV排名", safe(result["IV Rank"], ".0f", "%"))
        mc[0].metric("Garch排名", safe(result["Garch Rank"], ".0f", "%"))
        mc[1].metric("Gamma比率", safe(result["Gamma Ratio"], ".3f"))
        mc[1].metric("成交量比率", safe(result["Volume Ratio"], ".3f"))
        mc[2].metric("5日DPI", safe(result["5d DPI"], ".1f", "%"))
        mc[2].metric("NE偏斜", safe(result["NE Skew"], ".4f"))
        mc[3].metric("Call成交量", f"{int(result['Call Vol']):,}" if not pd.isna(result["Call Vol"]) else "—")
        mc[3].metric("Put成交量", f"{int(result['Put Vol']):,}" if not pd.isna(result["Put Vol"]) else "—")

        st.subheader("信号拆解")
        for label, pts, stype in result["Signals"]:
            icon = {"bull": "🟢", "bear": "🔴", "warn": "⚠️", "info": "ℹ️"}.get(stype, "")
            pts_s = f"**{'+' if pts > 0 else ''}{pts}** " if pts != 0 else ""
            st.markdown(f"{icon} {pts_s}{label}")

        st.subheader("交易启示")
        regime = result["Regime"]
        hw = result["Hedge Wall"]
        cw = result["Call Wall"]
        kg = result["Key Gamma"]
        ivr = result["IV Rank"]

        if regime == "breakout":
            st.markdown(f"📈 **突破体制** — 价格突破 Call Wall，做市商被迫追涨对冲。追多建议用 bull call spread 控制成本。")
            if not pd.isna(kg):
                st.markdown(f"🎯 Key Gamma {kg:.0f} 是回踩支撑位，不破可加仓。")
        elif regime == "mean-rev":
            st.markdown(f"📊 **均值回归区** — 对冲墙 {safe(hw,'.0f')} 为支撑，看涨墙 {safe(cw,'.0f')} 为阻力。适合区间交易 / iron condor。")
        else:
            st.markdown(f"⚠️ **高波动体制** — 跌破对冲墙，做市商 delta 对冲会加速下跌。优先防守。")

        if not pd.isna(ivr):
            if ivr > 70:
                st.markdown(f"💰 IV排名 {ivr:.0f}% — 期权昂贵，适合卖出策略 (short strangle / iron condor)")
            elif ivr < 25:
                st.markdown(f"🏷️ IV排名 {ivr:.0f}% — 期权便宜，适合买入策略 (debit spread / straddle)")

        if not pd.isna(result["5d DPI"]) and result["5d DPI"] > 55:
            st.markdown(f"🏦 5日DPI {result['5d DPI']:.0f}% — 机构暗池持续吸筹，逢低做多有支撑。")


if __name__ == "__main__":
    main()
