"""
SpotGamma Options Flow Analysis System
=======================================
Two-layer system:
  Layer 1 — Macro Structure: Fixed watchlist ETFs + Mag7 for market regime
  Layer 2 — Stock Scoring: Quantitative scoring for individual stocks

Usage:
  streamlit run app.py

Upload your SpotGamma CSV (T-1 data) and the system will auto-analyze.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io

# ══════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SpotGamma Flow System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──
st.markdown("""
<style>
    /* Clean up padding */
    .block-container { padding-top: 2rem; }
    
    /* Metric cards */
    .metric-card {
        background: var(--secondary-background-color);
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 12px;
        color: #888;
        margin-bottom: 2px;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 600;
    }
    .metric-delta-pos { color: #1D9E75; font-size: 13px; }
    .metric-delta-neg { color: #E24B4A; font-size: 13px; }
    
    /* Regime badges */
    .regime-breakout {
        background: rgba(15,110,86,0.12);
        color: #0F6E56;
        padding: 3px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .regime-meanrev {
        background: rgba(24,95,165,0.12);
        color: #185FA5;
        padding: 3px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .regime-highvol {
        background: rgba(163,45,45,0.12);
        color: #A32D2D;
        padding: 3px 12px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    
    /* Score colors */
    .score-bull { color: #0F6E56; font-weight: 700; }
    .score-leanbull { color: #1D9E75; font-weight: 600; }
    .score-neutral { color: #888780; }
    .score-leanbear { color: #E24B4A; font-weight: 600; }
    .score-bear { color: #A32D2D; font-weight: 700; }
    
    /* Signal tags */
    .signal-bull {
        background: rgba(15,110,86,0.1);
        color: #085041;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        display: inline-block;
        margin: 2px 4px 2px 0;
    }
    .signal-bear {
        background: rgba(163,45,45,0.1);
        color: #791F1F;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        display: inline-block;
        margin: 2px 4px 2px 0;
    }
    .signal-warn {
        background: rgba(186,117,23,0.1);
        color: #854F0B;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        display: inline-block;
        margin: 2px 4px 2px 0;
    }
    .signal-info {
        background: rgba(55,138,221,0.1);
        color: #0C447C;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        display: inline-block;
        margin: 2px 4px 2px 0;
    }

    /* Reduce table font */
    .dataframe { font-size: 12px !important; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { width: 320px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# Data Processing
# ══════════════════════════════════════════════════════════════════════

MACRO_WATCHLIST = {
    "Index ETFs": ["SPY", "QQQ", "IWM", "DIA"],
    "Volatility": ["VIX", "UVXY"],
    "Mag 7": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"],
    "Bonds": ["TLT", "HYG", "LQD"],
    "Commodities": ["GLD", "SLV", "USO", "UNG"],
    "Crypto": ["IBIT", "ETHE"],
    "Sector ETFs": ["XLF", "XLE", "XLK", "XLV", "SMH", "ARKK"],
}

ALL_MACRO_SYMS = set()
for v in MACRO_WATCHLIST.values():
    ALL_MACRO_SYMS.update(v)


def parse_spotgamma_num(val):
    """Parse SpotGamma's special number format (e.g. '-1234 means negative)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == "" or s == "—":
        return np.nan
    # SpotGamma prefixes negatives with '
    if s.startswith("'-") or s.startswith("'-"):
        s = s.lstrip("'")
    elif s.startswith("'"):
        s = s[1:]
    try:
        return float(s)
    except ValueError:
        return np.nan


def normalize_columns(df):
    """Normalize column names (handle non-breaking spaces etc.)."""
    df.columns = [c.replace("\xa0", " ").strip() for c in df.columns]
    return df


def load_data(uploaded_file=None):
    """Load and preprocess SpotGamma CSV data."""
    if uploaded_file is not None:
        raw = uploaded_file.read()
        # Try different encodings
        for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
            try:
                text = raw.decode(enc)
                break
            except:
                continue
        df = pd.read_csv(io.StringIO(text))
    else:
        return None

    df = normalize_columns(df)

    # Parse numeric columns that may have SpotGamma's ' prefix
    num_cols_with_prefix = [
        "Call Gamma", "Put Gamma", "Delta Ratio", "NE Skew", "Skew"
    ]
    for col in num_cols_with_prefix:
        if col in df.columns:
            df[col] = df[col].apply(parse_spotgamma_num)

    # Standard numeric columns
    float_cols = [
        "Current Price", "Previous Close", "Stock Volume",
        "52 Week High", "52 Week Low",
        "Key Gamma Strike", "Key Delta Strike",
        "Hedge Wall", "Call Wall", "Put Wall",
        "Options Impact",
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

    # Normalize percentages (some are 0-1, some are 0-100)
    pct_cols_01 = ["IV Rank", "Garch Rank", "Skew Rank", "Next Exp Gamma", "Next Exp Delta"]
    for col in pct_cols_01:
        if col in df.columns:
            # If max <= 1, assume 0-1 scale → convert to 0-100
            if df[col].max() <= 1.01:
                df[col + " (pct)"] = df[col] * 100
            else:
                df[col + " (pct)"] = df[col]

    # DPI normalization: 5 day DPI might be 0-1 or 0-100
    if "5 day DPI" in df.columns:
        if df["5 day DPI"].max() <= 1.01:
            df["5d DPI (pct)"] = df["5 day DPI"] * 100
        else:
            df["5d DPI (pct)"] = df["5 day DPI"]
    if "DPI" in df.columns:
        if df["DPI"].max() <= 1.01:
            df["DPI (pct)"] = df["DPI"] * 100
        else:
            df["DPI (pct)"] = df["DPI"]

    # Computed columns
    df["Symbol"] = df["Symbol"].str.strip()
    df["Change %"] = (
        (df["Current Price"] - df["Previous Close"]) / df["Previous Close"] * 100
    )

    return df


# ══════════════════════════════════════════════════════════════════════
# Layer 1: Macro Structure Analysis
# ══════════════════════════════════════════════════════════════════════

def get_regime(row):
    """Determine regime based on price vs key levels."""
    price = row.get("Current Price", np.nan)
    hw = row.get("Hedge Wall", np.nan)
    cw = row.get("Call Wall", np.nan)

    if pd.isna(price) or pd.isna(hw):
        return "unknown"

    if price > hw:
        if not pd.isna(cw) and price > cw:
            return "breakout"
        return "mean-reversion"
    return "high-vol"


def regime_badge(regime):
    """Return HTML badge for regime."""
    if regime == "breakout":
        return '<span class="regime-breakout">▲ Breakout</span>'
    elif regime == "mean-reversion":
        return '<span class="regime-meanrev">◆ Mean-Rev</span>'
    elif regime == "high-vol":
        return '<span class="regime-highvol">▼ High-Vol</span>'
    return '<span style="color:#888;">—</span>'


def market_regime_summary(df):
    """Compute overall market regime from SPY + QQQ."""
    spy = df[df["Symbol"] == "SPY"]
    qqq = df[df["Symbol"] == "QQQ"]

    signals = []
    overall = "neutral"

    spy_regime = get_regime(spy.iloc[0]) if len(spy) > 0 else "unknown"
    qqq_regime = get_regime(qqq.iloc[0]) if len(qqq) > 0 else "unknown"

    if spy_regime == "breakout" and qqq_regime == "breakout":
        overall = "risk-on-breakout"
        signals.append("🟢 SPY + QQQ 均突破 Call Wall — 做市商正在被迫追涨对冲 (dealer squeeze)")
    elif spy_regime in ("breakout", "mean-reversion") and qqq_regime in ("breakout", "mean-reversion"):
        overall = "risk-on-stable"
        signals.append("🔵 SPY + QQQ 在 Hedge Wall 之上 — 均值回归环境，适合高抛低吸")
    else:
        overall = "risk-off"
        signals.append("🔴 指数跌破 Hedge Wall — 高波动趋势体制，已实现波动率将放大")

    # VIX signals
    vix = df[df["Symbol"] == "VIX"]
    if len(vix) > 0:
        vix_price = vix.iloc[0]["Current Price"]
        vix_chg = vix.iloc[0].get("Change %", 0)
        if not pd.isna(vix_price):
            if vix_price < 15:
                signals.append(f"⚠️ VIX {vix_price:.1f} — 极度自满，尾部风险被低估")
            elif vix_price < 20:
                signals.append(f"🟢 VIX {vix_price:.1f} — 低波动环境，卖 premium 友好")
            elif vix_price < 25:
                signals.append(f"🟡 VIX {vix_price:.1f} — 中等波动，保持平衡")
            else:
                signals.append(f"🔴 VIX {vix_price:.1f} — 恐慌水平，做空 vol 需谨慎")
            
            vix_ne_gamma = vix.iloc[0].get("Next Exp Gamma (pct)", np.nan)
            if not pd.isna(vix_ne_gamma) and vix_ne_gamma > 25:
                signals.append(f"⚡ VIX {vix_ne_gamma:.0f}% gamma 即将到期 — OPEX 前后波动率可能剧变")

    # TLT (bond) signal
    tlt = df[df["Symbol"] == "TLT"]
    if len(tlt) > 0:
        tlt_regime = get_regime(tlt.iloc[0])
        if tlt_regime == "breakout":
            signals.append("📈 TLT 突破 Call Wall — 债券强势，暗示降息预期或避险需求")
        elif tlt_regime == "high-vol":
            signals.append("📉 TLT 跌破 Hedge Wall — 利率压力，成长股承压")

    # GLD/USO cross-asset
    gld = df[df["Symbol"] == "GLD"]
    if len(gld) > 0:
        gld_chg = gld.iloc[0].get("Change %", 0)
        if not pd.isna(gld_chg) and gld_chg > 2:
            signals.append(f"🥇 GLD +{gld_chg:.1f}% — 黄金走强，避险资金流入")

    uso = df[df["Symbol"] == "USO"]
    if len(uso) > 0:
        uso_chg = uso.iloc[0].get("Change %", 0)
        if not pd.isna(uso_chg) and uso_chg < -5:
            signals.append(f"🛢️ USO {uso_chg:.1f}% — 原油暴跌，衰退信号或供应冲击")

    # Skew divergence across indices
    for sym_name in ["SPY", "QQQ"]:
        sym_df = df[df["Symbol"] == sym_name]
        if len(sym_df) > 0:
            ne_skew = sym_df.iloc[0].get("NE Skew", np.nan)
            skew_30 = sym_df.iloc[0].get("Skew", np.nan)
            skew_rank = sym_df.iloc[0].get("Skew Rank (pct)", np.nan)
            if not pd.isna(ne_skew) and not pd.isna(skew_30):
                if ne_skew > 0.1 and skew_30 < 0:
                    signals.append(f"⚡ {sym_name} NE Skew 飙升但30天 Skew 平稳 — 短期事件风险（财报/数据）")
                if not pd.isna(skew_rank) and skew_rank < 15:
                    signals.append(f"⚠️ {sym_name} Skew Rank {skew_rank:.0f}% — Put 保护极其便宜，适合买尾部对冲")

    return overall, signals


# ══════════════════════════════════════════════════════════════════════
# Layer 2: Individual Stock Scoring
# ══════════════════════════════════════════════════════════════════════

def score_stock(row):
    """
    Score a stock from -100 (extreme bearish) to +100 (extreme bullish).
    
    Scoring dimensions and weights:
    ─────────────────────────────────────────────────
    1. Regime (price vs HW/CW/PW)         ±25 pts
    2. Call/Put Volume flow               ±12 pts
    3. Volume Ratio (ATM delta)           ±8 pts
    4. Gamma Ratio (put/call gamma)       ±15 pts
    5. Delta Ratio (directional)          ±10 pts
    6. NE Skew (short-term fear)          ±10 pts
    7. Skew divergence (NE vs 30d)        ±5 pts
    8. DPI institutional flow             ±10 pts
    9. IV/Garch context                   info only
    10. Gamma concentration               warning only
    ─────────────────────────────────────────────────
    """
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
    delta_ratio_raw = row.get("Delta Ratio", np.nan)
    ne_skew = row.get("NE Skew", np.nan)
    skew = row.get("Skew", np.nan)

    iv_rank = row.get("IV Rank (pct)", np.nan)
    garch_rank = row.get("Garch Rank (pct)", np.nan)
    dpi5 = row.get("5d DPI (pct)", np.nan)
    ne_gamma = row.get("Next Exp Gamma (pct)", np.nan)
    implied_move = row.get("Options Implied Move", np.nan)
    rv = row.get("1 M RV", np.nan)
    iv = row.get("1 M IV", np.nan)

    if pd.isna(price) or pd.isna(hw):
        return None

    delta_ratio = abs(delta_ratio_raw) if not pd.isna(delta_ratio_raw) else np.nan
    chg = ((price - prev) / prev * 100) if not pd.isna(prev) and prev != 0 else 0

    score = 0
    signals = []

    # ── 1. REGIME SCORE (±25) ──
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

    # ── 2. CALL/PUT VOLUME FLOW (±12) ──
    if not pd.isna(call_vol) and not pd.isna(put_vol) and call_vol > 0:
        pc_vol = put_vol / call_vol
        if pc_vol > 1.5:
            if price > hw:
                # Contrarian: heavy put OI above HW → fuel for squeeze
                score += 8
                signals.append((f"High P/C vol {pc_vol:.1f} + above HW (contrarian bull)", +8, "bull"))
            else:
                score -= 10
                signals.append((f"Heavy put volume {pc_vol:.1f} + below HW", -10, "bear"))
        elif pc_vol < 0.7:
            score += 5
            signals.append((f"Call-heavy volume {pc_vol:.2f}", +5, "bull"))

    # ── 3. VOLUME RATIO — ATM delta concentration (±8) ──
    if not pd.isna(vol_ratio):
        if vol_ratio > 1.5:
            score += 5
            signals.append((f"ATM put delta high {vol_ratio:.2f} → post-exp squeeze potential", +5, "bull"))
        elif vol_ratio > 2.5:
            score += 8
            signals.append((f"Extreme ATM put delta {vol_ratio:.2f} → strong squeeze setup", +8, "bull"))
        elif vol_ratio < 0.5:
            score += 3
            signals.append((f"ATM call dominant {vol_ratio:.2f}", +3, "bull"))

    # ── 4. GAMMA RATIO (±15) ──
    if not pd.isna(gamma_ratio):
        if gamma_ratio > 2.0:
            score -= 12
            signals.append((f"Put gamma dominant {gamma_ratio:.2f} → strong downward pressure", -12, "bear"))
        elif gamma_ratio > 1.5:
            score -= 8
            signals.append((f"Put gamma elevated {gamma_ratio:.2f}", -8, "bear"))
        elif gamma_ratio < 0.5:
            score += 12
            signals.append((f"Call gamma dominant {gamma_ratio:.2f} → strong upward support", +12, "bull"))
        elif gamma_ratio < 0.7:
            score += 6
            signals.append((f"Call gamma lean {gamma_ratio:.2f}", +6, "bull"))

    # ── 5. DELTA RATIO (±10) ──
    if not pd.isna(delta_ratio):
        if delta_ratio > 2.0:
            score -= 8
            signals.append((f"Extreme put delta ratio {delta_ratio:.1f}", -8, "bear"))
        elif delta_ratio > 1.5:
            score -= 5
            signals.append((f"High put delta ratio {delta_ratio:.1f}", -5, "bear"))
        elif delta_ratio < 0.5:
            score += 5
            signals.append(("Call delta dominant", +5, "bull"))

    # ── 6. NE SKEW — short-term sentiment (±10) ──
    if not pd.isna(ne_skew):
        if ne_skew < -0.2:
            score += 7
            signals.append((f"Low NE Skew {ne_skew:.3f} → strong bullish sentiment", +7, "bull"))
        elif ne_skew < -0.1:
            score += 4
            signals.append((f"Negative NE Skew {ne_skew:.3f}", +4, "bull"))
        elif ne_skew > 0.15:
            score -= 8
            signals.append((f"High NE Skew {ne_skew:.3f} → short-term fear", -8, "bear"))
        elif ne_skew > 0.05:
            score -= 4
            signals.append((f"Elevated NE Skew {ne_skew:.3f}", -4, "bear"))

    # ── 7. SKEW DIVERGENCE (±5) ──
    if not pd.isna(ne_skew) and not pd.isna(skew):
        skew_div = ne_skew - skew
        if skew_div > 0.15:
            score -= 5
            signals.append(("NE Skew spike vs 30d → event risk", -5, "bear"))
        elif skew_div < -0.15:
            score += 3
            signals.append(("NE Skew drop vs 30d → near-term complacency", +3, "bull"))

    # ── 8. DPI INSTITUTIONAL FLOW (±10) ──
    if not pd.isna(dpi5):
        if dpi5 > 60:
            score += 10
            signals.append((f"Strong institutional DPI {dpi5:.0f}%", +10, "bull"))
        elif dpi5 > 50:
            score += 6
            signals.append((f"Institutional DPI above 50% ({dpi5:.0f}%)", +6, "bull"))
        elif dpi5 < 30:
            score -= 3
            signals.append((f"Low DPI {dpi5:.0f}% → weak institutional interest", -3, "info"))

    # ── 9. IV RANK / GARCH — context signals (no score, info only) ──
    if not pd.isna(iv_rank):
        if iv_rank > 70:
            signals.append((f"IV Rank {iv_rank:.0f}% → options expensive, sell premium", 0, "info"))
        elif iv_rank < 25:
            signals.append((f"IV Rank {iv_rank:.0f}% → options cheap, buy premium", 0, "info"))

    if not pd.isna(garch_rank) and garch_rank > 50:
        signals.append((f"Garch Rank {garch_rank:.0f}% → entering volatile regime", 0, "warn"))

    if not pd.isna(iv) and not pd.isna(rv):
        iv_premium = iv - rv
        if iv_premium > 0.1:
            signals.append((f"IV > RV by {iv_premium:.1%} → vol overpriced", 0, "info"))
        elif iv_premium < -0.05:
            signals.append((f"RV > IV by {abs(iv_premium):.1%} → vol underpriced", 0, "warn"))

    # ── 10. GAMMA CONCENTRATION (warning) ──
    if not pd.isna(ne_gamma) and ne_gamma > 25:
        signals.append((f"{ne_gamma:.0f}% gamma expiring next → OPEX vol risk", 0, "warn"))

    # Clamp score
    score = max(-100, min(100, score))

    # Direction label
    if score >= 20:
        direction = "bullish"
    elif score >= 10:
        direction = "lean-bull"
    elif score <= -20:
        direction = "bearish"
    elif score <= -10:
        direction = "lean-bear"
    else:
        direction = "neutral"

    regime = get_regime(row)

    return {
        "Symbol": row.get("Symbol", ""),
        "Price": price,
        "Change %": chg,
        "Score": score,
        "Direction": direction,
        "Regime": regime,
        "Signals": signals,
        "Hedge Wall": hw,
        "Call Wall": cw,
        "Put Wall": pw,
        "Key Gamma": kg,
        "Implied Move": implied_move,
        "Gamma Ratio": gamma_ratio,
        "Volume Ratio": vol_ratio,
        "IV Rank": iv_rank,
        "Garch Rank": garch_rank,
        "5d DPI": dpi5,
        "Call Vol": call_vol,
        "Put Vol": put_vol,
        "NE Skew": ne_skew,
        "Skew": skew,
    }


def score_all_stocks(df):
    """Score all stocks in the dataframe."""
    results = []
    for _, row in df.iterrows():
        result = score_stock(row)
        if result is not None:
            results.append(result)
    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════
# UI Rendering
# ══════════════════════════════════════════════════════════════════════

def render_regime_badge(regime):
    """Return styled regime text."""
    if regime == "breakout":
        return "🟢 Breakout"
    elif regime == "mean-reversion":
        return "🔵 Mean-Rev"
    elif regime == "high-vol":
        return "🔴 High-Vol"
    return "⚪ N/A"


def render_score(score):
    """Return colored score string."""
    if score >= 20:
        return f"🟢 **+{score}**"
    elif score >= 10:
        return f"🟡 +{score}"
    elif score <= -20:
        return f"🔴 **{score}**"
    elif score <= -10:
        return f"🟠 {score}"
    else:
        return f"⚪ {score}"


def render_signal_html(signals):
    """Render signal tags as HTML."""
    html = ""
    for label, pts, stype in signals:
        css_class = f"signal-{stype}"
        prefix = ""
        if pts != 0:
            prefix = f"<b>{'+' if pts > 0 else ''}{pts}</b> "
        html += f'<span class="{css_class}">{prefix}{label}</span>'
    return html


def render_level_bar(price, hw, cw, pw, kg=None, im=None):
    """Render a simple text-based level indicator."""
    if pd.isna(price) or pd.isna(pw) or pd.isna(cw):
        return ""

    levels = []
    if not pd.isna(pw):
        levels.append(("PW", pw, "🔴"))
    if not pd.isna(hw):
        levels.append(("HW", hw, "🟡"))
    if not pd.isna(cw):
        levels.append(("CW", cw, "🔵"))
    if not pd.isna(kg):
        levels.append(("KG", kg, "🟣"))

    parts = []
    for name, val, emoji in sorted(levels, key=lambda x: x[1]):
        if price > val:
            parts.append(f"{emoji}{name} {val:.0f} ✓")
        else:
            parts.append(f"{emoji}{name} {val:.0f}")

    return " | ".join(parts) + f" | 📍 Price {price:.2f}"


def render_macro_card(row, df):
    """Render a single macro watchlist card."""
    sym = row["Symbol"]
    price = row.get("Current Price", np.nan)
    prev = row.get("Previous Close", np.nan)
    chg = row.get("Change %", np.nan)
    hw = row.get("Hedge Wall", np.nan)
    cw = row.get("Call Wall", np.nan)
    pw = row.get("Put Wall", np.nan)
    kg = row.get("Key Gamma Strike", np.nan)
    im = row.get("Options Implied Move", np.nan)
    iv_rank = row.get("IV Rank (pct)", np.nan)
    garch = row.get("Garch Rank (pct)", np.nan)
    dpi5 = row.get("5d DPI (pct)", np.nan)
    ne_gamma = row.get("Next Exp Gamma (pct)", np.nan)
    ne_skew = row.get("NE Skew", np.nan)
    skew_val = row.get("Skew", np.nan)
    top_gamma_exp = row.get("Top Gamma Exp", "—")
    rv = row.get("1 M RV", np.nan)
    iv = row.get("1 M IV", np.nan)

    regime = get_regime(row)

    # Price and change
    chg_color = "green" if chg >= 0 else "red"
    chg_str = f"+{chg:.2f}%" if chg >= 0 else f"{chg:.2f}%"

    st.markdown(f"**{sym}** — ${price:.2f} :{chg_color}[{chg_str}]")

    # Regime
    st.markdown(f"Regime: {render_regime_badge(regime)}")

    # Level map
    st.caption(render_level_bar(price, hw, cw, pw, kg, im))

    # Key metrics grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("IV Rank", f"{iv_rank:.0f}%" if not pd.isna(iv_rank) else "—")
    with col2:
        st.metric("Garch", f"{garch:.0f}%" if not pd.isna(garch) else "—")
    with col3:
        dpi_delta = None
        st.metric(
            "5d DPI",
            f"{dpi5:.0f}%" if not pd.isna(dpi5) else "—",
        )
    with col4:
        st.metric("Impl Move", f"±${im:.1f}" if not pd.isna(im) else "—")

    # Warnings
    warnings = []
    if not pd.isna(ne_gamma) and ne_gamma > 25:
        warnings.append(f"⚡ {ne_gamma:.0f}% gamma expiring next | Top Exp: {top_gamma_exp}")
    if not pd.isna(ne_skew) and ne_skew > 0.1:
        warnings.append(f"⚠️ NE Skew {ne_skew:.3f} — short-term fear elevated")
    if not pd.isna(iv) and not pd.isna(rv) and iv - rv > 0.1:
        warnings.append(f"💰 IV ({iv:.1%}) > RV ({rv:.1%}) — vol overpriced")

    if warnings:
        for w in warnings:
            st.caption(w)


# ══════════════════════════════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════════════════════════════

def main():
    st.title("📊 SpotGamma Options Flow System")
    st.caption("Two-layer analysis: Macro Structure → Individual Stock Scoring")

    # ── Sidebar: Data Upload ──
    with st.sidebar:
        st.header("📁 Data Input")
        uploaded_file = st.file_uploader(
            "Upload SpotGamma CSV (T-1 data)",
            type=["csv"],
            help="Upload the daily SpotGamma datatable CSV. Supports any number of tickers.",
        )

        st.divider()

        st.header("⚙️ Settings")
        
        # Custom watchlist
        st.subheader("Macro Watchlist")
        custom_syms = st.text_input(
            "Add custom symbols (comma-separated)",
            placeholder="e.g. AMD, COIN, SOFI",
            help="These will be added to the macro watchlist",
        )

        st.divider()
        
        # Scoring filters
        st.subheader("Stock Scoring Filters")
        min_score = st.slider("Min score", -100, 100, -100)
        max_score = st.slider("Max score", -100, 100, 100)
        regime_filter = st.multiselect(
            "Regime filter",
            ["breakout", "mean-reversion", "high-vol"],
            default=["breakout", "mean-reversion", "high-vol"],
        )

        st.divider()
        st.caption("System v1.0 | Built for pre-market analysis")

    # ── Load Data ──
    if uploaded_file is None:
        st.info("👆 Upload your SpotGamma CSV in the sidebar to begin analysis.")
        
        st.markdown("---")
        st.subheader("System Architecture")
        st.markdown("""
        **Layer 1 — Macro Structure Observation**
        - Fixed watchlist: SPY, QQQ, IWM, VIX, TLT, GLD, SLV, USO, IBIT + Mag7
        - Determines market regime (breakout / mean-reversion / high-vol)
        - Cross-asset signals (bond-equity, commodity, vol surface)
        
        **Layer 2 — Individual Stock Scoring**
        - 10-dimension scoring model, -100 to +100
        - Based on: regime, volume flow, gamma/delta ratios, skew, DPI
        - Click any stock to see full signal breakdown
        """)
        
        # Show scoring methodology
        with st.expander("📐 Scoring Methodology Detail"):
            st.markdown("""
            | Dimension | Weight | Logic |
            |-----------|--------|-------|
            | Regime (price vs HW/CW) | ±25 | Above HW +10, above CW +15, below HW -15, below PW -10 |
            | Call/Put Volume | ±12 | P/C > 1.5 + above HW → contrarian bull +8; below HW → bear -10 |
            | Volume Ratio (ATM) | ±8 | High ATM put delta → post-exp squeeze potential |
            | Gamma Ratio | ±15 | Put gamma > 1.5 → downward pressure; < 0.5 → support |
            | Delta Ratio | ±10 | High put delta → directional sell pressure |
            | NE Skew | ±10 | Negative → bullish; > 0.15 → fear |
            | Skew Divergence | ±5 | NE spike vs 30d → event risk |
            | DPI (5d) | ±10 | > 60% strong institutional; > 50% positive |
            | IV Rank / Garch | info | Strategy context (buy vs sell premium) |
            | Gamma Concentration | warn | > 25% next exp → OPEX vol risk |
            """)
        return

    df = load_data(uploaded_file)
    if df is None or len(df) == 0:
        st.error("Failed to parse CSV. Please check the file format.")
        return

    st.success(f"✅ Loaded {len(df)} tickers from {uploaded_file.name}")

    # ── Tab Navigation ──
    tab1, tab2, tab3 = st.tabs([
        "🌍 Layer 1: Macro Structure",
        "📊 Layer 2: Stock Scoring",
        "🔍 Deep Dive",
    ])

    # ══════════════════════════════════════════════════════════════
    # TAB 1: MACRO STRUCTURE
    # ══════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("Market Regime Assessment")

        # Overall regime
        overall, macro_signals = market_regime_summary(df)

        if overall == "risk-on-breakout":
            st.success("🟢 **RISK-ON BREAKOUT** — Dealer squeeze active, momentum strong")
        elif overall == "risk-on-stable":
            st.info("🔵 **RISK-ON STABLE** — Mean-reversion environment, range-bound")
        else:
            st.error("🔴 **RISK-OFF** — High volatility regime, protect capital")

        for sig in macro_signals:
            st.markdown(f"- {sig}")

        st.markdown("---")

        # Render macro watchlist by category
        # Merge custom symbols
        custom_list = []
        if custom_syms:
            custom_list = [s.strip().upper() for s in custom_syms.split(",") if s.strip()]

        for cat, syms in MACRO_WATCHLIST.items():
            cat_df = df[df["Symbol"].isin(syms)]
            if len(cat_df) == 0:
                continue

            st.subheader(cat)
            cols = st.columns(min(len(cat_df), 4))
            for i, (_, row) in enumerate(cat_df.iterrows()):
                with cols[i % len(cols)]:
                    with st.container(border=True):
                        render_macro_card(row, df)

        # Custom symbols
        if custom_list:
            custom_df = df[df["Symbol"].isin(custom_list)]
            if len(custom_df) > 0:
                st.subheader("📌 Custom Watchlist")
                cols = st.columns(min(len(custom_df), 4))
                for i, (_, row) in enumerate(custom_df.iterrows()):
                    with cols[i % len(cols)]:
                        with st.container(border=True):
                            render_macro_card(row, df)

    # ══════════════════════════════════════════════════════════════
    # TAB 2: STOCK SCORING
    # ══════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("Individual Stock Scoring")

        scored = score_all_stocks(df)
        if len(scored) == 0:
            st.warning("No stocks could be scored. Check data format.")
            return

        # Apply filters
        filtered = scored[
            (scored["Score"] >= min_score)
            & (scored["Score"] <= max_score)
            & (scored["Regime"].isin(regime_filter))
        ].sort_values("Score", ascending=False)

        # Summary stats
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total scored", len(scored))
        with col2:
            bull_count = len(scored[scored["Score"] >= 20])
            st.metric("Bullish (≥+20)", bull_count)
        with col3:
            bear_count = len(scored[scored["Score"] <= -20])
            st.metric("Bearish (≤-20)", bear_count)
        with col4:
            breakout_count = len(scored[scored["Regime"] == "breakout"])
            st.metric("Breakout", breakout_count)
        with col5:
            highvol_count = len(scored[scored["Regime"] == "high-vol"])
            st.metric("High-vol", highvol_count)

        st.markdown("---")

        # Sorting
        sort_col = st.selectbox(
            "Sort by",
            ["Score", "Change %", "5d DPI", "IV Rank", "Gamma Ratio"],
            index=0,
        )
        sort_asc = st.checkbox("Ascending", value=False)
        filtered = filtered.sort_values(sort_col, ascending=sort_asc, na_position="last")

        st.caption(f"Showing {len(filtered)} / {len(scored)} tickers")

        # Render table
        for _, stock in filtered.iterrows():
            sym = stock["Symbol"]
            score = stock["Score"]
            chg = stock["Change %"]
            regime = stock["Regime"]
            signals = stock["Signals"]

            chg_str = f"+{chg:.1f}%" if chg >= 0 else f"{chg:.1f}%"
            chg_color = "green" if chg >= 0 else "red"

            with st.expander(
                f"**{sym}** — {render_score(score)} | :{chg_color}[{chg_str}] | {render_regime_badge(regime)} | GR: {stock['Gamma Ratio']:.2f if not pd.isna(stock['Gamma Ratio']) else '—'} | DPI: {stock['5d DPI']:.0f}%" if not pd.isna(stock['5d DPI']) else f"**{sym}** — {render_score(score)} | :{chg_color}[{chg_str}] | {render_regime_badge(regime)}",
                expanded=False,
            ):
                # Level map
                st.caption(
                    render_level_bar(
                        stock["Price"],
                        stock["Hedge Wall"],
                        stock["Call Wall"],
                        stock["Put Wall"],
                        stock["Key Gamma"],
                        stock["Implied Move"],
                    )
                )

                if not pd.isna(stock.get("Implied Move", np.nan)):
                    p = stock["Price"]
                    im = stock["Implied Move"]
                    st.caption(f"Implied range: [{p-im:.1f}, {p+im:.1f}]")

                # Metrics row
                mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                with mc1:
                    st.metric("IV Rank", f"{stock['IV Rank']:.0f}%" if not pd.isna(stock["IV Rank"]) else "—")
                with mc2:
                    st.metric("Garch", f"{stock['Garch Rank']:.0f}%" if not pd.isna(stock["Garch Rank"]) else "—")
                with mc3:
                    st.metric("Vol Ratio", f"{stock['Volume Ratio']:.2f}" if not pd.isna(stock["Volume Ratio"]) else "—")
                with mc4:
                    cv = stock.get("Call Vol", np.nan)
                    pv = stock.get("Put Vol", np.nan)
                    if not pd.isna(cv):
                        st.metric("Call Vol", f"{int(cv):,}")
                    else:
                        st.metric("Call Vol", "—")
                with mc5:
                    if not pd.isna(pv):
                        st.metric("Put Vol", f"{int(pv):,}")
                    else:
                        st.metric("Put Vol", "—")

                # Signal breakdown
                st.markdown("**Signal breakdown:**")
                html = render_signal_html(signals)
                st.markdown(html, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    # TAB 3: DEEP DIVE
    # ══════════════════════════════════════════════════════════════
    with tab3:
        st.subheader("Deep Dive — Single Stock Analysis")

        scored = score_all_stocks(df)
        all_syms = sorted(df["Symbol"].unique())
        selected_sym = st.selectbox("Select symbol", all_syms, index=all_syms.index("QQQ") if "QQQ" in all_syms else 0)

        row = df[df["Symbol"] == selected_sym]
        if len(row) == 0:
            st.warning("No data for this symbol.")
            return

        row = row.iloc[0]
        result = score_stock(row)

        if result is None:
            st.warning("Cannot score this symbol (missing key data).")
            return

        # Header
        price = result["Price"]
        chg = result["Change %"]
        score = result["Score"]

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown(f"## {selected_sym} — ${price:.2f}")
            chg_str = f"+{chg:.2f}%" if chg >= 0 else f"{chg:.2f}%"
            chg_color = "green" if chg >= 0 else "red"
            st.markdown(f":{chg_color}[{chg_str}] from previous close")
        with col2:
            st.metric("Score", f"{'+' if score > 0 else ''}{score}", delta=result["Direction"])
        with col3:
            st.markdown(f"**Regime:** {render_regime_badge(result['Regime'])}")

        st.markdown("---")

        # Key levels
        st.subheader("Key Levels Map")
        hw = result["Hedge Wall"]
        cw = result["Call Wall"]
        pw = result["Put Wall"]
        kg = result["Key Gamma"]
        im = result["Implied Move"]

        levels_data = []
        if not pd.isna(pw):
            levels_data.append({"Level": "Put Wall", "Price": pw, "vs Current": f"{((price-pw)/price)*100:+.1f}%", "Status": "Above ✓" if price > pw else "BELOW ⚠️"})
        if not pd.isna(hw):
            levels_data.append({"Level": "Hedge Wall", "Price": hw, "vs Current": f"{((price-hw)/price)*100:+.1f}%", "Status": "Above ✓" if price > hw else "BELOW ⚠️"})
        if not pd.isna(cw):
            levels_data.append({"Level": "Call Wall", "Price": cw, "vs Current": f"{((price-cw)/price)*100:+.1f}%", "Status": "Above 🚀" if price > cw else "Below"})
        if not pd.isna(kg):
            levels_data.append({"Level": "Key Gamma", "Price": kg, "vs Current": f"{((price-kg)/price)*100:+.1f}%", "Status": "Above" if price > kg else "Below"})
        if not pd.isna(im):
            levels_data.append({"Level": "Implied Low", "Price": round(price - im, 2), "vs Current": f"-${im:.2f}", "Status": "—"})
            levels_data.append({"Level": "Implied High", "Price": round(price + im, 2), "vs Current": f"+${im:.2f}", "Status": "—"})

        st.dataframe(pd.DataFrame(levels_data), use_container_width=True, hide_index=True)

        # All metrics
        st.subheader("Options Flow Metrics")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("IV Rank", f"{result['IV Rank']:.0f}%" if not pd.isna(result["IV Rank"]) else "—")
            st.metric("Garch Rank", f"{result['Garch Rank']:.0f}%" if not pd.isna(result["Garch Rank"]) else "—")
        with m2:
            st.metric("Gamma Ratio", f"{result['Gamma Ratio']:.3f}" if not pd.isna(result["Gamma Ratio"]) else "—")
            st.metric("Volume Ratio", f"{result['Volume Ratio']:.3f}" if not pd.isna(result["Volume Ratio"]) else "—")
        with m3:
            st.metric("5d DPI", f"{result['5d DPI']:.1f}%" if not pd.isna(result["5d DPI"]) else "—")
            st.metric("NE Skew", f"{result['NE Skew']:.4f}" if not pd.isna(result["NE Skew"]) else "—")
        with m4:
            cv = result.get("Call Vol", np.nan)
            pv = result.get("Put Vol", np.nan)
            st.metric("Call Volume", f"{int(cv):,}" if not pd.isna(cv) else "—")
            st.metric("Put Volume", f"{int(pv):,}" if not pd.isna(pv) else "—")

        # Signal breakdown
        st.subheader("Signal Breakdown")
        for label, pts, stype in result["Signals"]:
            if stype == "bull":
                icon = "🟢"
                pts_str = f"**+{pts}**" if pts != 0 else ""
            elif stype == "bear":
                icon = "🔴"
                pts_str = f"**{pts}**" if pts != 0 else ""
            elif stype == "warn":
                icon = "⚠️"
                pts_str = ""
            else:
                icon = "ℹ️"
                pts_str = ""
            st.markdown(f"{icon} {pts_str} {label}")

        # Trading implications
        st.subheader("Trading Implications")
        implications = []

        if result["Regime"] == "breakout":
            implications.append("📈 **Breakout regime** — 价格已突破 Call Wall，做市商被迫追涨。追多用 bull call spread 控制成本。")
            if not pd.isna(kg):
                implications.append(f"🎯 **Key Gamma {kg}** 是回踩支撑，不破可加仓。")
        elif result["Regime"] == "mean-reversion":
            implications.append(f"📊 **均值回归区** — HW {hw} 是支撑，CW {cw} 是阻力。适合区间交易 / iron condor。")
        else:
            implications.append(f"⚠️ **高波动体制** — 跌破 HW {hw}，做市商 hedging 会加速下跌。优先防守。")

        if not pd.isna(result["IV Rank"]):
            if result["IV Rank"] > 70:
                implications.append(f"💰 IV Rank {result['IV Rank']:.0f}% — 期权昂贵，适合 **卖出策略** (short strangle / iron condor)")
            elif result["IV Rank"] < 25:
                implications.append(f"🏷️ IV Rank {result['IV Rank']:.0f}% — 期权便宜，适合 **买入策略** (debit spread / long straddle)")

        if not pd.isna(result["5d DPI"]) and result["5d DPI"] > 55:
            implications.append(f"🏦 机构暗池 DPI {result['5d DPI']:.0f}% — 持续吸筹，逢低做多有机构支撑。")

        for imp in implications:
            st.markdown(imp)


if __name__ == "__main__":
    main()
