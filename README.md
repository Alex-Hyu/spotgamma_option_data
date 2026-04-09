# SpotGamma Options Flow System v2

## Quick Start
```bash
pip install streamlit pandas numpy
streamlit run app_v2.py
```

## What it does

### Layer 1: Macro Structure (6 sub-judgments)

| # | Sub-judgment | Inputs | Outputs |
|---|-------------|--------|---------|
| 1 | **Equity Regime** | SPY, QQQ, IWM, DIA | full-breakout / largecap-breakout / mean-rev / risk-divergence / risk-off |
| 2 | **Vol Regime** | VIX (level + structure), SPY/QQQ IV surface | vol-suppressed / normal / elevated / high / crisis |
| 3 | **Rates Regime** | TLT × HYG | easing-bid / flight-to-quality / growth-confidence / rate-stress |
| 4 | **Sector Rotation** | SMH, XLF, XLE, XLK, XLV, XLU, XBI, ARKK | offense-tech / offense-cyclical / defense / broad-riskon / broad-riskoff |
| 5 | **Cross-Asset** | GLD, SLV, USO, UNG, IBIT | safe-haven / inflation / stagflation / demand-shock / supply-crisis |
| 6 | **Institutional** | DPI across indices + sectors | heavy-accumulation / accumulation / mixed / institutional-caution |

These 6 dimensions are synthesized into **QQQ Trading Guidance**:
- Direction (bull → bear)
- Strategy recommendations
- Key price levels
- Risk alerts

### Layer 2: Stock Scoring (-100 to +100)
Applied to every stock in the CSV. 10 scoring dimensions.

## CSV Requirements
- Standard SpotGamma datatable export
- Must include the standard 40 columns
- For full Layer 1 coverage, include: SPY, QQQ, IWM, DIA, VIX, TLT, HYG, SMH, XLF, XLE, XLK, XLV, XLU, XBI, ARKK, GLD, SLV, USO, UNG, IBIT, plus Mag7
