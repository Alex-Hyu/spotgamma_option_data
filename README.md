# SpotGamma Options Flow Analysis System

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open browser → Upload your SpotGamma CSV → Done.

## System Architecture

### Layer 1: Macro Structure (Fixed Watchlist)
Monitors key ETFs and Mag7 to determine market regime:
- **Index**: SPY, QQQ, IWM, DIA
- **Volatility**: VIX, UVXY
- **Mag 7**: NVDA, AAPL, MSFT, AMZN, GOOGL, META, TSLA
- **Bonds**: TLT, HYG, LQD
- **Commodities**: GLD, SLV, USO, UNG
- **Crypto**: IBIT, ETHE
- **Sectors**: XLF, XLE, XLK, XLV, SMH, ARKK

### Layer 2: Stock Scoring (-100 to +100)
10-dimension scoring model applied to all stocks in the CSV.

## Data Format
Standard SpotGamma datatable CSV export. 
T-1 close data, analyzed before T open.
