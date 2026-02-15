# Trading Backtest — BTC Perpetual Futures

Backtesting de strategies de scalping/daytrading sur BTC/USDT Perpetual (Binance) via l'API Coinalyze.

## Resultats

11 strategies testees, **1 seule validee en walk-forward** :

### BB+StochRSI Mean Reversion (1h, 2x levier, SL 1.5%, TP 3%)
- **Return:** +26.1% sur 3 mois
- **Sharpe:** 3.64
- **Max Drawdown:** -6.8%
- **Win Rate:** 58.3%
- **Walk-forward:** 80% des folds positifs (4/5)
- **Trades:** ~12 sur 3 mois, hold moyen ~18h

## Strategies testees

| # | Strategie | Type | Verdict |
|---|-----------|------|---------|
| 1 | EMA+RSI Momentum | Momentum | Non fiable |
| 2 | **BB+StochRSI Reversion** | Mean Reversion | **APPLICABLE** |
| 3 | VWAP Volume Scalper | Volume | Non fiable |
| 4 | Supertrend+MACD | Momentum | Fragile |
| 5 | Donchian Breakout | Breakout | Fragile |
| 6 | RSI(2) Reversion | Mean Reversion | Fragile |
| 7 | Multi Confluence | Multi-indicator | Fragile |
| 8 | OBV+Keltner | Volume divergence | Non fiable |
| 9 | Funding+OI Contrarian | Derivatives | Pas assez de signaux |
| 10 | Volume Delta Momentum | Volume | Fragile |
| 11 | Hybride (regime-based) | Combinaison | Non fiable |

## Architecture

```
data_fetcher.py     # API Coinalyze — OHLCV + OI + Funding + Liquidations + L/S ratio
strategies.py       # 11 strategies avec indicateurs techniques
backtester.py       # Moteur de backtest (trailing stops, partial exits, slippage, walk-forward)
run_backtest.py     # Runner multi-timeframe multi-config
run_1h_deep.py      # Backtest approfondi 1h avec walk-forward 5 folds
```

## Donnees

- **Source:** Coinalyze API (gratuite, 40 calls/min)
- **25 colonnes:** OHLCV + buy_volume + trades + OI + funding_rate + liquidations + long_short_ratio
- **Historique:** ~2000 candles intraday, 2349 jours daily (depuis 2019)

## Lecons

- Le levier >3x avec SL serres detruit la performance systematiquement
- La walk-forward validation est indispensable — beaucoup de strategies backtestent bien mais ne tiennent pas
- Mean reversion > momentum sur BTC en conditions actuelles
- Les donnees derivees (OI, funding) ajoutent peu de valeur aux strategies simples

## Setup

```bash
pip install pandas numpy requests pyarrow
export COINALYZE_API_KEY="votre-cle"
python3 run_1h_deep.py
```
