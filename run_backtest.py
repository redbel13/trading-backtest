#!/usr/bin/env python3
"""
Backtest v2 — Test complet avec:
- 11 strategies (dont 2 nouvelles + 1 hybride)
- Donnees enrichies (OI, Funding, Liquidations, L/S ratio)
- Multiple timeframes
- Grid search de configs de risque
- Walk-forward validation sur les top 3
- Classement final avec metriques completes
"""
import sys
sys.path.insert(0, "/home/ubuntu/projets/trading-backtest")

from data_fetcher import load_cached, fetch_full_dataset
from strategies import ALL_STRATEGIES, detect_regime
from backtester import backtest, BacktestConfig, print_results, walk_forward
import time
import numpy as np


def run_all():
    print("=" * 80)
    print("  BACKTEST v2 — 11 STRATEGIES | DONNEES ENRICHIES | WALK-FORWARD")
    print("=" * 80)

    # =========================================================
    # 1. LOAD DATA
    # =========================================================
    print("\n[1/5] Chargement des donnees enrichies...")
    datasets = {}
    for interval in ["5min", "15min", "1hour", "daily"]:
        df = load_cached("BTCUSDT_PERP.A", interval)
        if not df.empty:
            datasets[interval] = df
            print(f"  {interval}: {len(df)} candles, {len(df.columns)} cols "
                  f"({df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')})")

    # =========================================================
    # 2. REGIME ANALYSIS
    # =========================================================
    print("\n[2/5] Analyse des regimes de marche...")
    for tf in ["1hour", "daily"]:
        if tf in datasets:
            regime = detect_regime(datasets[tf])
            counts = regime.value_counts()
            total = len(regime)
            print(f"  {tf}:")
            for r, c in counts.items():
                print(f"    {r}: {c} ({c/total*100:.1f}%)")

    # =========================================================
    # 3. BACKTEST ALL STRATEGIES
    # =========================================================
    print(f"\n[3/5] Backtesting {len(ALL_STRATEGIES)} strategies...")

    # Configs de risque a tester
    configs = {
        "Signal-only 1x": BacktestConfig(leverage=1),
        "Conservative 1x SL1/TP2": BacktestConfig(leverage=1, sl_pct=1.0, tp_pct=2.0),
        "Moderate 2x SL0.7/TP1.5": BacktestConfig(leverage=2, sl_pct=0.7, tp_pct=1.5),
        "Moderate 3x SL0.5/TP1.5": BacktestConfig(leverage=3, sl_pct=0.5, tp_pct=1.5),
        "Trail 2x act0.5/trail0.8": BacktestConfig(leverage=2, trailing_activation_pct=0.5, trailing_sl_pct=0.8, tp_pct=2.0),
        "Trail 3x act0.3/trail0.5": BacktestConfig(leverage=3, trailing_activation_pct=0.3, trailing_sl_pct=0.5, tp_pct=1.5),
        "ATR-based 2x SL1.5/TP3": BacktestConfig(leverage=2, sl_pct=1.5, tp_pct=3.0),
    }

    # Mapping strategies -> timeframes recommandes
    strategy_timeframes = {
        "1. EMA+RSI Momentum": ["5min", "15min"],
        "2. BB+StochRSI Reversion": ["5min", "15min"],
        "3. VWAP Volume Scalper": ["5min", "15min"],
        "4. Supertrend+MACD": ["15min", "1hour"],
        "5. Donchian Breakout v2": ["1hour"],
        "6. RSI(2) Reversion v2": ["5min", "15min"],
        "7. Multi Confluence v2": ["15min", "1hour"],
        "8. OBV+Keltner v2": ["15min", "1hour"],
        "9. Funding+OI Contrarian": ["15min", "1hour"],
        "10. Volume Delta Momentum": ["5min", "15min"],
        "HYBRID": ["15min", "1hour"],
    }

    all_results = []
    for strat_name, strat_fn in ALL_STRATEGIES.items():
        tfs = strategy_timeframes.get(strat_name, ["15min"])
        for tf in tfs:
            if tf not in datasets:
                continue
            df = datasets[tf]

            try:
                signals = strat_fn(df)
                num_signals = (signals != 0).sum()
                if num_signals < 3:
                    continue

                print(f"\n  --- {strat_name} on {tf} ({num_signals} signals) ---")

                for cfg_name, cfg in configs.items():
                    result = backtest(df, signals, cfg)
                    if result["num_trades"] < 3:
                        continue

                    result["strategy"] = strat_name
                    result["timeframe"] = tf
                    result["config"] = cfg_name
                    all_results.append(result)

                    flag = " ***" if result["total_return_pct"] > 10 and result["sharpe"] > 1 else ""
                    print(f"    {cfg_name:<35} {result['total_return_pct']:>+7.1f}% | "
                          f"WR {result['win_rate']:>5.1f}% | "
                          f"{result['num_trades']:>3} trades | "
                          f"DD {result['max_drawdown_pct']:>6.1f}% | "
                          f"PF {result['profit_factor']:>5.2f} | "
                          f"Sharpe {result['sharpe']:>5.2f}{flag}")

            except Exception as e:
                print(f"  ERROR {strat_name} on {tf}: {e}")

    # =========================================================
    # 4. CLASSEMENT FINAL
    # =========================================================
    print(f"\n\n[4/5] CLASSEMENT FINAL")
    print("=" * 140)

    # Score composite: Return * min(Sharpe, 5) / max(|DD|, 1) * PF
    for r in all_results:
        sharpe_capped = min(max(r["sharpe"], 0), 5)
        dd_floor = max(abs(r["max_drawdown_pct"]), 1)
        pf_capped = min(r["profit_factor"], 10)
        r["score"] = (r["total_return_pct"] * sharpe_capped * pf_capped) / dd_floor

    valid = [r for r in all_results if r["num_trades"] >= 5 and r["total_return_pct"] > -50]
    valid.sort(key=lambda x: x["score"], reverse=True)

    header = (f"{'#':<4} {'Strategy':<28} {'TF':<7} {'Config':<36} "
              f"{'Return':>8} {'WR':>6} {'Trades':>6} {'DD':>7} {'PF':>6} "
              f"{'Sharpe':>7} {'Sortino':>8} {'Score':>7}")
    print(header)
    print("-" * 140)

    for i, r in enumerate(valid[:35], 1):
        print(f"{i:<4} {r['strategy']:<28} {r['timeframe']:<7} {r['config']:<36} "
              f"{r['total_return_pct']:>+7.1f}% {r['win_rate']:>5.1f}% {r['num_trades']:>5} "
              f"{r['max_drawdown_pct']:>6.1f}% {r['profit_factor']:>5.2f} "
              f"{r['sharpe']:>6.2f} {r.get('sortino',0):>7.2f} {r['score']:>7.1f}")

    # =========================================================
    # 5. WALK-FORWARD VALIDATION DES TOP 3
    # =========================================================
    print(f"\n\n[5/5] WALK-FORWARD VALIDATION — TOP 3")
    print("=" * 80)

    top3 = valid[:3]
    for rank, r in enumerate(top3, 1):
        strat_name = r["strategy"]
        tf = r["timeframe"]
        cfg_name = r["config"]

        print(f"\n  TOP {rank}: {strat_name} ({tf}, {cfg_name})")
        print(f"  {'─'*60}")

        df = datasets[tf]
        strat_fn = ALL_STRATEGIES[strat_name]
        cfg = configs[cfg_name]

        wf_results = walk_forward(df, strat_fn, cfg, train_ratio=0.6, n_splits=3)

        for wf in wf_results:
            print(f"    Fold {wf['fold']}: {wf['test_from'][:10]} -> {wf['test_to'][:10]} | "
                  f"{wf['total_return_pct']:>+6.1f}% | WR {wf['win_rate']:>5.1f}% | "
                  f"{wf['num_trades']:>3} trades | DD {wf['max_drawdown_pct']:>6.1f}% | "
                  f"PF {wf['profit_factor']:>5.2f}")

        if wf_results:
            avg_return = np.mean([w["total_return_pct"] for w in wf_results])
            avg_wr = np.mean([w["win_rate"] for w in wf_results])
            avg_dd = np.mean([w["max_drawdown_pct"] for w in wf_results])
            all_positive = all(w["total_return_pct"] > 0 for w in wf_results)
            print(f"    {'─'*60}")
            print(f"    AVG: {avg_return:>+6.1f}% | WR {avg_wr:>5.1f}% | DD {avg_dd:>6.1f}% | "
                  f"All folds positive: {'YES' if all_positive else 'NO'}")

    # =========================================================
    # DETAILS TOP 3
    # =========================================================
    print(f"\n\n{'='*80}")
    print(f"  FICHES DETAILLEES — TOP 3")
    print(f"{'='*80}")

    for r in top3:
        print_results(f"{r['strategy']} ({r['timeframe']}, {r['config']})", r)

        # Trade distribution
        trades = r["trades"]
        if trades:
            long_trades = [t for t in trades if t.side == "long"]
            short_trades = [t for t in trades if t.side == "short"]
            sl_exits = [t for t in trades if t.exit_type == "SL"]
            tp_exits = [t for t in trades if t.exit_type == "TP"]
            trail_exits = [t for t in trades if t.exit_type == "trailing"]

            print(f"  Trade Breakdown:")
            print(f"    Longs: {len(long_trades)} | Shorts: {len(short_trades)}")
            print(f"    SL exits: {len(sl_exits)} | TP exits: {len(tp_exits)} | "
                  f"Trail exits: {len(trail_exits)} | Signal exits: {len(trades) - len(sl_exits) - len(tp_exits) - len(trail_exits)}")

    return valid


if __name__ == "__main__":
    results = run_all()
