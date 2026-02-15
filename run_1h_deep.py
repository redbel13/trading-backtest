#!/usr/bin/env python3
"""
Backtest approfondi sur 1h — 3 mois de data, walk-forward 5 folds.
Focus: trouver les strategies reellement applicables.
"""
import sys
sys.path.insert(0, "/home/ubuntu/projets/trading-backtest")

from data_fetcher import load_cached
from strategies import ALL_STRATEGIES, detect_regime
from backtester import backtest, BacktestConfig, print_results, walk_forward
import numpy as np
import pandas as pd


def run():
    print("=" * 80)
    print("  BACKTEST APPROFONDI — 1H | 3 MOIS | WALK-FORWARD 5 FOLDS")
    print("=" * 80)

    df = load_cached("BTCUSDT_PERP.A", "1hour")
    print(f"\nData: {len(df)} candles ({df.index[0]} -> {df.index[-1]})")
    print(f"Duree: {(df.index[-1] - df.index[0]).days} jours")
    print(f"Colonnes: {len(df.columns)} (enrichies OI/FR/LIQ/LS)")

    # Stats marche
    price_change = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    volatility = df['close'].pct_change().std() * np.sqrt(24*365) * 100
    print(f"BTC change sur la periode: {price_change:+.1f}%")
    print(f"Volatilite annualisee: {volatility:.0f}%")

    regime = detect_regime(df)
    print(f"\nRegimes:")
    for r, c in regime.value_counts().items():
        print(f"  {r}: {c} ({c/len(regime)*100:.1f}%)")

    # Configs de risque a tester
    configs = {
        "Signal-only 1x": BacktestConfig(leverage=1),
        "1x SL1/TP2": BacktestConfig(leverage=1, sl_pct=1.0, tp_pct=2.0),
        "2x SL0.7/TP1.5": BacktestConfig(leverage=2, sl_pct=0.7, tp_pct=1.5),
        "2x SL1/TP2": BacktestConfig(leverage=2, sl_pct=1.0, tp_pct=2.0),
        "2x SL1.5/TP3": BacktestConfig(leverage=2, sl_pct=1.5, tp_pct=3.0),
        "3x Trail act0.5/trail0.8": BacktestConfig(leverage=3, trailing_activation_pct=0.5, trailing_sl_pct=0.8, tp_pct=2.0),
        "2x Trail act0.8/trail1.0": BacktestConfig(leverage=2, trailing_activation_pct=0.8, trailing_sl_pct=1.0, tp_pct=3.0),
    }

    # =========================================================
    # PHASE 1: Backtest complet toutes strategies
    # =========================================================
    print(f"\n{'='*80}")
    print(f"  PHASE 1: BACKTEST COMPLET SUR TOUTE LA PERIODE")
    print(f"{'='*80}")

    all_results = []
    for strat_name, strat_fn in ALL_STRATEGIES.items():
        try:
            signals = strat_fn(df)
            num_signals = (signals != 0).sum()
            if num_signals < 5:
                print(f"\n  {strat_name}: {num_signals} signals — SKIP (trop peu)")
                continue

            print(f"\n  {strat_name} ({num_signals} signals)")

            for cfg_name, cfg in configs.items():
                result = backtest(df, signals, cfg)
                if result["num_trades"] < 5:
                    continue

                result["strategy"] = strat_name
                result["config"] = cfg_name

                flag = ""
                if result["total_return_pct"] > 10 and result["sharpe"] > 1 and result["profit_factor"] > 1.5:
                    flag = " <-- SOLIDE"
                elif result["total_return_pct"] > 5 and result["sharpe"] > 0.5:
                    flag = " <-- OK"

                print(f"    {cfg_name:<30} {result['total_return_pct']:>+7.1f}% | "
                      f"WR {result['win_rate']:>5.1f}% | "
                      f"{result['num_trades']:>3}t | "
                      f"DD {result['max_drawdown_pct']:>6.1f}% | "
                      f"PF {result['profit_factor']:>5.2f} | "
                      f"Sh {result['sharpe']:>5.2f} | "
                      f"So {result.get('sortino',0):>5.2f}{flag}")

                all_results.append(result)

        except Exception as e:
            print(f"  {strat_name}: ERROR — {e}")

    # =========================================================
    # PHASE 2: Score et classement
    # =========================================================
    print(f"\n\n{'='*80}")
    print(f"  PHASE 2: CLASSEMENT")
    print(f"{'='*80}")

    for r in all_results:
        sh = max(r["sharpe"], 0)
        dd = max(abs(r["max_drawdown_pct"]), 1)
        pf = min(max(r["profit_factor"], 0), 10)
        wr = r["win_rate"] / 100
        trades_factor = min(r["num_trades"] / 10, 3)  # Bonus pour plus de trades
        r["score"] = (r["total_return_pct"] * sh * pf * trades_factor) / dd

    valid = sorted(all_results, key=lambda x: x["score"], reverse=True)
    # Garder seulement les positifs
    top_positive = [r for r in valid if r["total_return_pct"] > 0 and r["num_trades"] >= 5]

    print(f"\n{'#':<4} {'Strategy':<28} {'Config':<32} {'Return':>8} {'WR':>6} {'T':>4} "
          f"{'DD':>7} {'PF':>6} {'Sharpe':>7} {'Score':>7}")
    print("-" * 115)

    for i, r in enumerate(top_positive[:20], 1):
        print(f"{i:<4} {r['strategy']:<28} {r['config']:<32} "
              f"{r['total_return_pct']:>+7.1f}% {r['win_rate']:>5.1f}% {r['num_trades']:>3} "
              f"{r['max_drawdown_pct']:>6.1f}% {r['profit_factor']:>5.2f} "
              f"{r['sharpe']:>6.2f} {r['score']:>7.1f}")

    # =========================================================
    # PHASE 3: Walk-forward sur les top 5
    # =========================================================
    print(f"\n\n{'='*80}")
    print(f"  PHASE 3: WALK-FORWARD VALIDATION — TOP 5")
    print(f"  (5 folds, 60% train / 40% test)")
    print(f"{'='*80}")

    top5 = top_positive[:5]
    wf_summary = []

    for rank, r in enumerate(top5, 1):
        strat_name = r["strategy"]
        cfg_name = r["config"]
        cfg = configs[cfg_name]
        strat_fn = ALL_STRATEGIES[strat_name]

        print(f"\n  TOP {rank}: {strat_name} ({cfg_name})")
        print(f"  Full period: {r['total_return_pct']:+.1f}% | WR {r['win_rate']:.1f}% | "
              f"{r['num_trades']} trades | DD {r['max_drawdown_pct']:.1f}%")
        print(f"  {'─'*65}")

        wf_results = walk_forward(df, strat_fn, cfg, train_ratio=0.6, n_splits=5)

        positive_folds = 0
        total_folds = len(wf_results)
        fold_returns = []

        for wf in wf_results:
            is_pos = "+" if wf["total_return_pct"] > 0 else " "
            print(f"    Fold {wf['fold']}: {wf['test_from'][:10]} -> {wf['test_to'][:10]} | "
                  f"{wf['total_return_pct']:>+6.1f}% | WR {wf['win_rate']:>5.1f}% | "
                  f"{wf['num_trades']:>3}t | DD {wf['max_drawdown_pct']:>6.1f}% | "
                  f"PF {wf['profit_factor']:>5.2f} {is_pos}")
            if wf["total_return_pct"] > 0:
                positive_folds += 1
            fold_returns.append(wf["total_return_pct"])

        if wf_results:
            avg_ret = np.mean(fold_returns)
            avg_wr = np.mean([w["win_rate"] for w in wf_results])
            avg_dd = np.mean([w["max_drawdown_pct"] for w in wf_results])
            consistency = positive_folds / total_folds * 100

            print(f"  {'─'*65}")
            print(f"  AVG return: {avg_ret:>+6.1f}% | AVG WR: {avg_wr:>5.1f}% | "
                  f"AVG DD: {avg_dd:>6.1f}% | Positive folds: {positive_folds}/{total_folds} ({consistency:.0f}%)")

            verdict = "APPLICABLE" if consistency >= 60 and avg_ret > 0 else "FRAGILE" if avg_ret > -2 else "PAS FIABLE"
            print(f"  VERDICT: {verdict}")

            wf_summary.append({
                "rank": rank,
                "strategy": strat_name,
                "config": cfg_name,
                "full_return": r["total_return_pct"],
                "wf_avg_return": avg_ret,
                "wf_consistency": consistency,
                "wf_avg_dd": avg_dd,
                "verdict": verdict,
            })

    # =========================================================
    # PHASE 4: VERDICT FINAL
    # =========================================================
    print(f"\n\n{'='*80}")
    print(f"  VERDICT FINAL")
    print(f"{'='*80}")

    print(f"\n{'Strategy':<28} {'Config':<32} {'Full':>7} {'WF Avg':>7} {'Consist':>8} {'Verdict':<12}")
    print("-" * 100)
    for s in wf_summary:
        print(f"{s['strategy']:<28} {s['config']:<32} {s['full_return']:>+6.1f}% "
              f"{s['wf_avg_return']:>+6.1f}% {s['wf_consistency']:>7.0f}% {s['verdict']:<12}")

    # Details des meilleures
    applicable = [s for s in wf_summary if s["verdict"] == "APPLICABLE"]
    if applicable:
        print(f"\n  STRATEGIES APPLICABLES:")
        for s in applicable:
            r = next(x for x in all_results if x["strategy"] == s["strategy"] and x["config"] == s["config"])
            print_results(f"{s['strategy']} ({s['config']})", r)

            # Trade distribution
            trades = r["trades"]
            if trades:
                longs = [t for t in trades if t.side == "long"]
                shorts = [t for t in trades if t.side == "short"]
                print(f"  Longs: {len(longs)} | Shorts: {len(shorts)}")
                print(f"  Avg hold: {r.get('avg_bars_held',0):.0f} bars ({r.get('avg_bars_held',0):.0f}h)")
                print(f"  Avg win hold: {r.get('avg_win_bars',0):.0f}h | Avg loss hold: {r.get('avg_loss_bars',0):.0f}h")
    else:
        print(f"\n  Aucune strategie n'est clairement APPLICABLE sur walk-forward.")
        print(f"  Les meilleures candidates (FRAGILE) necessitent plus de data ou d'optimisation.")

    return all_results, wf_summary


if __name__ == "__main__":
    results, summary = run()
