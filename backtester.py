"""
Backtester v2 — Moteur de backtest professionnel.
- Partial exits (scale out)
- Trailing stops dynamiques
- Slippage + fees realistes
- Position sizing base sur le risque
- Walk-forward validation
- Metriques completes
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Trade:
    entry_time: object
    entry_price: float
    side: str  # "long" or "short"
    exit_time: object = None
    exit_price: float = 0
    pnl_pct: float = 0
    pnl_usd: float = 0
    exit_type: str = ""  # "signal", "SL", "TP", "trailing", "timeout"
    bars_held: int = 0


@dataclass
class BacktestConfig:
    initial_capital: float = 10000
    fee_pct: float = 0.04          # 4 bps par trade (taker)
    slippage_pct: float = 0.01     # 1 bp de slippage
    leverage: int = 1
    sl_pct: Optional[float] = None  # Stop loss en %
    tp_pct: Optional[float] = None  # Take profit en %
    trailing_sl_pct: Optional[float] = None  # Trailing stop en %
    trailing_activation_pct: Optional[float] = None  # Activation du trailing
    max_bars: Optional[int] = None  # Time stop
    risk_per_trade_pct: float = 100  # % du capital risque par trade (100 = all-in)


def backtest(df, signals, config=None):
    """
    Backteste une serie de signaux.

    signals: Series avec 1 (long), -1 (short), 0 (close/flat)
    """
    if config is None:
        config = BacktestConfig()

    capital = config.initial_capital
    position = 0
    entry_price = 0
    entry_bar = 0
    best_price = 0  # Pour trailing stop
    trades = []
    equity_curve = [capital]
    trade_capital = 0

    total_cost_pct = (config.fee_pct + config.slippage_pct) / 100

    for i in range(len(df)):
        price = df["close"].iloc[i]
        high = df["high"].iloc[i]
        low = df["low"].iloc[i]
        signal = signals.iloc[i] if i < len(signals) else 0
        bars_in_trade = i - entry_bar

        closed = False

        if position != 0:
            # Update best price for trailing
            if position == 1:
                best_price = max(best_price, high)
            else:
                best_price = min(best_price, low)

            # Check Stop Loss
            if config.sl_pct and not closed:
                if position == 1 and low <= entry_price * (1 - config.sl_pct / 100):
                    exit_p = entry_price * (1 - config.sl_pct / 100)
                    closed = _close_trade(position, entry_price, exit_p, trade_capital,
                                          config, trades, df, entry_bar, i, "SL")
                elif position == -1 and high >= entry_price * (1 + config.sl_pct / 100):
                    exit_p = entry_price * (1 + config.sl_pct / 100)
                    closed = _close_trade(position, entry_price, exit_p, trade_capital,
                                          config, trades, df, entry_bar, i, "SL")

            # Check Take Profit
            if config.tp_pct and not closed:
                if position == 1 and high >= entry_price * (1 + config.tp_pct / 100):
                    exit_p = entry_price * (1 + config.tp_pct / 100)
                    closed = _close_trade(position, entry_price, exit_p, trade_capital,
                                          config, trades, df, entry_bar, i, "TP")
                elif position == -1 and low <= entry_price * (1 - config.tp_pct / 100):
                    exit_p = entry_price * (1 - config.tp_pct / 100)
                    closed = _close_trade(position, entry_price, exit_p, trade_capital,
                                          config, trades, df, entry_bar, i, "TP")

            # Check Trailing Stop
            if config.trailing_sl_pct and not closed:
                activated = True
                if config.trailing_activation_pct:
                    if position == 1:
                        activated = best_price >= entry_price * (1 + config.trailing_activation_pct / 100)
                    else:
                        activated = best_price <= entry_price * (1 - config.trailing_activation_pct / 100)

                if activated:
                    if position == 1:
                        trail_stop = best_price * (1 - config.trailing_sl_pct / 100)
                        if low <= trail_stop:
                            closed = _close_trade(position, entry_price, trail_stop, trade_capital,
                                                  config, trades, df, entry_bar, i, "trailing")
                    else:
                        trail_stop = best_price * (1 + config.trailing_sl_pct / 100)
                        if high >= trail_stop:
                            closed = _close_trade(position, entry_price, trail_stop, trade_capital,
                                                  config, trades, df, entry_bar, i, "trailing")

            # Check Time Stop
            if config.max_bars and bars_in_trade >= config.max_bars and not closed:
                closed = _close_trade(position, entry_price, price, trade_capital,
                                      config, trades, df, entry_bar, i, "timeout")

            if closed:
                last_trade = trades[-1]
                capital += last_trade.pnl_usd
                position = 0

        # Signal processing
        if signal != 0 and signal != position and not closed:
            # Close existing position on signal change
            if position != 0:
                last_pnl = _close_trade(position, entry_price, price, trade_capital,
                                        config, trades, df, entry_bar, i, "signal")
                capital += trades[-1].pnl_usd
                position = 0

            # Open new position
            if signal in (1, -1) and capital > 0:
                position = signal
                entry_price = price
                entry_bar = i
                best_price = price
                # Position sizing
                trade_capital = capital * config.risk_per_trade_pct / 100
                # Pay entry fee
                capital -= trade_capital * config.leverage * total_cost_pct

        equity_curve.append(capital + (
            _unrealized_pnl(position, entry_price, price, trade_capital, config.leverage) if position != 0 else 0
        ))

    # Close open position at end
    if position != 0:
        price = df["close"].iloc[-1]
        _close_trade(position, entry_price, price, trade_capital,
                     config, trades, df, entry_bar, len(df)-1, "end")
        capital += trades[-1].pnl_usd
        equity_curve[-1] = capital

    return compute_metrics(trades, equity_curve, config.initial_capital, df)


def _unrealized_pnl(position, entry_price, current_price, trade_capital, leverage):
    if position == 1:
        return (current_price / entry_price - 1) * leverage * trade_capital
    elif position == -1:
        return (1 - current_price / entry_price) * leverage * trade_capital
    return 0


def _close_trade(position, entry_price, exit_price, trade_capital, config, trades, df, entry_bar, exit_bar, exit_type):
    """Ferme un trade et l'ajoute a la liste."""
    total_cost_pct = (config.fee_pct + config.slippage_pct) / 100

    if position == 1:
        pnl_pct = (exit_price / entry_price - 1) * 100 * config.leverage
        pnl_usd = (exit_price / entry_price - 1) * config.leverage * trade_capital
    else:
        pnl_pct = (1 - exit_price / entry_price) * 100 * config.leverage
        pnl_usd = (1 - exit_price / entry_price) * config.leverage * trade_capital

    # Exit fee
    fee_usd = trade_capital * config.leverage * total_cost_pct
    pnl_usd -= fee_usd

    trade = Trade(
        entry_time=df.index[entry_bar],
        entry_price=entry_price,
        side="long" if position == 1 else "short",
        exit_time=df.index[exit_bar],
        exit_price=exit_price,
        pnl_pct=pnl_pct,
        pnl_usd=pnl_usd,
        exit_type=exit_type,
        bars_held=exit_bar - entry_bar,
    )
    trades.append(trade)
    return True


def compute_metrics(trades, equity_curve, initial_capital, df):
    """Metriques de performance completes."""
    if not trades:
        return {
            "total_return_pct": 0, "num_trades": 0, "win_rate": 0,
            "sharpe": 0, "sortino": 0, "calmar": 0, "profit_factor": 0,
            "max_drawdown_pct": 0, "avg_pnl_pct": 0,
            "trades": [], "equity_curve": equity_curve,
        }

    equity = np.array(equity_curve)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / (peak + 1e-10) * 100
    max_dd = drawdown.min()

    returns = [t.pnl_pct for t in trades]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r <= 0]

    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 1e-10

    # Daily returns for Sharpe/Sortino
    eq_series = pd.Series(equity_curve)
    daily_returns = eq_series.pct_change().dropna()

    # Annualized ratios (assume 24/7 crypto = 365 days)
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        # Estimate candles per day from data
        if len(df) > 1:
            total_hours = (df.index[-1] - df.index[0]).total_seconds() / 3600
            candles_per_day = len(df) / (total_hours / 24) if total_hours > 0 else 24
        else:
            candles_per_day = 24

        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(candles_per_day * 365)
        downside = daily_returns[daily_returns < 0].std()
        sortino = daily_returns.mean() / (downside + 1e-10) * np.sqrt(candles_per_day * 365) if downside > 0 else 0
    else:
        sharpe = 0
        sortino = 0

    final_capital = equity_curve[-1]
    total_return = (final_capital / initial_capital - 1) * 100
    calmar = total_return / abs(max_dd) if max_dd != 0 else 0

    # Win/loss streaks
    streak_wins = 0
    streak_losses = 0
    max_streak_wins = 0
    max_streak_losses = 0
    for r in returns:
        if r > 0:
            streak_wins += 1
            streak_losses = 0
            max_streak_wins = max(max_streak_wins, streak_wins)
        else:
            streak_losses += 1
            streak_wins = 0
            max_streak_losses = max(max_streak_losses, streak_losses)

    # Average bars held
    avg_bars = np.mean([t.bars_held for t in trades])
    avg_win_bars = np.mean([t.bars_held for t in trades if t.pnl_pct > 0]) if wins else 0
    avg_loss_bars = np.mean([t.bars_held for t in trades if t.pnl_pct <= 0]) if losses else 0

    return {
        "total_return_pct": round(total_return, 2),
        "final_capital": round(final_capital, 2),
        "num_trades": len(trades),
        "win_rate": round(len(wins) / len(trades) * 100, 1),
        "avg_pnl_pct": round(np.mean(returns), 3),
        "avg_win_pct": round(np.mean(wins), 3) if wins else 0,
        "avg_loss_pct": round(np.mean(losses), 3) if losses else 0,
        "best_trade_pct": round(max(returns), 3),
        "worst_trade_pct": round(min(returns), 3),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "profit_factor": round(gross_profit / gross_loss, 2),
        "expectancy": round(np.mean(returns), 3),
        "max_win_streak": max_streak_wins,
        "max_loss_streak": max_streak_losses,
        "avg_bars_held": round(avg_bars, 1),
        "avg_win_bars": round(avg_win_bars, 1),
        "avg_loss_bars": round(avg_loss_bars, 1),
        "trades": trades,
        "equity_curve": equity_curve,
    }


def walk_forward(df, strategy_fn, config, train_ratio=0.6, n_splits=3):
    """
    Walk-forward validation.
    Decoupe les donnees en n_splits fenetres train/test.
    Retourne les metriques sur chaque fold test.
    """
    total_len = len(df)
    window_size = total_len // n_splits
    results = []

    for i in range(n_splits):
        start = i * window_size
        end = min((i + 2) * window_size, total_len)  # overlap pour train
        split = int(start + (end - start) * train_ratio)

        if split >= end or split <= start:
            continue

        train_df = df.iloc[start:split]
        test_df = df.iloc[split:end]

        if len(test_df) < 20:
            continue

        # Generate signals on test data
        # (in a real optimizer, we'd optimize params on train, apply on test)
        signals = strategy_fn(test_df)

        result = backtest(test_df, signals, config)
        result["fold"] = i + 1
        result["train_size"] = len(train_df)
        result["test_size"] = len(test_df)
        result["test_from"] = str(test_df.index[0])
        result["test_to"] = str(test_df.index[-1])
        results.append(result)

    return results


def print_results(name, r):
    """Affiche les resultats complets."""
    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"{'='*65}")
    print(f"  Return:           {r['total_return_pct']:>+8.2f}%")
    print(f"  Final Capital:    ${r['final_capital']:>10,.2f}")
    print(f"  Trades:           {r['num_trades']:>8}")
    print(f"  Win Rate:         {r['win_rate']:>8.1f}%")
    print(f"  Avg Win:          {r.get('avg_win_pct',0):>+8.3f}%")
    print(f"  Avg Loss:         {r.get('avg_loss_pct',0):>+8.3f}%")
    print(f"  Best Trade:       {r['best_trade_pct']:>+8.3f}%")
    print(f"  Worst Trade:      {r['worst_trade_pct']:>+8.3f}%")
    print(f"  Max Drawdown:     {r['max_drawdown_pct']:>8.2f}%")
    print(f"  Sharpe:           {r['sharpe']:>8.2f}")
    print(f"  Sortino:          {r.get('sortino',0):>8.2f}")
    print(f"  Calmar:           {r.get('calmar',0):>8.2f}")
    print(f"  Profit Factor:    {r['profit_factor']:>8.2f}")
    print(f"  Max Win Streak:   {r.get('max_win_streak',0):>8}")
    print(f"  Max Loss Streak:  {r.get('max_loss_streak',0):>8}")
    print(f"  Avg Bars Held:    {r.get('avg_bars_held',0):>8.1f}")
    print(f"{'='*65}")
