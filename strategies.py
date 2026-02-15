"""
Strategies v2 — enrichies avec donnees derivees (OI, Funding, Liquidations).
+ Detecteur de regime pour combiner les strategies.
"""
import pandas as pd
import numpy as np


# ============================================================
# INDICATEURS TECHNIQUES
# ============================================================

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def sma(series, period):
    return series.rolling(window=period, min_periods=1).mean()

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))

def atr(df, period=14):
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def bollinger_bands(series, period=20, std=2.0):
    mid = sma(series, period)
    rolling_std = series.rolling(window=period).std()
    upper = mid + std * rolling_std
    lower = mid - std * rolling_std
    pctb = (series - lower) / (upper - lower + 1e-10)
    return upper, mid, lower, pctb

def stoch_rsi(series, rsi_period=14, stoch_period=14, k_smooth=3, d_smooth=3):
    rsi_val = rsi(series, rsi_period)
    lowest = rsi_val.rolling(window=stoch_period).min()
    highest = rsi_val.rolling(window=stoch_period).max()
    k = ((rsi_val - lowest) / (highest - lowest + 1e-10)).rolling(window=k_smooth).mean()
    d = k.rolling(window=d_smooth).mean()
    return k, d

def macd_indicator(series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def supertrend(df, atr_period=10, multiplier=3.0):
    atr_val = atr(df, atr_period)
    hl2 = (df["high"] + df["low"]) / 2
    upper_band = hl2 + multiplier * atr_val
    lower_band = hl2 - multiplier * atr_val
    direction = pd.Series(1, index=df.index)

    for i in range(1, len(df)):
        if df["close"].iloc[i] > upper_band.iloc[i-1]:
            direction.iloc[i] = 1
        elif df["close"].iloc[i] < lower_band.iloc[i-1]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i-1]
            if direction.iloc[i] == 1 and lower_band.iloc[i] < lower_band.iloc[i-1]:
                lower_band.iloc[i] = lower_band.iloc[i-1]
            if direction.iloc[i] == -1 and upper_band.iloc[i] > upper_band.iloc[i-1]:
                upper_band.iloc[i] = upper_band.iloc[i-1]

    st_line = pd.Series(np.where(direction == 1, lower_band, upper_band), index=df.index)
    return st_line, direction

def adx_indicator(df, period=14):
    plus_dm = df["high"].diff()
    minus_dm = -df["low"].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr_val = atr(df, period)
    plus_di = 100 * ema(plus_dm, period) / (atr_val + 1e-10)
    minus_di = 100 * ema(minus_dm, period) / (atr_val + 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return ema(dx, period), plus_di, minus_di

def vwap(df):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol = df["volume"].cumsum()
    cum_tp_vol = (tp * df["volume"]).cumsum()
    return cum_tp_vol / (cum_vol + 1e-10)

def obv(df):
    direction = np.sign(df["close"].diff())
    return (df["volume"] * direction).cumsum()


# ============================================================
# DETECTEUR DE REGIME
# ============================================================

def detect_regime(df, lookback=50):
    """
    Detecte le regime de marche:
    - 'trending_up': tendance haussiere
    - 'trending_down': tendance baissiere
    - 'ranging': range/consolidation
    - 'volatile': haute volatilite sans direction

    Retourne une Series avec le regime pour chaque candle.
    """
    adx_val, plus_di, minus_di = adx_indicator(df, 14)
    atr_val = atr(df, 14)
    atr_pct = atr_val / df["close"] * 100  # Volatilite normalisee
    ema20 = ema(df["close"], 20)
    ema50 = ema(df["close"], 50)

    regime = pd.Series("ranging", index=df.index)

    for i in range(lookback, len(df)):
        adx_now = adx_val.iloc[i]
        vol = atr_pct.iloc[i]
        avg_vol = atr_pct.iloc[i-lookback:i].mean()

        if adx_now > 25:
            if plus_di.iloc[i] > minus_di.iloc[i]:
                regime.iloc[i] = "trending_up"
            else:
                regime.iloc[i] = "trending_down"
        elif vol > avg_vol * 1.5:
            regime.iloc[i] = "volatile"
        else:
            regime.iloc[i] = "ranging"

    return regime


# ============================================================
# HELPERS POUR DONNEES DERIVEES
# ============================================================

def has_derivatives(df):
    """Check si le DataFrame contient les donnees derivees."""
    return "oi_close" in df.columns

def oi_change_pct(df, period=1):
    """Variation de l'Open Interest en %."""
    if "oi_close" not in df.columns:
        return pd.Series(0, index=df.index)
    return df["oi_close"].pct_change(period) * 100

def funding_signal(df, threshold=0.01):
    """
    Signal base sur le funding rate.
    Funding extreme = signal contrarian.
    Retourne: 1 (short crowded -> long bias), -1 (long crowded -> short bias), 0 (neutral)
    """
    if "fr_close" not in df.columns:
        return pd.Series(0, index=df.index)
    fr = df["fr_close"]
    signal = pd.Series(0, index=df.index)
    signal[fr > threshold] = -1   # Trop de longs -> contrarian short
    signal[fr < -threshold] = 1   # Trop de shorts -> contrarian long
    return signal

def liquidation_spike(df, threshold=2.0):
    """Detecte les spikes de liquidation (> threshold * moyenne)."""
    if "liq_total" not in df.columns:
        return pd.Series(False, index=df.index)
    avg_liq = sma(df["liq_total"], 20)
    return df["liq_total"] > threshold * avg_liq

def volume_spike(df, threshold=2.0, period=20):
    """Detecte les spikes de volume."""
    avg_vol = sma(df["volume"], period)
    return df["volume"] > threshold * avg_vol


# ============================================================
# STRATEGIES V2
# ============================================================

def strategy_1_ema_rsi_momentum(df):
    """EMA Crossover + RSI Momentum + OI/Volume confirmation."""
    ema9 = ema(df["close"], 9)
    ema21 = ema(df["close"], 21)
    ema50 = ema(df["close"], 50)
    rsi9 = rsi(df["close"], 9)
    vol_sma = sma(df["volume"], 20)
    oi_chg = oi_change_pct(df) if has_derivatives(df) else pd.Series(0, index=df.index)

    signals = pd.Series(0, index=df.index)

    for i in range(1, len(df)):
        vol_ok = df["volume"].iloc[i] > 1.3 * vol_sma.iloc[i]
        # OI increasing = new money entering = stronger signal
        oi_ok = oi_chg.iloc[i] > 0 if has_derivatives(df) else True

        if (ema9.iloc[i] > ema21.iloc[i] and ema9.iloc[i-1] <= ema21.iloc[i-1]
                and rsi9.iloc[i] > 55 and df["close"].iloc[i] > ema50.iloc[i]
                and vol_ok and oi_ok):
            signals.iloc[i] = 1
        elif (ema9.iloc[i] < ema21.iloc[i] and ema9.iloc[i-1] >= ema21.iloc[i-1]
              and rsi9.iloc[i] < 45 and df["close"].iloc[i] < ema50.iloc[i]
              and vol_ok and oi_ok):
            signals.iloc[i] = -1

    return signals


def strategy_2_bb_stochrsi_reversion(df):
    """BB + StochRSI Mean Reversion + Funding Rate contrarian."""
    bb_upper, bb_mid, bb_lower, pctb = bollinger_bands(df["close"], 20, 2.0)
    k, d = stoch_rsi(df["close"])
    atr_val = atr(df, 14)
    fr_sig = funding_signal(df, 0.005) if has_derivatives(df) else pd.Series(0, index=df.index)

    signals = pd.Series(0, index=df.index)

    for i in range(1, len(df)):
        dist_from_mid = abs(df["close"].iloc[i] - bb_mid.iloc[i])
        max_dist = 3 * atr_val.iloc[i]

        # Funding rate bonus: if funding confirms direction, take the trade
        fr_bonus = fr_sig.iloc[i]

        # Long: oversold
        if (df["close"].iloc[i] <= bb_lower.iloc[i]
                and k.iloc[i] < 0.15 and k.iloc[i] > k.iloc[i-1]
                and dist_from_mid < max_dist
                and fr_bonus >= 0):  # Funding not extreme long
            signals.iloc[i] = 1
        # Short: overbought
        elif (df["close"].iloc[i] >= bb_upper.iloc[i]
              and k.iloc[i] > 0.85 and k.iloc[i] < k.iloc[i-1]
              and dist_from_mid < max_dist
              and fr_bonus <= 0):  # Funding not extreme short
            signals.iloc[i] = -1

    return signals


def strategy_3_vwap_volume_scalper(df):
    """VWAP + Volume Profile Scalper + Liquidation zones."""
    v = vwap(df)
    vol_sma = sma(df["volume"], 20)
    atr_val = atr(df, 14)
    liq_spike = liquidation_spike(df) if has_derivatives(df) else pd.Series(False, index=df.index)

    # VWAP deviation
    vwap_std = (df["close"] - v).rolling(20).std()
    vwap_upper = v + 1.5 * vwap_std
    vwap_lower = v - 1.5 * vwap_std

    signals = pd.Series(0, index=df.index)

    for i in range(1, len(df)):
        bullish = df["close"].iloc[i] > df["open"].iloc[i]
        bearish = df["close"].iloc[i] < df["open"].iloc[i]
        vol_ok = df["volume"].iloc[i] > 1.2 * vol_sma.iloc[i]

        # Liquidation spike = potential reversal zone
        liq_reversal = liq_spike.iloc[i] if has_derivatives(df) else False

        if (df["low"].iloc[i] <= vwap_lower.iloc[i] and bullish
                and df["close"].iloc[i] > vwap_lower.iloc[i]
                and (vol_ok or liq_reversal)):
            signals.iloc[i] = 1
        elif (df["high"].iloc[i] >= vwap_upper.iloc[i] and bearish
              and df["close"].iloc[i] < vwap_upper.iloc[i]
              and (vol_ok or liq_reversal)):
            signals.iloc[i] = -1

    return signals


def strategy_4_supertrend_macd(df):
    """Supertrend + MACD + OI divergence."""
    st_line, st_dir = supertrend(df, 10, 3.0)
    macd_line, signal_line, histogram = macd_indicator(df["close"], 8, 17, 9)
    oi_chg = oi_change_pct(df, 3) if has_derivatives(df) else pd.Series(0, index=df.index)

    signals = pd.Series(0, index=df.index)

    for i in range(2, len(df)):
        macd_momentum_up = histogram.iloc[i] > 0 and histogram.iloc[i] > histogram.iloc[i-1]
        macd_momentum_down = histogram.iloc[i] < 0 and histogram.iloc[i] < histogram.iloc[i-1]

        # OI increasing during flip = stronger signal
        oi_confirm = oi_chg.iloc[i] > 0 if has_derivatives(df) else True

        if (st_dir.iloc[i] == 1 and st_dir.iloc[i-1] == -1
                and macd_momentum_up and macd_line.iloc[i] > signal_line.iloc[i]):
            signals.iloc[i] = 1
        elif (st_dir.iloc[i] == -1 and st_dir.iloc[i-1] == 1
              and macd_momentum_down and macd_line.iloc[i] < signal_line.iloc[i]):
            signals.iloc[i] = -1

    return signals


def strategy_5_donchian_breakout_v2(df):
    """Donchian Breakout + ADX + Volume + OI confirmation."""
    period = 20
    upper = df["high"].rolling(window=period).max()
    lower = df["low"].rolling(window=period).min()
    adx_val, plus_di, minus_di = adx_indicator(df, 14)
    vol_sma = sma(df["volume"], 20)
    oi_chg = oi_change_pct(df, 3) if has_derivatives(df) else pd.Series(0, index=df.index)

    signals = pd.Series(0, index=df.index)

    for i in range(period + 1, len(df)):
        vol_surge = df["volume"].iloc[i] > 1.8 * vol_sma.iloc[i]
        adx_ok = adx_val.iloc[i] > 20
        oi_new_money = oi_chg.iloc[i] > 1 if has_derivatives(df) else True

        if (df["close"].iloc[i] > upper.iloc[i-1] and vol_surge and adx_ok and oi_new_money):
            signals.iloc[i] = 1
        elif (df["close"].iloc[i] < lower.iloc[i-1] and vol_surge and adx_ok and oi_new_money):
            signals.iloc[i] = -1

    return signals


def strategy_6_rsi2_reversion_v2(df):
    """RSI(2) + EMA trend filter + BB + Liquidation support."""
    rsi2 = rsi(df["close"], 2)
    ema50 = ema(df["close"], 50)
    ema200 = ema(df["close"], 200)
    _, _, _, pctb = bollinger_bands(df["close"], 20, 2.0)
    liq_spike = liquidation_spike(df, 3.0) if has_derivatives(df) else pd.Series(False, index=df.index)

    signals = pd.Series(0, index=df.index)

    for i in range(1, len(df)):
        trend_up = df["close"].iloc[i] > ema50.iloc[i]
        trend_down = df["close"].iloc[i] < ema50.iloc[i]
        liq = liq_spike.iloc[i] if has_derivatives(df) else False

        # Long: extreme oversold + uptrend
        if rsi2.iloc[i] < 10 and trend_up and pctb.iloc[i] < 0.1:
            signals.iloc[i] = 1
        # Short: extreme overbought + downtrend
        elif rsi2.iloc[i] > 90 and trend_down and pctb.iloc[i] > 0.9:
            signals.iloc[i] = -1
        # Liquidation-driven entry: massive liq = potential reversal
        elif liq and rsi2.iloc[i] < 20 and trend_up:
            signals.iloc[i] = 1
        elif liq and rsi2.iloc[i] > 80 and trend_down:
            signals.iloc[i] = -1

    return signals


def strategy_7_multi_confluence_v2(df):
    """Multi-Indicator Confluence + Regime awareness."""
    ema9 = ema(df["close"], 9)
    ema21 = ema(df["close"], 21)
    ema55 = ema(df["close"], 55)
    rsi14 = rsi(df["close"], 14)
    _, _, histogram = macd_indicator(df["close"], 12, 26, 9)
    v = vwap(df)
    atr_val = atr(df, 14)
    adx_val, _, _ = adx_indicator(df, 14)

    signals = pd.Series(0, index=df.index)

    for i in range(2, len(df)):
        # Need trending environment (ADX > 20)
        if adx_val.iloc[i] < 20:
            continue

        # Long confluence
        ema_bull = ema9.iloc[i] > ema21.iloc[i] > ema55.iloc[i]
        rsi_bull = 45 < rsi14.iloc[i] < 72
        macd_bull = histogram.iloc[i] > 0 and histogram.iloc[i] > histogram.iloc[i-1]
        above_vwap = df["close"].iloc[i] > v.iloc[i]
        pullback_long = df["low"].iloc[i] <= ema9.iloc[i] + 0.2 * atr_val.iloc[i]

        if ema_bull and rsi_bull and macd_bull and above_vwap and pullback_long:
            signals.iloc[i] = 1

        # Short confluence
        ema_bear = ema9.iloc[i] < ema21.iloc[i] < ema55.iloc[i]
        rsi_bear = 28 < rsi14.iloc[i] < 55
        macd_bear = histogram.iloc[i] < 0 and histogram.iloc[i] < histogram.iloc[i-1]
        below_vwap = df["close"].iloc[i] < v.iloc[i]
        pullback_short = df["high"].iloc[i] >= ema9.iloc[i] - 0.2 * atr_val.iloc[i]

        if ema_bear and rsi_bear and macd_bear and below_vwap and pullback_short:
            signals.iloc[i] = -1

    return signals


def strategy_8_obv_keltner_v2(df):
    """OBV Divergence + Keltner Channel + Volume delta analysis."""
    obv_val = obv(df)
    kc_mid = ema(df["close"], 20)
    atr_val = atr(df, 10)
    kc_upper = kc_mid + 1.5 * atr_val
    kc_lower = kc_mid - 1.5 * atr_val
    rsi14 = rsi(df["close"], 14)
    lookback = 10

    # Volume delta (buy - sell)
    if "buy_volume" in df.columns:
        vol_delta = df["buy_volume"] - (df["volume"] - df["buy_volume"])
        vol_delta_ma = sma(vol_delta, 10)
    else:
        vol_delta = pd.Series(0, index=df.index)
        vol_delta_ma = vol_delta

    signals = pd.Series(0, index=df.index)

    for i in range(lookback + 1, len(df)):
        price_window = df["close"].iloc[i-lookback:i+1]
        obv_window = obv_val.iloc[i-lookback:i+1]

        # Bullish: price lower low + OBV higher low + at/below Keltner lower
        if (df["close"].iloc[i] <= price_window.min() * 1.001
                and obv_val.iloc[i] > obv_window.min()
                and df["close"].iloc[i] <= kc_lower.iloc[i]
                and rsi14.iloc[i] < 38
                and vol_delta.iloc[i] > 0):  # Buyers stepping in
            signals.iloc[i] = 1

        # Bearish: price higher high + OBV lower high + at/above Keltner upper
        elif (df["close"].iloc[i] >= price_window.max() * 0.999
              and obv_val.iloc[i] < obv_window.max()
              and df["close"].iloc[i] >= kc_upper.iloc[i]
              and rsi14.iloc[i] > 62
              and vol_delta.iloc[i] < 0):  # Sellers stepping in
            signals.iloc[i] = -1

    return signals


def strategy_9_funding_oi_contrarian(df):
    """
    NOUVELLE: Funding Rate + OI contrarian strategy.
    Exploite les positions crowded detectees par le funding rate et l'OI.
    """
    if not has_derivatives(df):
        return pd.Series(0, index=df.index)

    fr = df["fr_close"] if "fr_close" in df.columns else pd.Series(0, index=df.index)
    oi = df["oi_close"] if "oi_close" in df.columns else pd.Series(0, index=df.index)
    rsi14 = rsi(df["close"], 14)

    oi_chg = oi.pct_change(5) * 100  # OI change over 5 bars
    fr_ma = sma(fr, 8)

    signals = pd.Series(0, index=df.index)

    for i in range(10, len(df)):
        # Extreme positive funding + OI increasing + RSI overbought = crowded longs -> short
        if (fr_ma.iloc[i] > 0.01 and oi_chg.iloc[i] > 3 and rsi14.iloc[i] > 65):
            signals.iloc[i] = -1
        # Extreme negative funding + OI increasing + RSI oversold = crowded shorts -> long
        elif (fr_ma.iloc[i] < -0.01 and oi_chg.iloc[i] > 3 and rsi14.iloc[i] < 35):
            signals.iloc[i] = 1

    return signals


def strategy_10_volume_delta_momentum(df):
    """
    NOUVELLE: Volume Delta + Buy/Sell ratio momentum.
    Exploite le desequilibre acheteurs/vendeurs.
    """
    if "buy_volume" not in df.columns:
        return pd.Series(0, index=df.index)

    buy_vol = df["buy_volume"]
    sell_vol = df["volume"] - df["buy_volume"]
    delta = buy_vol - sell_vol
    delta_ma = sma(delta, 10)
    delta_std = delta.rolling(20).std()

    ema20 = ema(df["close"], 20)
    rsi14 = rsi(df["close"], 14)
    vol_sma = sma(df["volume"], 20)

    signals = pd.Series(0, index=df.index)

    for i in range(20, len(df)):
        # Strong buy delta + price above EMA + volume surge
        if (delta.iloc[i] > delta_ma.iloc[i] + 1.5 * delta_std.iloc[i]
                and df["close"].iloc[i] > ema20.iloc[i]
                and df["volume"].iloc[i] > 1.5 * vol_sma.iloc[i]
                and rsi14.iloc[i] > 50 and rsi14.iloc[i] < 75):
            signals.iloc[i] = 1
        # Strong sell delta + price below EMA + volume surge
        elif (delta.iloc[i] < delta_ma.iloc[i] - 1.5 * delta_std.iloc[i]
              and df["close"].iloc[i] < ema20.iloc[i]
              and df["volume"].iloc[i] > 1.5 * vol_sma.iloc[i]
              and rsi14.iloc[i] > 25 and rsi14.iloc[i] < 50):
            signals.iloc[i] = -1

    return signals


# ============================================================
# SYSTEME HYBRIDE — Combine les strategies selon le regime
# ============================================================

def strategy_hybrid(df):
    """
    Combine les meilleures strategies selon le regime de marche detecte.
    - Trending: Supertrend+MACD (#4) + EMA Momentum (#1)
    - Ranging: BB+StochRSI (#2) + VWAP (#3)
    - Volatile: Funding contrarian (#9) + OBV Keltner (#8)
    """
    regime = detect_regime(df)

    # Pre-compute all strategy signals
    sig_momentum = strategy_1_ema_rsi_momentum(df)
    sig_reversion = strategy_2_bb_stochrsi_reversion(df)
    sig_supertrend = strategy_4_supertrend_macd(df)
    sig_vwap = strategy_3_vwap_volume_scalper(df)
    sig_funding = strategy_9_funding_oi_contrarian(df) if has_derivatives(df) else pd.Series(0, index=df.index)
    sig_obv = strategy_8_obv_keltner_v2(df)

    signals = pd.Series(0, index=df.index)

    for i in range(len(df)):
        r = regime.iloc[i]
        if r == "trending_up":
            # Priorite: Supertrend, puis EMA momentum
            if sig_supertrend.iloc[i] != 0:
                signals.iloc[i] = sig_supertrend.iloc[i]
            elif sig_momentum.iloc[i] == 1:  # Only long in uptrend
                signals.iloc[i] = 1
        elif r == "trending_down":
            if sig_supertrend.iloc[i] != 0:
                signals.iloc[i] = sig_supertrend.iloc[i]
            elif sig_momentum.iloc[i] == -1:  # Only short in downtrend
                signals.iloc[i] = -1
        elif r == "ranging":
            # Mean reversion strategies
            if sig_reversion.iloc[i] != 0:
                signals.iloc[i] = sig_reversion.iloc[i]
            elif sig_vwap.iloc[i] != 0:
                signals.iloc[i] = sig_vwap.iloc[i]
        elif r == "volatile":
            # Contrarian + divergence strategies
            if sig_funding.iloc[i] != 0:
                signals.iloc[i] = sig_funding.iloc[i]
            elif sig_obv.iloc[i] != 0:
                signals.iloc[i] = sig_obv.iloc[i]

    return signals


# ============================================================
# REGISTRY
# ============================================================

ALL_STRATEGIES = {
    "1. EMA+RSI Momentum": strategy_1_ema_rsi_momentum,
    "2. BB+StochRSI Reversion": strategy_2_bb_stochrsi_reversion,
    "3. VWAP Volume Scalper": strategy_3_vwap_volume_scalper,
    "4. Supertrend+MACD": strategy_4_supertrend_macd,
    "5. Donchian Breakout v2": strategy_5_donchian_breakout_v2,
    "6. RSI(2) Reversion v2": strategy_6_rsi2_reversion_v2,
    "7. Multi Confluence v2": strategy_7_multi_confluence_v2,
    "8. OBV+Keltner v2": strategy_8_obv_keltner_v2,
    "9. Funding+OI Contrarian": strategy_9_funding_oi_contrarian,
    "10. Volume Delta Momentum": strategy_10_volume_delta_momentum,
    "HYBRID": strategy_hybrid,
}
