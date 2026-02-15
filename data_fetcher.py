"""
Coinalyze data fetcher v2 — OHLCV + Open Interest + Funding Rate + Liquidations + L/S Ratio.
Pagination automatique pour maximiser l'historique.
"""
import requests
import pandas as pd
import numpy as np
import time
import os
import json

API_KEY = os.environ.get("COINALYZE_API_KEY", "a6e173ae-1d8e-4e0f-aed1-45a8ac0f1e54")
BASE_URL = "https://api.coinalyze.net/v1"
CACHE_DIR = "/home/ubuntu/projets/trading-backtest/cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _fetch_paginated(endpoint, symbol, interval, max_pages=15):
    """Fetch avec pagination pour maximiser l'historique."""
    all_records = []
    to_ts = int(time.time())

    for page in range(max_pages):
        params = {
            "symbols": symbol,
            "interval": interval,
            "from": 0 if interval == "daily" else to_ts - 90 * 24 * 3600,
            "to": to_ts,
            "api_key": API_KEY,
        }

        resp = requests.get(f"{BASE_URL}/{endpoint}", params=params)
        resp.raise_for_status()
        data = resp.json()

        if not data or not isinstance(data, list) or not data[0].get("history"):
            break

        records = data[0]["history"]
        if not records:
            break

        all_records.extend(records)
        earliest = records[0]["t"]

        if interval == "daily" or earliest <= params["from"] + 1:
            break

        to_ts = earliest - 1
        time.sleep(1.6)

    return all_records


def _records_to_df(records, col_map):
    """Convertit les records API en DataFrame indexe par timestamp."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df.rename(columns=col_map, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df.set_index("timestamp", inplace=True)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def fetch_ohlcv(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Recupere les donnees OHLCV avec pagination."""
    cache_file = f"{CACHE_DIR}/ohlcv_{symbol}_{interval}.parquet"

    records = _fetch_paginated("ohlcv-history", symbol, interval)
    df = _records_to_df(records, {
        "t": "timestamp", "o": "open", "h": "high", "l": "low",
        "c": "close", "v": "volume", "bv": "buy_volume",
        "tx": "trades", "btx": "buy_trades",
    })

    if not df.empty:
        # Derive buy/sell ratio
        df["sell_volume"] = df["volume"] - df["buy_volume"]
        df["buy_sell_ratio"] = df["buy_volume"] / (df["sell_volume"] + 1e-10)
        df.to_parquet(cache_file)
        print(f"  OHLCV {interval}: {len(df)} candles ({df.index[0]} -> {df.index[-1]})")

    return df


def fetch_open_interest(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Recupere l'Open Interest historique."""
    records = _fetch_paginated("open-interest-history", symbol, interval)
    df = _records_to_df(records, {
        "t": "timestamp", "o": "oi_open", "h": "oi_high", "l": "oi_low", "c": "oi_close",
    })
    if not df.empty:
        print(f"  OI {interval}: {len(df)} points ({df.index[0]} -> {df.index[-1]})")
    return df


def fetch_funding_rate(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Recupere le Funding Rate historique."""
    records = _fetch_paginated("funding-rate-history", symbol, interval)
    df = _records_to_df(records, {
        "t": "timestamp", "o": "fr_open", "h": "fr_high", "l": "fr_low", "c": "fr_close",
    })
    if not df.empty:
        print(f"  FR {interval}: {len(df)} points ({df.index[0]} -> {df.index[-1]})")
    return df


def fetch_liquidations(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Recupere les liquidations historiques."""
    records = _fetch_paginated("liquidation-history", symbol, interval)
    df = _records_to_df(records, {
        "t": "timestamp", "l": "liq_longs", "s": "liq_shorts",
    })
    if not df.empty:
        df["liq_total"] = df["liq_longs"] + df["liq_shorts"]
        df["liq_ratio"] = df["liq_longs"] / (df["liq_shorts"] + 1e-10)
        print(f"  LIQ {interval}: {len(df)} points ({df.index[0]} -> {df.index[-1]})")
    return df


def fetch_ls_ratio(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Recupere le Long/Short ratio historique."""
    records = _fetch_paginated("long-short-ratio-history", symbol, interval)
    df = _records_to_df(records, {
        "t": "timestamp", "r": "ls_ratio", "l": "ls_longs", "s": "ls_shorts",
    })
    if not df.empty:
        print(f"  L/S {interval}: {len(df)} points ({df.index[0]} -> {df.index[-1]})")
    return df


def fetch_full_dataset(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """
    Recupere TOUTES les donnees disponibles et les merge en un seul DataFrame.
    C'est le dataset enrichi pour les strategies avancees.
    """
    cache_file = f"{CACHE_DIR}/full_{symbol}_{interval}.parquet"

    print(f"\nFetching full dataset for {symbol} ({interval})...")
    ohlcv = fetch_ohlcv(symbol, interval)
    time.sleep(1.6)
    oi = fetch_open_interest(symbol, interval)
    time.sleep(1.6)
    fr = fetch_funding_rate(symbol, interval)
    time.sleep(1.6)
    liq = fetch_liquidations(symbol, interval)
    time.sleep(1.6)
    ls = fetch_ls_ratio(symbol, interval)

    if ohlcv.empty:
        return pd.DataFrame()

    # Merge tout sur l'index timestamp
    df = ohlcv.copy()
    for extra in [oi, fr, liq, ls]:
        if not extra.empty:
            df = df.join(extra, how="left")

    # Forward-fill les colonnes supplementaires (elles peuvent avoir des gaps)
    extra_cols = [c for c in df.columns if c not in ohlcv.columns]
    if extra_cols:
        df[extra_cols] = df[extra_cols].ffill()

    df.to_parquet(cache_file)
    print(f"  TOTAL: {len(df)} rows, {len(df.columns)} columns")
    print(f"  Columns: {list(df.columns)}")

    return df


def load_cached(symbol="BTCUSDT_PERP.A", interval="1hour"):
    """Charge le dataset depuis le cache s'il existe."""
    cache_file = f"{CACHE_DIR}/full_{symbol}_{interval}.parquet"
    if os.path.exists(cache_file):
        return pd.read_parquet(cache_file)
    return fetch_full_dataset(symbol, interval)


if __name__ == "__main__":
    # Fetch tous les timeframes utiles
    for interval in ["5min", "15min", "1hour", "daily"]:
        df = fetch_full_dataset("BTCUSDT_PERP.A", interval)
        print()
        time.sleep(3)
