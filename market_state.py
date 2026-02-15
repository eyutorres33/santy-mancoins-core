# market_state.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional, Tuple, List

import pandas as pd
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ============================================================
# CONFIG
# ============================================================

@dataclass(frozen=True)
class MarketStateConfig:
    symbol: str = "EURUSD"

    # Open Range
    or_bars: int = 6                 # 6 velas M5 = 30 min
    or_touch_pips: float = 2.0       # cerca del hi/lo por pips

    # Sesiones (hora local de tu PC; si usas UTC en tus DF, ajusta abajo)
    london_open: time = time(2, 0)
    ny_open: time = time(8, 30)

    # Horario operativo permitido
    allow_from: time = time(1, 30)
    allow_to: time = time(16, 30)

    # Macro bias
    macro_ema_len: int = 200
    macro_neutral_pips: float = 3.0

    # Pip resistance
    pip_lookback: int = 5
    pip_decel_min_steps: int = 2
    pip_accel_min_steps: int = 2

    # News levels (0-3)
    news_block_level: int = 3
    news_half_level: int = 2


# ============================================================
# DATA STRUCTS
# ============================================================

@dataclass
class OpenRange:
    session: str
    start: datetime
    end: datetime
    high: float
    low: float
    mid: float
    ready: bool


@dataclass
class PipResistance:
    lookback: int
    ranges_pips: List[float]
    slope: str          # "DECEL" | "ACCEL" | "MIXED"
    note: str


@dataclass
class MarketState:
    # Gates
    allow_buy: bool
    allow_sell: bool
    caution: bool
    no_trade: bool
    reason: str

    # Debug útil (para overlay/log si quieres)
    macro_bias: str
    macro_dist_pips: float
    or_zone: str
    pip_slope: str


# ============================================================
# HELPERS
# ============================================================

def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df index must be a DatetimeIndex")
    return df.sort_index()


def _pip_size_for_symbol(symbol: str) -> float:
    # EURUSD: 0.0001, pares JPY: 0.01
    return 0.01 if "JPY" in symbol.upper() else 0.0001


def _within_hours(ts: datetime, cfg: MarketStateConfig) -> bool:
    t = ts.time()
    return cfg.allow_from <= t <= cfg.allow_to


def _session_window(ts: datetime, session_open: time) -> Tuple[datetime, datetime]:
    start = datetime.combine(ts.date(), session_open)
    end = start + timedelta(hours=6)  # ventana amplia; OR lo limita or_bars
    return start, end


def _compute_open_range(
    df_local: pd.DataFrame,
    cfg: MarketStateConfig,
    session_name: str,
    session_open: time,
) -> Optional[OpenRange]:
    """
    Open Range = máximo/mínimo de las primeras cfg.or_bars velas M5 desde la hora de apertura.
    """
    if df_local.empty:
        return None

    now_local = df_local.index[-1].to_pydatetime()
    start, _ = _session_window(now_local, session_open)

    df_s = df_local[df_local.index >= start]
    if df_s.empty:
        return OpenRange(session_name, start, start, 0.0, 0.0, 0.0, ready=False)

    df_or = df_s.iloc[: cfg.or_bars]
    if len(df_or) < cfg.or_bars:
        hi = float(df_or["high"].max())
        lo = float(df_or["low"].min())
        mid = (hi + lo) / 2.0 if (hi and lo) else 0.0
        end_or = df_or.index[-1].to_pydatetime()
        return OpenRange(session_name, start, end_or, hi, lo, mid, ready=False)

    hi = float(df_or["high"].max())
    lo = float(df_or["low"].min())
    mid = (hi + lo) / 2.0
    end_or = df_or.index[-1].to_pydatetime()
    return OpenRange(session_name, start, end_or, hi, lo, mid, ready=True)


def _detect_or_zone(
    price: float,
    cfg: MarketStateConfig,
    pip_size: float,
    or_london: Optional[OpenRange],
    or_ny: Optional[OpenRange],
) -> str:
    thr = cfg.or_touch_pips * pip_size

    # prioridad NY
    if or_ny and or_ny.ready:
        if abs(price - or_ny.high) <= thr:
            return "NY_HIGH"
        if abs(price - or_ny.low) <= thr:
            return "NY_LOW"

    if or_london and or_london.ready:
        if abs(price - or_london.high) <= thr:
            return "LONDON_HIGH"
        if abs(price - or_london.low) <= thr:
            return "LONDON_LOW"

    return "NONE"


def _ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def _macro_bias(
    df_macro: Optional[pd.DataFrame],
    cfg: MarketStateConfig,
    pip_size: float,
) -> Tuple[str, float]:
    """
    Macro bias con EMA200 sobre timeframe mayor (M15/H1).
    BULL si close > EMA + neutral_band
    BEAR si close < EMA - neutral_band
    """
    if df_macro is None or df_macro.empty:
        return "NEUTRAL", 0.0

    dfm = _ensure_datetime_index(df_macro)
    close = dfm["close"].astype(float)
    ema = _ema(close, cfg.macro_ema_len)

    last_close = float(close.iloc[-1])
    last_ema = float(ema.iloc[-1])

    dist_pips = (last_close - last_ema) / pip_size
    band = cfg.macro_neutral_pips

    if dist_pips > band:
        return "BULL", dist_pips
    if dist_pips < -band:
        return "BEAR", dist_pips
    return "NEUTRAL", dist_pips


def _pip_resistance(df_local: pd.DataFrame, cfg: MarketStateConfig, pip_size: float) -> PipResistance:
    """
    Usa tamaño (high-low) en pips de las últimas N velas.
    """
    df = df_local.copy()
    n = cfg.pip_lookback

    if len(df) < n:
        return PipResistance(lookback=n, ranges_pips=[], slope="MIXED", note="insufficient_data")

    tail = df.iloc[-n:]
    ranges = ((tail["high"] - tail["low"]) / pip_size).astype(float).tolist()

    decel_steps = 0
    accel_steps = 0

    for i in range(1, len(ranges)):
        if ranges[i] < ranges[i - 1]:
            decel_steps += 1
            accel_steps = 0
        elif ranges[i] > ranges[i - 1]:
            accel_steps += 1
            decel_steps = 0
        else:
            decel_steps = 0
            accel_steps = 0

    if decel_steps >= cfg.pip_decel_min_steps:
        return PipResistance(lookback=n, ranges_pips=ranges, slope="DECEL", note="fatigue_reversal_bias")

    if accel_steps >= cfg.pip_accel_min_steps:
        return PipResistance(lookback=n, ranges_pips=ranges, slope="ACCEL", note="momentum_continue_bias")

    return PipResistance(lookback=n, ranges_pips=ranges, slope="MIXED", note="no_clear_pip_slope")


# ============================================================
# ENGINE
# ============================================================

class MarketStateEngine:
    def __init__(self, cfg: Optional[MarketStateConfig] = None):
        self.cfg = cfg or MarketStateConfig()

    def compute(
        self,
        df_m5: pd.DataFrame,
        df_macro: Optional[pd.DataFrame] = None,
        news_level: Optional[int] = 0,
        margin_level_pct: Optional[float] = None,
    ) -> MarketState:
        cfg = self.cfg

        df_local = _ensure_datetime_index(df_m5)
        now_local = df_local.index[-1].to_pydatetime()

        pip_size = _pip_size_for_symbol(cfg.symbol)
        last_close = float(df_local["close"].iloc[-1])

        # 1) horario
        within_operating_hours = _within_hours(now_local, cfg)

        # 2) open range
        or_london = _compute_open_range(df_local, cfg, "LONDON", cfg.london_open)
        or_ny = _compute_open_range(df_local, cfg, "NY", cfg.ny_open)
        or_zone = _detect_or_zone(last_close, cfg, pip_size, or_london, or_ny)

        # 3) macro
        macro_bias, macro_dist_pips = _macro_bias(df_macro, cfg, pip_size)

        # 4) pips
        pip_resistance = _pip_resistance(df_local, cfg, pip_size)

        # ===========================
        # GATES / PERMISOS DE OPERAR
        # ===========================
        no_trade = False
        caution = False
        reason = "OK"

        # A) horario
        if not within_operating_hours:
            no_trade = True
            reason = "OUTSIDE_OPERATING_HOURS"

        # B) noticias
        if news_level is not None:
            if news_level >= cfg.news_block_level:
                no_trade = True
                reason = f"NEWS_BLOCK(level={news_level})"
            elif news_level >= cfg.news_half_level and not no_trade:
                caution = True
                reason = f"NEWS_CAUTION(level={news_level})"

        # C) margen
        if margin_level_pct is not None and margin_level_pct < 200.0:
            no_trade = True
            reason = f"MARGIN_FREEZE({margin_level_pct:.1f}%)"

        # D) permisos buy/sell por macro
        allow_buy = True
        allow_sell = True

        if macro_bias == "BULL":
            allow_sell = False
        elif macro_bias == "BEAR":
            allow_buy = False

        # E) pip resistance
        if pip_resistance.slope == "ACCEL" and macro_bias == "NEUTRAL" and not no_trade:
            caution = True
            reason = "PIP_ACCEL_NEUTRAL"

        if pip_resistance.slope == "DECEL" and or_zone != "NONE" and not no_trade:
            reason = f"REVERSAL_BIAS({or_zone}+DECEL)"

        return MarketState(
            allow_buy=(allow_buy and not no_trade),
            allow_sell=(allow_sell and not no_trade),
            caution=caution,
            no_trade=no_trade,
            reason=reason,
            macro_bias=macro_bias,
            macro_dist_pips=float(macro_dist_pips),
            or_zone=or_zone,
            pip_slope=pip_resistance.slope,
        )
