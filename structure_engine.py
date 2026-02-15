# ===========================
# structure_engine.py
# BOTRADE - Motor de Estructura (PISO/TECHO/SUBNIVELES/MICRO-RANGO/EXTENSIÓN/TRAMPAS)
# Timeframe: M5 (pero funciona en cualquier OHLC)
# Requisitos: pandas, numpy
# ===========================

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------
# Config
# ---------------------------
@dataclass
class StructureConfig:
    lookback: int = 200              # para piso/techo + pivots
    micro_lookback: int = 50         # para micro-rango
    q_low: float = 0.05
    q_high: float = 0.95

    pivot_left: int = 2
    pivot_right: int = 2

    cluster_pips: float = 4.0        # pivots cercanos se agrupan si están dentro de X pips
    touch_pips: float = 2.0          # "toca" nivel si está a <= X pips
    stophunt_buffer_pips: float = 2.5  # ruptura "real" vs spike

    max_levels: int = 10             # max subniveles a devolver

    atr_period: int = 14
    extend_z: float = 1.2            # dist_pips / ATR_pips >= extend_z => extendido

    # Fair value:
    fair_mode: str = "EMA20"         # "EMA20" | "EMA50" | "MEDIAN"
    median_period: int = 50


# ---------------------------
# Output Context
# ---------------------------
@dataclass
class StructureContext:
    piso: Optional[float]
    techo: Optional[float]
    subniveles: List[float]
    zona_media: Optional[float]

    micro_rango: Dict[str, float]  # low/high/mid/width_pips

    extension: Dict[str, object]   # dir/z_like/dist_pips
    toque_nivel: Dict[str, object] # tipo/nivel/dist_pips

    trampa_probable: Dict[str, object]  # tipo/score_0_100

    estructura_estado: str          # RANGO | TENDENCIA_ALCISTA | TENDENCIA_BAJISTA | TRANSICION
    confianza_0_100: int            # score general (0-100)


# ---------------------------
# Helpers
# ---------------------------
def _ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas OHLC: {sorted(list(missing))}")
    return df


def _atr_pips(df: pd.DataFrame, pip: float, period: int) -> float:
    """ATR simple (Wilder-like con EMA) en pips."""
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]

    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    # EMA para ATR
    alpha = 2 / (period + 1)
    atr = np.zeros_like(tr)
    atr[0] = tr[0]
    for i in range(1, len(tr)):
        atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

    atr_last = float(atr[-1])
    return max(atr_last / pip, 0.0001)  # evitar división por cero


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _find_pivots(df: pd.DataFrame, left: int, right: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """
    Retorna listas de (index, price):
    - pivot_highs: high[i] es mayor que highs en ventana i-left..i+right
    - pivot_lows:  low[i]  es menor que lows  en ventana i-left..i+right
    """
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)

    ph = []
    pl = []

    for i in range(left, n - right):
        h = highs[i]
        l = lows[i]

        if h == np.max(highs[i - left : i + right + 1]) and np.sum(highs[i - left : i + right + 1] == h) == 1:
            ph.append((i, float(h)))
        if l == np.min(lows[i - left : i + right + 1]) and np.sum(lows[i - left : i + right + 1] == l) == 1:
            pl.append((i, float(l)))

    return ph, pl


def _cluster_levels(levels: List[Tuple[int, float]], pip: float, cluster_pips: float) -> List[float]:
    """
    Agrupa niveles cercanos en pips; usa media ponderada por recencia (más reciente pesa más).
    levels: lista de (idx, price)
    """
    if not levels:
        return []

    # Ordenar por precio para clusterizar
    levels_sorted = sorted(levels, key=lambda x: x[1])
    cluster_dist = cluster_pips * pip

    clusters: List[List[Tuple[int, float]]] = []
    current = [levels_sorted[0]]

    for it in levels_sorted[1:]:
        if abs(it[1] - current[-1][1]) <= cluster_dist:
            current.append(it)
        else:
            clusters.append(current)
            current = [it]
    clusters.append(current)

    # Centro por cluster con recencia:
    out = []
    for c in clusters:
        # weights por idx: más alto (más nuevo) pesa más
        idxs = np.array([x[0] for x in c], dtype=float)
        prices = np.array([x[1] for x in c], dtype=float)
        # normalizar recencia
        w = (idxs - idxs.min() + 1.0)
        w = w / w.sum()
        out.append(float(np.sum(prices * w)))

    return out


def _pick_top_levels(levels: List[float], df: pd.DataFrame, pip: float, touch_pips: float, max_levels: int) -> List[float]:
    """
    Prioriza niveles por "touch count" reciente + cercanía a precio actual.
    """
    if not levels:
        return []

    price = float(df["close"].iloc[-1])
    tol = touch_pips * pip

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()

    scored = []
    for lv in levels:
        touches = int(np.sum((lo <= lv + tol) & (hi >= lv - tol)))
        dist = abs(price - lv)
        # score: toques (principal) y penaliza distancia
        score = touches * 10.0 - (dist / pip) * 0.25
        scored.append((score, lv))

    scored.sort(reverse=True, key=lambda x: x[0])
    picked = [lv for _, lv in scored[:max_levels]]

    # Ordenarlos para lectura humana (de menor a mayor)
    return sorted(picked)


def _micro_range(df: pd.DataFrame, pip: float, micro_lookback: int) -> Dict[str, float]:
    d = df.tail(max(10, micro_lookback))
    micro_low = float(d["low"].min())
    micro_high = float(d["high"].max())
    mid = (micro_low + micro_high) / 2.0
    width_pips = (micro_high - micro_low) / pip
    return {
        "low": micro_low,
        "high": micro_high,
        "mid": mid,
        "width_pips": float(width_pips),
    }


def _fair_value(df: pd.DataFrame, cfg: StructureConfig) -> float:
    close = df["close"]
    if cfg.fair_mode.upper() == "EMA50":
        return float(_ema(close, 50).iloc[-1])
    if cfg.fair_mode.upper() == "MEDIAN":
        return float(close.tail(cfg.median_period).median())
    # default EMA20
    return float(_ema(close, 20).iloc[-1])


def _detect_state(df: pd.DataFrame, pip: float, piso: float, techo: float, micro: Dict[str, float]) -> str:
    """
    Clasificación simple:
    - Si micro width pequeño => RANGO
    - Si el precio se pega al techo y micro va subiendo => TENDENCIA_ALCISTA
    - Si el precio se pega al piso y micro va bajando => TENDENCIA_BAJISTA
    - Si nada claro => TRANSICION
    """
    width = micro["width_pips"]
    close = float(df["close"].iloc[-1])
    # heurísticos razonables para M5
    if width <= 18.0:
        return "RANGO"

    # tendencia por pendiente de EMA20 (suave)
    ema20 = _ema(df["close"], 20)
    slope = float(ema20.iloc[-1] - ema20.iloc[-6]) / pip  # ~25 min
    near_top = abs(close - techo) / pip <= 6.0
    near_bottom = abs(close - piso) / pip <= 6.0

    if slope > 1.0 and near_top:
        return "TENDENCIA_ALCISTA"
    if slope < -1.0 and near_bottom:
        return "TENDENCIA_BAJISTA"
    return "TRANSICION"


def _closest_level(price: float, levels: List[float]) -> Tuple[Optional[float], float]:
    if not levels:
        return None, float("inf")
    dists = [abs(price - lv) for lv in levels]
    j = int(np.argmin(dists))
    return levels[j], float(dists[j])


def _touch_level(df: pd.DataFrame, pip: float, cfg: StructureConfig, piso: float, techo: float, subniveles: List[float], fair: float) -> Dict[str, object]:
    price = float(df["close"].iloc[-1])
    tol = cfg.touch_pips * pip

    # Candidato: piso/techo/subnivel/fair
    candidates: List[Tuple[str, float]] = [("PISO", piso), ("TECHO", techo)]
    candidates += [("SUBNIVEL", lv) for lv in subniveles]
    candidates.append(("MEDIA", fair))

    best_type = "NONE"
    best_level = None
    best_dist = float("inf")

    for typ, lv in candidates:
        dist = abs(price - lv)
        if dist < best_dist:
            best_dist = dist
            best_type = typ
            best_level = lv

    dist_pips = best_dist / pip
    if dist_pips <= cfg.touch_pips:
        return {"tipo": best_type, "nivel": float(best_level), "dist_pips": float(dist_pips)}
    return {"tipo": "NONE", "nivel": None, "dist_pips": float(dist_pips)}


def _extension(df: pd.DataFrame, pip: float, cfg: StructureConfig, fair: float, atr_pips: float) -> Dict[str, object]:
    close = float(df["close"].iloc[-1])
    dist_pips = abs(close - fair) / pip
    z_like = dist_pips / max(atr_pips, 0.0001)

    if z_like >= cfg.extend_z:
        direction = "UP" if close > fair else "DOWN"
        return {"dir": direction, "z_like": float(z_like), "dist_pips": float(dist_pips)}
    return {"dir": "NONE", "z_like": float(z_like), "dist_pips": float(dist_pips)}


def _trap_detector(df: pd.DataFrame, pip: float, cfg: StructureConfig, piso: float, techo: float, subniveles: List[float], micro: Dict[str, float]) -> Dict[str, object]:
    """
    Detecta STOP_HUNT o FALSE_BREAK usando últimas 2-4 velas.
    """
    if len(df) < 6:
        return {"tipo": "NONE", "score_0_100": 0}

    d = df.tail(6).copy()
    # última vela y previa
    o1, h1, l1, c1 = [float(d[col].iloc[-1]) for col in ["open", "high", "low", "close"]]
    o0, h0, l0, c0 = [float(d[col].iloc[-2]) for col in ["open", "high", "low", "close"]]

    levels = [piso, techo] + subniveles
    buffer = cfg.stophunt_buffer_pips * pip

    # Nivel relevante (más cercano al close actual)
    lv, _ = _closest_level(c1, levels)
    if lv is None:
        return {"tipo": "NONE", "score_0_100": 0}

    # STOP_HUNT_UP: rompe arriba y cierra abajo del nivel
    if (h1 > lv + buffer) and (c1 < lv):
        # confirmación: vela previa/actual mantiene debajo
        confirm = 1 if c0 < lv else 0
        score = 70 + 15 * confirm
        return {"tipo": "STOP_HUNT_UP", "score_0_100": int(min(100, score))}

    # STOP_HUNT_DOWN
    if (l1 < lv - buffer) and (c1 > lv):
        confirm = 1 if c0 > lv else 0
        score = 70 + 15 * confirm
        return {"tipo": "STOP_HUNT_DOWN", "score_0_100": int(min(100, score))}

    # FALSE_BREAK_UP: cierre rompe arriba, y regresa dentro del micro-rango pronto
    micro_high = float(micro["high"])
    micro_low = float(micro["low"])
    # "dentro" = close entre micro_low y micro_high (con buffer)
    inside_now = (c1 <= micro_high + buffer) and (c1 >= micro_low - buffer)
    broke_up_prev = c0 > lv + (0.5 * buffer)

    if broke_up_prev and inside_now and c1 < lv:
        return {"tipo": "FALSE_BREAK_UP", "score_0_100": 60}

    # FALSE_BREAK_DOWN
    broke_dn_prev = c0 < lv - (0.5 * buffer)
    if broke_dn_prev and inside_now and c1 > lv:
        return {"tipo": "FALSE_BREAK_DOWN", "score_0_100": 60}

    return {"tipo": "NONE", "score_0_100": 0}


def _confidence_score(toque: Dict[str, object], ext: Dict[str, object], trap: Dict[str, object], subniveles: List[float], micro: Dict[str, float]) -> int:
    score = 0

    # toque
    if toque["tipo"] in {"PISO", "TECHO", "SUBNIVEL"}:
        score += 35
    elif toque["tipo"] == "MEDIA":
        score += 15

    # extensión
    if ext["dir"] != "NONE":
        score += 25

    # trampa
    score += int(min(25, trap["score_0_100"] * 0.25))

    # micro-rango "útil"
    width = micro["width_pips"]
    if 8.0 <= width <= 25.0:
        score += 10

    # subniveles suficientes
    if len(subniveles) >= 4:
        score += 5

    return int(max(0, min(100, score)))


# ---------------------------
# Main
# ---------------------------
def structure_context(df: pd.DataFrame, pip: float, cfg: Optional[StructureConfig] = None) -> StructureContext:
    cfg = cfg or StructureConfig()
    df = _ensure_ohlc(df)

    if len(df) < max(cfg.lookback, cfg.micro_lookback, cfg.atr_period, 20) + 10:
        # Aun así devolvemos algo, pero con baja confianza
        tail = df.copy()
    else:
        tail = df.tail(cfg.lookback).copy()

    # Piso/Techo por cuantiles
    piso = float(tail["low"].quantile(cfg.q_low))
    techo = float(tail["high"].quantile(cfg.q_high))

    # Pivots => niveles (high + low) => cluster => pick top
    ph, pl = _find_pivots(tail, cfg.pivot_left, cfg.pivot_right)
    pivots = ph + pl
    clustered = _cluster_levels(pivots, pip=pip, cluster_pips=cfg.cluster_pips)
    subs = _pick_top_levels(clustered, df=tail, pip=pip, touch_pips=cfg.touch_pips, max_levels=cfg.max_levels)

    # Micro rango
    micro = _micro_range(df, pip=pip, micro_lookback=cfg.micro_lookback)

    # Fair value + ATR pips
    fair = _fair_value(df, cfg)
    atrp = _atr_pips(df.tail(max(200, cfg.atr_period + 5)), pip=pip, period=cfg.atr_period)

    # Touch + Extension + Trap
    toque = _touch_level(df, pip=pip, cfg=cfg, piso=piso, techo=techo, subniveles=subs, fair=fair)
    ext = _extension(df, pip=pip, cfg=cfg, fair=fair, atr_pips=atrp)
    trap = _trap_detector(df, pip=pip, cfg=cfg, piso=piso, techo=techo, subniveles=subs, micro=micro)

    estado = _detect_state(df, pip=pip, piso=piso, techo=techo, micro=micro)

    conf = _confidence_score(toque, ext, trap, subs, micro)

    return StructureContext(
        piso=piso,
        techo=techo,
        subniveles=subs,
        zona_media=float(fair),
        micro_rango=micro,
        extension=ext,
        toque_nivel=toque,
        trampa_probable=trap,
        estructura_estado=estado,
        confianza_0_100=conf,
    )


# ---------------------------
# Utilidad: texto compacto (para overlay/log)
# ---------------------------
def structure_compact_text(ctx: StructureContext, pip_digits: int = 5) -> str:
    fmt = f"{{:.{pip_digits}f}}"
    piso = fmt.format(ctx.piso) if ctx.piso else "NA"
    techo = fmt.format(ctx.techo) if ctx.techo else "NA"
    touch = ctx.toque_nivel["tipo"]
    touch_dist = ctx.toque_nivel.get("dist_pips", 0.0)
    ext = ctx.extension["dir"]
    extz = ctx.extension.get("z_like", 0.0)
    trap = ctx.trampa_probable["tipo"]
    ts = ctx.trampa_probable.get("score_0_100", 0)
    w = ctx.micro_rango.get("width_pips", 0.0)
    return (
        f"STR {ctx.estructura_estado} | P:{piso} T:{techo} | "
        f"MICRO {w:.1f}p | TOUCH {touch} {touch_dist:.1f}p | "
        f"EXT {ext} z{extz:.2f} | TRAP {trap} {ts} | CONF {ctx.confianza_0_100}"
    )
