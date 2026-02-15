# botrade_adaptive_v12.py
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator


# ============================================================
# EVENTOS CANÓNICOS (SONIDOS / OVERLAY / LOG)
# ============================================================
EVENT_BUY = "BUY_SIGNAL"
EVENT_SELL = "SELL_SIGNAL"
EVENT_WAIT = "WAIT"
EVENT_BLOCK = "BLOCKED"
EVENT_EXIT = "EXIT_SIGNAL"
EVENT_FLOOR = "FLOOR_TOUCH"
EVENT_CEILING = "CEILING_TOUCH"
# === ZONAS (Modo Eyu Range) ===
EVENT_BUY_ZONE   = "BUY_ZONE_LOW"
EVENT_SELL_ZONE  = "SELL_ZONE_HIGH"
EVENT_NO_TRADE   = "NO_TRADE_MID"
EVENT_RANGE_OK   = "RANGE_OK"
EVENT_BREAKOUT   = "BREAKOUT_RISK"


AUDIO_MAP = {
    EVENT_BUY: "AUDIO_BUY",        # 4 pitidos cortos
    EVENT_SELL: "AUDIO_SELL",      # 1 pitido largo
    EVENT_EXIT: "AUDIO_EXIT",      # 2 pitidos medios
    EVENT_BLOCK: "AUDIO_BLOCK",    # click corto (opcional)
    EVENT_FLOOR: "AUDIO_FLOOR",    # corto (opcional)
    EVENT_CEILING: "AUDIO_CEIL",   # corto (opcional)
    EVENT_WAIT: None               # WAIT sin sonido
}


# ============================================================
# CONFIG BASE (DEFAULTS) - se pueden tunear por perfil
# ============================================================
@dataclass
class BaseParams:
    EMA_FAST: int = 9
    EMA_SLOW: int = 20
    RSI_PERIOD: int = 14
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9

    LEVEL_LOOKBACK: int = 50
    LEVEL_TOUCH_PIPS: float = 2.0
    EXTENSION_PIPS: float = 12.0

    RSI_TURN_DELTA: float = 0.2
    MACD_DECEL_MIN: float = 0.0

    PIP_RES_LOOKBACK: int = 5
    PIP_EXHAUST_LAST_MAX: float = 6.0
    PIP_PEAK_MIN: float = 10.0

    PB_SANE_MIN: float = 3.0
    PB_SANE_MAX: float = 7.0
    PB_DANGER_MIN: float = 8.0
    PB_DANGER_MAX: float = 10.0
    PB_EXIT: float = 11.0

    # bias por comportamiento (0 = neutral)
    BIAS_LONG: float = 0.0   # + favorece BUY
    BIAS_SHORT: float = 0.0  # + favorece SELL

    # “no operar” si tu estilo es de trades más largos y el bot intenta scalp agresivo
    MIN_HOLD_SEC_TARGET: int = 60
    MAX_HOLD_SEC_TARGET: int = 1200


@dataclass
class SignalConfig:
    symbol: str
    digits: int = 5
    news_level: int = 0
    pip_res_lookback: int = 5


@dataclass
class Check:
    ok: bool
    side: str
    info: str


# ============================================================
# PERFIL (DETECTA PATRONES DE TU TRADEO)
# ============================================================
@dataclass
class TraderProfile:
    updated_at: str = ""
    symbol: str = "EURUSD"

    trades_total: int = 0
    winrate: float = 0.0

    # comportamiento por lado
    buy_ratio: float = 0.5
    sell_ratio: float = 0.5
    winrate_buy: float = 0.0
    winrate_sell: float = 0.0

    # lotaje típico
    lot_median: float = 0.0
    lot_p90: float = 0.0
    lot_modes: List[float] = None

    # duración típica (si se puede)
    hold_sec_median: float = 0.0
    hold_sec_p90: float = 0.0

    # rendimiento
    avg_profit: float = 0.0
    avg_profit_buy: float = 0.0
    avg_profit_sell: float = 0.0

    # horarios
    top_hours: List[int] = None

    # tuning sugerido
    tuned_params: Dict[str, Any] = None


PROFILE_FILE = "botrade_profile.json"
TUNED_FILE = "botrade_tuned_params.json"


# ============================================================
# UTIL PIPS
# ============================================================
def pip_size_from_digits(digits: int) -> float:
    return 0.01 if digits in (2, 3) else 0.0001


# ============================================================
# INDICADORES
# ============================================================
def indicators(df: pd.DataFrame, p: BaseParams) -> pd.DataFrame:
    d = df.copy()
    close = d["close"].astype(float)

    d["ema_fast"] = EMAIndicator(close, p.EMA_FAST).ema_indicator()
    d["ema_slow"] = EMAIndicator(close, p.EMA_SLOW).ema_indicator()
    d["rsi"] = RSIIndicator(close, p.RSI_PERIOD).rsi()

    macd = MACD(close, p.MACD_FAST, p.MACD_SLOW, p.MACD_SIGNAL)
    d["macd_hist"] = macd.macd_diff()

    return d


# ============================================================
# CONDICIONES (ETP-M5 estilo)
# ============================================================
def cond_level(d: pd.DataFrame, pip: float, p: BaseParams) -> Tuple[Check, Optional[str]]:
    w = d.tail(p.LEVEL_LOOKBACK)
    last = d.iloc[-1]

    low = float(w["low"].min())
    high = float(w["high"].max())
    close = float(last["close"])
    ema_slow = float(last["ema_slow"])

    tol = p.LEVEL_TOUCH_PIPS * pip
    ext = (close - ema_slow) / pip

    # piso / techo con evento específico
    if close <= low + tol or ext <= -p.EXTENSION_PIPS:
        return Check(True, "BUY", "level_floor_or_extended"), EVENT_FLOOR
    if close >= high - tol or ext >= p.EXTENSION_PIPS:
        return Check(True, "SELL", "level_ceiling_or_extended"), EVENT_CEILING

    return Check(False, "NONE", "level_no"), None


def cond_ema(d: pd.DataFrame, pip: float, p: BaseParams) -> Check:
    """
    EMA NO decide BUY/SELL.
    Solo confirma (suma score) si hay 'touch' a EMA_FAST o EMA_SLOW.
    Esto evita sesgos falsos (bug típico).
    """
    last = d.iloc[-1]
    tol = p.LEVEL_TOUCH_PIPS * pip

    if abs(float(last["close"]) - float(last["ema_fast"])) <= tol:
        return Check(True, "NONE", "ema_fast_touch")
    if abs(float(last["close"]) - float(last["ema_slow"])) <= tol:
        return Check(True, "NONE", "ema_slow_touch")

    return Check(False, "NONE", "ema_no")



def cond_rsi(d: pd.DataFrame, p: BaseParams) -> Check:
    r3, r2, r1 = [float(x) for x in d["rsi"].iloc[-3:]]
    if r3 > r2 < r1 and (r1 - r2) >= p.RSI_TURN_DELTA:
        return Check(True, "BUY", "rsi_valley")
    if r3 < r2 > r1 and (r2 - r1) >= p.RSI_TURN_DELTA:
        return Check(True, "SELL", "rsi_peak")
    return Check(False, "NONE", "rsi_no")


def cond_macd(d: pd.DataFrame, p: BaseParams) -> Check:
    h3, h2, h1 = [float(x) for x in d["macd_hist"].iloc[-3:]]

    # desaceleración (barras más pequeñas)
    if abs(h1) < abs(h2) and abs(h2) <= abs(h3) + 1e-12:
        if h2 < -p.MACD_DECEL_MIN:
            return Check(True, "BUY", "macd_decel_up")
        if h2 > p.MACD_DECEL_MIN:
            return Check(True, "SELL", "macd_decel_down")

    return Check(False, "NONE", "macd_no")


# ============================================================
# PIPS (resistencia dinámica)
# ============================================================
def ranges_pips(d: pd.DataFrame, pip: float, n: int) -> List[float]:
    return [float((r["high"] - r["low"]) / pip) for _, r in d.tail(n).iterrows()]


def accel_flag(r: List[float]) -> bool:
    return len(r) >= 3 and r[-3] < r[-2] < r[-1]


def pip_class(r: List[float], p: BaseParams) -> str:
    if len(r) < 3:
        return "UNKNOWN"
    a, b, c = r[-3:]
    if a < b < c:
        return "INCREASING"
    if a > b > c and c <= p.PIP_EXHAUST_LAST_MAX:
        return "EXHAUSTED"
    return "FLAT"


def pullback(d: pd.DataFrame, pip: float, side: str) -> float:
    t = d.tail(12)
    close = float(t.iloc[-1]["close"])
    if side == "BUY":
        return abs(float(t["high"].max()) - close) / pip
    if side == "SELL":
        return abs(close - float(t["low"].min())) / pip
    return 0.0


def pb_class(pb: float, p: BaseParams) -> str:
    if pb >= p.PB_EXIT:
        return "EXIT"
    if pb >= p.PB_DANGER_MIN:
        return "DANGER"
    if pb >= p.PB_SANE_MIN:
        return "SANE"
    return "NEUTRAL"


# ============================================================
# MOTOR DE SEÑAL (v12)
# ============================================================
def signal_v12(df_ohlc: pd.DataFrame, cfg: SignalConfig, params: BaseParams) -> Dict[str, Any]:
    pip = pip_size_from_digits(cfg.digits)
    d = indicators(df_ohlc, params).dropna()
    if len(d) < max(params.LEVEL_LOOKBACK, 30):
        return {"action": "WAIT", "event": EVENT_WAIT, "reason": "not_enough_data", "score": 0, "meta": {}}

    c1, lvl_event = cond_level(d, pip, params)
    c2 = cond_ema(d, pip, params)
    c3 = cond_rsi(d, params)
    c4 = cond_macd(d, params)

    checks = [c1, c2, c3, c4]
    score = sum(c.ok for c in checks)

    buy = sum(c.ok and c.side == "BUY" for c in checks)
    sell = sum(c.ok and c.side == "SELL" for c in checks)

    # Sesgo adaptativo por tu comportamiento (suave, no “adivina”)
    buy_score = buy + (1 if params.BIAS_LONG >= 0.25 else 0)
    sell_score = sell + (1 if params.BIAS_SHORT >= 0.25 else 0)

    side = "BUY" if buy_score > sell_score else "SELL" if sell_score > buy_score else "NONE"

    r = ranges_pips(d, pip, cfg.pip_res_lookback)
    accel = accel_flag(r)
    strength = pip_class(r, params)

    pb = pullback(d, pip, side)
    pbk = pb_class(pb, params)

    meta = {
        "ranges_pips": r,
        "accel": accel,
        "strength": strength,
        "pb": pb,
        "pb_class": pbk,
        "checks": [c.info for c in checks],
        "bias_long": params.BIAS_LONG,
        "bias_short": params.BIAS_SHORT,
    }

    # Salida por giro/retroceso peligroso (modo “cierra antes de que se pudra”)
    if pbk == "EXIT":
        return {"action": "EXIT", "event": EVENT_EXIT, "reason": "pullback_exit", "score": score, "meta": meta}

    # Bloqueo por aceleración (evita “perseguir precio”)
    if strength == "INCREASING" and accel:
        return {"action": "WAIT", "event": EVENT_BLOCK, "reason": "pips_accel_block", "score": score, "meta": meta}

    # Reglas base: mínimo 3/4
    if score < 3 or side == "NONE":
        # si tocó piso/techo, emitimos evento específico (opcional sonido)
        if lvl_event:
            return {"action": "WAIT", "event": lvl_event, "reason": "level_touch_only", "score": score, "meta": meta}
        return {"action": "WAIT", "event": EVENT_WAIT, "reason": f"score_{score}/4", "score": score, "meta": meta}

    # Entrada OK
    if side == "BUY":
        return {"action": "BUY", "event": EVENT_BUY, "reason": "entry_buy_ok", "score": score, "meta": meta}
    if side == "SELL":
        return {"action": "SELL", "event": EVENT_SELL, "reason": "entry_sell_ok", "score": score, "meta": meta}

    return {"action": "WAIT", "event": EVENT_WAIT, "reason": "fallback", "score": score, "meta": meta}


# ============================================================
# ANALIZADOR DE HISTORIAL (MT5 O CSV)
# ============================================================
def load_trades_from_csv(path: str) -> pd.DataFrame:
    """
    CSV esperado (mínimo columnas):
    symbol, type (Buy/Sell), volume, open_time, close_time, profit
    Puedes exportar desde tu broker o construirlo.
    """
    df = pd.read_csv(path)
    # normaliza
    df.columns = [c.strip().lower() for c in df.columns]
    # aliases
    if "type" not in df.columns and "side" in df.columns:
        df["type"] = df["side"]
    df["type"] = df["type"].astype(str).str.upper().str.replace(" ", "")
    df["side"] = df["type"].replace({"BUY": "BUY", "SELL": "SELL"})
    df["volume"] = df["volume"].astype(float)
    df["profit"] = df["profit"].astype(float)

    # tiempos
    df["open_time"] = pd.to_datetime(df["open_time"])
    df["close_time"] = pd.to_datetime(df["close_time"])
    df["hold_sec"] = (df["close_time"] - df["open_time"]).dt.total_seconds().clip(lower=0)

    if "symbol" not in df.columns:
        df["symbol"] = "UNKNOWN"
    return df


def load_trades_from_mt5(symbol: str, days: int = 7) -> pd.DataFrame:
    """
    Requiere MetaTrader5 instalado y sesión iniciada.
    Lee deals/historial del terminal.
    """
    try:
        import MetaTrader5 as mt5
    except Exception as e:
        raise RuntimeError(f"MetaTrader5 no disponible: {e}")

    if not mt5.initialize():
        raise RuntimeError("No se pudo inicializar MT5. Abre tu terminal y vuelve a intentar.")

    utc_to = datetime.now(timezone.utc)
    utc_from = utc_to - timedelta(days=days)

    deals = mt5.history_deals_get(utc_from, utc_to)
    if deals is None:
        raise RuntimeError("MT5 no devolvió deals. Revisa permisos / historial.")

    df = pd.DataFrame(list(deals))
    if df.empty:
        return df

    # Filtra símbolo y deals de trading (puede variar según broker)
    df = df[df["symbol"] == symbol].copy()

    # Mapea tipo
    # DEAL_TYPE_BUY=0, DEAL_TYPE_SELL=1 en muchos builds, pero mejor detectar por "type" numérico
    # Si tu build difiere, ajustamos.
    df["side"] = df["type"].map({0: "BUY", 1: "SELL"}).fillna("OTHER")

    # tiempos
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)

    # En MT5 deals, no siempre hay open/close por ticket; esto es “deal-level”.
    # Construimos trades simples agrupando por position_id cuando exista.
    key = "position_id" if "position_id" in df.columns else None
    if key:
        g = df.groupby(key, dropna=True)
        rows = []
        for pid, d0 in g:
            if d0["side"].isin(["BUY", "SELL"]).sum() == 0:
                continue
            # primera ejecución = open, última = close (aprox)
            d0 = d0.sort_values("time")
            side = d0["side"].iloc[0] if d0["side"].iloc[0] in ("BUY", "SELL") else "OTHER"
            open_time = d0["time"].iloc[0]
            close_time = d0["time"].iloc[-1]
            volume = float(d0["volume"].abs().max()) if "volume" in d0.columns else float("nan")
            profit = float(d0["profit"].sum()) if "profit" in d0.columns else 0.0
            rows.append({
                "symbol": symbol,
                "side": side,
                "volume": volume,
                "open_time": open_time,
                "close_time": close_time,
                "profit": profit
            })
        out = pd.DataFrame(rows)
    else:
        # fallback: agregamos por side
        out = df[df["side"].isin(["BUY", "SELL"])].copy()
        out = out.rename(columns={"time": "open_time"})
        out["close_time"] = out["open_time"]
        out["hold_sec"] = 0.0
        out["volume"] = out.get("volume", 0.0)
        out["profit"] = out.get("profit", 0.0)
        out["symbol"] = symbol

    out["open_time"] = pd.to_datetime(out["open_time"])
    out["close_time"] = pd.to_datetime(out["close_time"])
    out["hold_sec"] = (out["close_time"] - out["open_time"]).dt.total_seconds().clip(lower=0)
    out["volume"] = out["volume"].astype(float)
    out["profit"] = out["profit"].astype(float)

    return out


def detect_lot_modes(volumes: pd.Series) -> List[float]:
    # “modos” aproximados redondeando a 2 decimales
    if volumes.empty:
        return []
    v = volumes.round(2)
    top = v.value_counts().head(5)
    return [float(x) for x in top.index.tolist()]


def build_profile(trades: pd.DataFrame, symbol: str) -> TraderProfile:
    p = TraderProfile()
    p.updated_at = datetime.now().isoformat(timespec="seconds")
    p.symbol = symbol

    if trades is None or trades.empty:
        p.trades_total = 0
        p.lot_modes = []
        p.top_hours = []
        p.tuned_params = {}
        return p

    t = trades.copy()
    t = t[t["symbol"].astype(str).str.upper().eq(symbol.upper())].copy()
    if t.empty:
        p.trades_total = 0
        p.lot_modes = []
        p.top_hours = []
        p.tuned_params = {}
        return p

    t["is_win"] = t["profit"] > 0
    p.trades_total = int(len(t))
    p.winrate = float(t["is_win"].mean())

    buys = t[t["side"] == "BUY"]
    sells = t[t["side"] == "SELL"]

    p.buy_ratio = float(len(buys) / len(t))
    p.sell_ratio = float(len(sells) / len(t))

    p.winrate_buy = float(buys["is_win"].mean()) if len(buys) else 0.0
    p.winrate_sell = float(sells["is_win"].mean()) if len(sells) else 0.0

    p.lot_median = float(t["volume"].median())
    p.lot_p90 = float(t["volume"].quantile(0.90))
    p.lot_modes = detect_lot_modes(t["volume"])

    p.hold_sec_median = float(t["hold_sec"].median()) if "hold_sec" in t.columns else 0.0
    p.hold_sec_p90 = float(t["hold_sec"].quantile(0.90)) if "hold_sec" in t.columns else 0.0

    p.avg_profit = float(t["profit"].mean())
    p.avg_profit_buy = float(buys["profit"].mean()) if len(buys) else 0.0
    p.avg_profit_sell = float(sells["profit"].mean()) if len(sells) else 0.0

    # horas más comunes de entrada
    t["hour"] = pd.to_datetime(t["open_time"]).dt.hour
    p.top_hours = [int(h) for h in t["hour"].value_counts().head(5).index.tolist()]

    p.tuned_params = suggest_tuning(p)
    return p


def suggest_tuning(profile: TraderProfile) -> Dict[str, Any]:
    """
    Tuning robusto: NO “reinventa” tu estrategia, solo ajusta tolerancias/bias
    según tu comportamiento real.
    """
    tuned = {}

    # 1) Sesgo por lado: si el usuario gana más en BUY o SELL, sesgo suave.
    buy_edge = profile.winrate_buy - profile.winrate_sell
    if buy_edge >= 0.08:
        tuned["BIAS_LONG"] = 0.30
        tuned["BIAS_SHORT"] = 0.00
    elif buy_edge <= -0.08:
        tuned["BIAS_LONG"] = 0.00
        tuned["BIAS_SHORT"] = 0.30
    else:
        tuned["BIAS_LONG"] = 0.10
        tuned["BIAS_SHORT"] = 0.10

    # 2) Si tu estilo es de trades más largos (p. ej. horas), subimos filtros anti-scalp
    # (en tu screenshot hay posiciones de varias horas)
    if profile.hold_sec_median >= 1800:  # 30 min+
        tuned["PIP_RES_LOOKBACK"] = 5
        tuned["PB_EXIT"] = 12.0         # deja respirar un poco
        tuned["LEVEL_TOUCH_PIPS"] = 2.5 # tolera “besitos” a nivel/EMA
    elif profile.hold_sec_median <= 300:  # 5 min-
        tuned["PB_EXIT"] = 10.5
        tuned["LEVEL_TOUCH_PIPS"] = 2.0

    # 3) Si lotaje típico es grande (p. ej. >0.5), endurece confirmación RSI para evitar entradas por ruido
    if profile.lot_median >= 0.50:
        tuned["RSI_TURN_DELTA"] = 0.25
    else:
        tuned["RSI_TURN_DELTA"] = 0.20

    # 4) Seguridad mínima: si winrate bajo, más estrictos
    if profile.winrate < 0.52:
        tuned["EXTENSION_PIPS"] = 14.0
    else:
        tuned["EXTENSION_PIPS"] = 12.0

    return tuned


def apply_tuned_params(base: BaseParams, tuned: Dict[str, Any]) -> BaseParams:
    b = BaseParams(**asdict(base))
    for k, v in (tuned or {}).items():
        if hasattr(b, k):
            setattr(b, k, v)
    return b


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# EJECUCIÓN DEL PERFIL (CORRE CUANDO QUIERAS)
# ============================================================
def update_profile(symbol: str, source: str = "mt5", csv_path: str = "", days: int = 7) -> TraderProfile:
    if source == "csv":
        trades = load_trades_from_csv(csv_path)
    else:
        trades = load_trades_from_mt5(symbol, days=days)

    prof = build_profile(trades, symbol=symbol)
    save_json(PROFILE_FILE, asdict(prof))
    save_json(TUNED_FILE, prof.tuned_params or {})
    return prof


# ============================================================
# EJEMPLO DE INTEGRACIÓN (tu loop debe llamar esto)
# ============================================================
def load_runtime_params() -> BaseParams:
    base = BaseParams()
    tuned = load_json(TUNED_FILE) or {}
    return apply_tuned_params(base, tuned)


# ============================================================
# MAIN (opcional): corre perfil desde terminal
# ============================================================
if __name__ == "__main__":
    # Uso:
    # 1) MT5:
    #   python botrade_adaptive_v12.py
    #
    # 2) CSV:
    #   python botrade_adaptive_v12.py csv path_al_archivo.csv

    import sys

    symbol = "EURUSD"
    if len(sys.argv) >= 2 and sys.argv[1].lower() == "csv":
        if len(sys.argv) < 3:
            raise SystemExit("Falta CSV path: python botrade_adaptive_v12.py csv trades.csv")
        prof = update_profile(symbol, source="csv", csv_path=sys.argv[2], days=7)
    else:
        prof = update_profile(symbol, source="mt5", csv_path="", days=14)

    print("PROFILE UPDATED:")
    print(json.dumps(asdict(prof), indent=2, ensure_ascii=False))
