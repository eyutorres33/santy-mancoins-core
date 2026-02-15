# botrade_loop_adaptive.py  (ADAPTIVE ONLY) - EURUSD M5
# ============================================================
# - Usa botrade_adaptive_v12.py (signal_v12 + load_runtime_params)
# - FIX: mt5 definido antes de TIMEFRAME
# - Vela cerrada (evita vela viva)
# - Overlay (limpio) + sonidos SOLO operables vía overlay.py
# - Piso/Techo con cooldown separado
# ============================================================

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict
from botrade_live_trades import summarize_positions, compare_bot_vs_trader

import pandas as pd

# =========================
# ✅ MT5 (IMPORT SEGURO)
# =========================
try:
    import MetaTrader5 as mt5
except Exception as e:
    mt5 = None
    MT5_IMPORT_ERROR = e

# =========================
# ✅ ADAPTIVE ENGINE
# =========================
from botrade_adaptive_v12 import (
    SignalConfig,
    load_runtime_params,
    signal_v12,
    EVENT_BUY,
    EVENT_SELL,
    EVENT_WAIT,
    EVENT_BLOCK,
    EVENT_EXIT,
    EVENT_FLOOR,
    EVENT_CEILING,
)

# =========================
# ✅ OVERLAY NUEVO (LIMPIO + SONIDOS SOLO OPERABLES)
# =========================
from overlay import write_overlay  # <-- usa TU overlay.py nuevo

# =========================
# ✅ CONFIG GENERAL
# =========================
SYMBOL = "EURUSD"
TIMEFRAME_LABEL = "M5"
TF_MT5 = mt5.TIMEFRAME_M5 if mt5 else None

N_BARS = 300

# --- Archivos (SIEMPRE en 04_CODIGO) ---
HERE = Path(__file__).resolve().parent
OVERLAY_FILE = HERE / "bot_overlay.txt"  # <-- Streamlabs debe leer ESTE

# --- Alertas ---
SOUND_ENABLED = True
COOLDOWN_LEVEL_SEC = 180  # piso/techo (3 min)

# =========================
# ✅ UTILS
# =========================
def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def pip_size_for(symbol: str) -> float:
    info = mt5.symbol_info(symbol) if mt5 else None
    if info and info.digits is not None:
        d = int(info.digits)
        return 0.01 if d in (2, 3) else 0.0001
    return 0.0001

# =========================
# ✅ BEEPS (SOLO PISO/TECHO AQUÍ)
# BUY/SELL/EXIT ya los maneja overlay.py cuando score>=3
# =========================
try:
    import winsound
except Exception:
    winsound = None

def _beep(freq: int, dur: int) -> None:
    if SOUND_ENABLED and winsound:
        winsound.Beep(freq, dur)

def beep_floor() -> None:
    _beep(1400, 120)
    time.sleep(0.04)
    _beep(1400, 120)

def beep_ceil() -> None:
    _beep(700, 120); time.sleep(0.04)
    _beep(700, 120); time.sleep(0.04)
    _beep(700, 120)

# =========================
# ✅ MT5 INIT + FETCH
# =========================
def mt5_init() -> bool:
    if mt5 is None:
        print(f"[ERROR] No se pudo importar MetaTrader5: {MT5_IMPORT_ERROR}")
        return False
    if not mt5.initialize():
        print("[ERROR] mt5.initialize() falló:", mt5.last_error())
        return False
    info = mt5.symbol_info(SYMBOL)
    if info is None:
        print(f"[ERROR] Símbolo no existe en MT5: {SYMBOL}")
        return False
    if not info.visible:
        mt5.symbol_select(SYMBOL, True)
    return True

def fetch_rates(symbol: str, timeframe, n: int) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df

# =========================
# ✅ MAIN LOOP (ADAPTIVE ONLY)
# =========================
def main() -> None:
    if not mt5_init():
        return

    info = mt5.symbol_info(SYMBOL)
    digits = int(info.digits) if info and info.digits is not None else 5
    pip = pip_size_for(SYMBOL)

    # params tuneados (si existe botrade_tuned_params.json)
    params = load_runtime_params()

    print("✅ BOTRADE LOOP ADAPTIVE v12 INICIADO")
    print(f"⏱ {SYMBOL} {TIMEFRAME_LABEL} | digits={digits} pip={pip}")
    print("📌 Adaptive params:", {k: getattr(params, k) for k in ["LEVEL_TOUCH_PIPS","EXTENSION_PIPS","PB_EXIT","RSI_TURN_DELTA","BIAS_LONG","BIAS_SHORT"]})

    last_bar_time: Optional[pd.Timestamp] = None

    last_sound_at: Dict[str, float] = {
        "FLOOR": 0.0,
        "CEIL": 0.0,
    }

    while True:
        df = fetch_rates(SYMBOL, TF_MT5, N_BARS)
        if df.empty or len(df) < 80:
            time.sleep(1)
            continue

        # vela cerrada = -2
        closed_time = df.iloc[-2]["time"]
        if last_bar_time is not None and closed_time == last_bar_time:
            time.sleep(0.3)
            continue
        last_bar_time = closed_time

        # quita vela viva
        df_closed = df.iloc[:-1].copy()
        cur = df_closed.iloc[-1]
        price = float(cur["close"])

        cfg = SignalConfig(symbol=SYMBOL, digits=digits, news_level=0, pip_res_lookback=params.PIP_RES_LOOKBACK)

        df_ohlc = df_closed[["open", "high", "low", "close"]].copy()
        out = signal_v12(df_ohlc, cfg, params)

        trade_snap = summarize_positions(SYMBOL, digits)
        bot_blocked = (event == EVENT_BLOCK) or ("BLOCK" in str(event).upper())
        mirror_text = compare_bot_vs_trader(event, score, bot_blocked, trade_snap)
        meta["mirror"] = mirror_text


        action = str(out.get("action", "WAIT")).upper()
        event = str(out.get("event", EVENT_WAIT))
        reason = str(out.get("reason", ""))
        score = int(out.get("score", 0))
        meta = out.get("meta", {}) if isinstance(out.get("meta", {}), dict) else {}

        # -------------------------
        # ✅ OVERLAY LIMPIO (B)
        # - overlay.py decide qué mostrar y cuándo sonar (score>=3, BUY/SELL)
        # -------------------------
        # Extrae cosas de meta si existen (si no, se van vacías)
        pb = meta.get("pb", None)
        accel = meta.get("accel", None)
        bias_long = meta.get("bias_long", None)
        bias_short = meta.get("bias_short", None)

        # strength/pips puede venir como "strength" o similar; lo pasamos como pips
        pips_info = ""
        if isinstance(meta, dict):
            pips_info = str(meta.get("strength", "")) or str(meta.get("pips", "")) or ""

        write_overlay(
            {
                "symbol": SYMBOL,
                "tf": TIMEFRAME_LABEL,
                "version": "ADAPTIVE v12",
                "time_str": now_str(),
                "price": price,
                "state": action,
                "event": event,
                "score": score,
                "pips": pips_info,
                "pb": pb,
                "accel": accel,
                "bias_long": bias_long,
                "bias_short": bias_short,
                "reason": f"{reason}",
            },
            file_path=OVERLAY_FILE,
            play_sound=SOUND_ENABLED,  # <-- sonidos BUY/SELL solo cuando score>=3 (en overlay.py)
        )

        # Log consola (esto sí lo dejamos)
        print(f"[{now_str()}] close:{price:.5f} | action:{action} event:{event} | {reason} score:{score}")

        # -------------------------
        # Piso/techo (alerta de nivel, aunque estés en WAIT)
        # -------------------------
        now_ts = time.time()
        if event == EVENT_FLOOR and (now_ts - last_sound_at["FLOOR"] >= COOLDOWN_LEVEL_SEC):
            beep_floor()
            last_sound_at["FLOOR"] = now_ts

        if event == EVENT_CEILING and (now_ts - last_sound_at["CEIL"] >= COOLDOWN_LEVEL_SEC):
            beep_ceil()
            last_sound_at["CEIL"] = now_ts

        time.sleep(0.35)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 BOTRADE detenido por el usuario (CTRL+C).")
    finally:
        if mt5:
            mt5.shutdown()
