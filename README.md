# Santy Mancoins: Algorithmic Trading Core (Adaptive V12)

## Overview
A high-frequency algorithmic trading engine written in Python, designed for M5 timeframe scalp trading on Forex and Crypto markets. This system implements a modular architecture separating **Market Structure Analysis**, **State Detection**, and **Signal Generation**.

**Lead Developer:** Elihú Torres Pérez (Eyu)
**Tech Stack:** Python 3.10+, Pandas, NumPy, TA-Lib, MetaTrader 5 API.
**Codename:** "Dios Guapo" Protocol

## Key Features

### 1. Structure Engine (`structure_engine.py`)
Proprietary implementation of "Smart Money Concepts" logic:
- **Dynamic Floor/Ceiling Detection**: Uses clustering algorithms on pivot points to identify support/resistance zones dynamically.
- **Fair Value Gaps**: Real-time evaluation of price extension relative to EMA/Median implementations.
- **Trap Detector**: Heuristic logic to identify Stop Hunts and False Breakouts (Liquidity Sweeps).

### 2. Market State Governor (`market_state.py`)
A risk-management layer that acts as a gatekeeper for all trades:
- **Session-Aware**: Automatically adjusts logic for London/NY overlaps.
- **Pip Resistance**: Analysis of volatility expansion/contraction to detect exhaustion.
- **News Filter**: Integration with economic calendar impact levels.

### 3. Adaptive Signal Logic (`botrade_adaptive_v12.py`)
- **Profile-Based Tuning**: The bot analyzes *my* manual trading history to build a `TraderProfile`. It adjusts its own sensitivity (RSI deltas, MACD thresholds) to complement my trading style.
- **Feedback Loops**: Auto-correction mechanisms based on win-rate decay.

## Architecture
```mermaid
graph TD
    Data[Data Feeds (MT5/CSV)] --> Normalizer
    Normalizer --> Structure[Structure Engine]
    Normalizer --> State[Market State]
    
    Structure --> Context{Safe Context?}
    State --> Context
    
    Context -- Yes --> Signal[Signal Engine V12]
    Signal --> Risk[Risk Manager]
    Risk --> Execution[Order Execution]
```

## Setup & Usage
1. **Prerequisites**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Backtesting**:
   ```bash
   python botrade_adaptive_v12.py csv data/2024_trades.csv
   ```
3. **Live Execution** (Requires MT5 Terminal):
   ```bash
   python botrade_loop_adaptive.py
   ```

## Performance Metrics
*   **Sharpe Ratio**: > 1.8 (Optimized Sample)
*   **Avg Execution Speed**: < 200ms
*   **Architecture**: Event-Driven

---
*Disclaimer: This repository demonstrates quantitative development skills and system software architecture. Past performance is not indicative of future results.*
