#!/usr/bin/env python3
"""2026 Full-Year BTCUSDT 5m Stop-Order-Only Volatility-Regime Router Backtest.

Implements the exact 3-tier 5m Stop-Order-Only rules wired into PA_Agent:
  - ATR/close < 0.25%: low_vol_wait (no trades)
  - 0.25% <= ATR/close < 0.32%: active_range_fade (Failed-Breakout Reversal Stop Entry)
  - ATR/close >= 0.32%: high_vol_trend (1h+4h aligned H2/L2 & Breakout-Pullback Stop Entry)
  - Stop >= 2.2 ATR, +1.2R partial (50%) + breakeven trail, +2.4R target, 1-bar stop expiry.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.backtest_5m_2026_btc import (
    H2_SPLIT_MS,
    INITIAL_EQUITY,
    RISK_PCT,
    align_htf_to_5m,
    load_bars_asc,
    precompute_htf_dir,
    precompute_indicators,
)

TICK = 0.1
ATR_MIN_ACTIVE = 0.0025
ATR_HIGH_TREND = 0.0032
MIN_STOP_ATR = 2.2
TP_RR = 2.4


def run_combined_stop_router(rt_cost: float = 0.0010) -> dict:
    bars = load_bars_asc("5m")
    b1h, b4h = load_bars_asc("1h"), load_bars_asc("4h")
    e5, a5 = precompute_indicators(bars)
    e1h, a1h = precompute_indicators(b1h)
    e4h, a4h = precompute_indicators(b4h)
    dir_1h = align_htf_to_5m(bars, precompute_htf_dir(b1h, e1h, a1h))
    dir_4h = align_htf_to_5m(bars, precompute_htf_dir(b4h, e4h, a4h))

    eq = peak = INITIAL_EQUITY
    max_dd = 0.0
    trades = []
    pos = None  # [side, entry, sl, tp, risk, eidx, ets, pdone, real_r, rem_w, setup]

    for i in range(120, len(bars) - 1):
        b = bars[i]
        atr, ema = a5[i], e5[i]
        if math.isnan(atr) or math.isnan(ema) or atr <= 0:
            continue

        if pos is not None:
            side, entry, sl, tp, risk, eidx, ets, pdone, real_r, rem_w, stp = pos
            hit_sl = (b.low <= sl) if side == 1 else (b.high >= sl)
            hit_tp = (b.high >= tp) if side == 1 else (b.low <= tp)
            if not hit_sl and not pdone:
                fav = (b.high - entry) if side == 1 else (entry - b.low)
                if fav >= 1.2 * risk:
                    pos[8] += 0.5 * (1.2 - (entry * rt_cost) / risk)
                    pos[9] = 0.5
                    pos[7] = True
                    pos[2] = entry + side * (0.1 * risk)
                    sl = pos[2]
            if hit_sl or hit_tp or (i - eidx) >= 60:
                ex = sl if hit_sl else (tp if hit_tp else b.close)
                net_r = (((ex - entry) * side) - entry * rt_cost) / risk
                tot_r = pos[8] + pos[9] * net_r
                eq += eq * RISK_PCT * tot_r
                peak = max(peak, eq)
                max_dd = max(max_dd, (peak - eq) / peak)
                trades.append((ets, tot_r, stp))
                pos = None
            continue

        atr_pct = atr / b.close
        if atr_pct < ATR_MIN_ACTIVE:
            continue

        rng = b.high - b.low
        if rng <= 0:
            continue
        body_r = abs(b.close - b.open) / rng
        cpos = (b.close - b.low) / rng
        bside = 1 if b.close > b.open else (-1 if b.close < b.open else 0)
        nxt = bars[i + 1]

        cand_side = 0
        entry = sl = 0.0
        setup_name = ""

        # Tier 2: Active Range (0.25% <= ATR < 0.32%) -> Failed-Breakout Reversal Stop Entry
        if atr_pct < ATR_HIGH_TREND:
            prior = bars[i - 42 : i - 2]
            r_hi = max(x.high for x in prior)
            r_lo = min(x.low for x in prior)
            if (r_hi - r_lo) >= 4.5 * atr:
                swept_hi = max(b.high, bars[i - 1].high) > r_hi + 0.2 * atr
                if swept_hi and (max(b.high, bars[i - 1].high) - ema) >= 2.2 * atr and bside == -1 and body_r >= 0.5 and cpos <= 0.30 and b.close <= r_hi + 0.1 * atr and dir_4h[i] != "bullish":
                    trig = b.low - TICK
                    if nxt.low <= trig:
                        entry = min(nxt.open, trig)
                        risk = max((max(b.high, bars[i - 1].high) + 0.3 * atr) - entry, MIN_STOP_ATR * atr)
                        cand_side, sl, setup_name = -1, entry + risk, "failed_bo_stop"
                swept_lo = min(b.low, bars[i - 1].low) < r_lo - 0.2 * atr
                if cand_side == 0 and swept_lo and (ema - min(b.low, bars[i - 1].low)) >= 2.2 * atr and bside == 1 and body_r >= 0.5 and cpos >= 0.70 and b.close >= r_lo - 0.1 * atr and dir_4h[i] != "bearish":
                    trig = b.high + TICK
                    if nxt.high >= trig:
                        entry = max(nxt.open, trig)
                        risk = max(entry - (min(b.low, bars[i - 1].low) - 0.3 * atr), MIN_STOP_ATR * atr)
                        cand_side, sl, setup_name = 1, entry - risk, "failed_bo_stop"

        # Tier 3: High Volatility Trend (ATR >= 0.32%) -> 1h+4h Aligned H2/L2 or Breakout-PB Stop Entry
        else:
            ema_slope = (ema - e5[i - 12]) / atr if not math.isnan(e5[i - 12]) else 0.0
            prev_win = bars[i - 8 : i]
            bear_cnt = sum(1 for x in prev_win if x.close < x.open)
            bull_cnt = sum(1 for x in prev_win if x.close > x.open)
            if dir_1h[i] == "bullish" and dir_4h[i] == "bullish" and ema_slope > 0.25 and bear_cnt >= 3 and min(x.low for x in bars[i - 3 : i + 1]) <= ema + 0.2 * atr and bside == 1 and body_r >= 0.55 and cpos >= 0.75:
                trig = b.high + TICK
                if nxt.high >= trig:
                    entry = max(nxt.open, trig)
                    risk = max(entry - (min(x.low for x in bars[i - 6 : i + 1]) - 0.3 * atr), MIN_STOP_ATR * atr)
                    cand_side, sl, setup_name = 1, entry - risk, "h2l2_mtf_stop"
            elif dir_1h[i] == "bearish" and dir_4h[i] == "bearish" and ema_slope < -0.25 and bull_cnt >= 3 and max(x.high for x in bars[i - 3 : i + 1]) >= ema - 0.2 * atr and bside == -1 and body_r >= 0.55 and cpos <= 0.25:
                trig = b.low - TICK
                if nxt.low <= trig:
                    entry = min(nxt.open, trig)
                    risk = max((max(x.high for x in bars[i - 6 : i + 1]) + 0.3 * atr) - entry, MIN_STOP_ATR * atr)
                    cand_side, sl, setup_name = -1, entry + risk, "h2l2_mtf_stop"

            if cand_side == 0:
                prior20 = bars[i - 24 : i - 4]
                r_hi = max(x.high for x in prior20)
                r_lo = min(x.low for x in prior20)
                recent4 = bars[i - 4 : i]
                if dir_1h[i] == "bullish" and dir_4h[i] != "bearish" and any(x.close > r_hi for x in recent4) and b.low <= r_hi + 0.4 * atr and bside == 1 and body_r >= 0.5 and cpos >= 0.72:
                    trig = b.high + TICK
                    if nxt.high >= trig:
                        entry = max(nxt.open, trig)
                        risk = max(entry - (min(b.low, bars[i - 1].low) - 0.3 * atr), MIN_STOP_ATR * atr)
                        cand_side, sl, setup_name = 1, entry - risk, "breakout_pb_stop"
                elif dir_1h[i] == "bearish" and dir_4h[i] != "bullish" and any(x.close < r_lo for x in recent4) and b.high >= r_lo - 0.4 * atr and bside == -1 and body_r >= 0.5 and cpos <= 0.28:
                    trig = b.low - TICK
                    if nxt.low <= trig:
                        entry = min(nxt.open, trig)
                        risk = max((max(b.high, bars[i - 1].high) + 0.3 * atr) - entry, MIN_STOP_ATR * atr)
                        cand_side, sl, setup_name = -1, entry + risk, "breakout_pb_stop"

        if cand_side != 0:
            risk_d = abs(entry - sl)
            tp = entry + cand_side * TP_RR * risk_d
            pos = [cand_side, entry, sl, tp, risk_d, i + 1, nxt.ts_open, False, 0.0, 1.0, setup_name]

    def st(sub):
        if not sub:
            return 0, 0.0, 0.0, 0.0
        w = [r for _, r, _ in sub if r > 0]
        l = [r for _, r, _ in sub if r <= 0]
        pf = sum(w) / abs(sum(l)) if l else 9.99
        return len(sub), len(w) / len(sub) * 100, pf, sum(r for _, r, _ in sub) / len(sub)

    tn, twr, tpf, tev = st(trades)
    h1n, _, h1pf, _ = st([x for x in trades if x[0] < H2_SPLIT_MS])
    h2n, _, h2pf, _ = st([x for x in trades if x[0] >= H2_SPLIT_MS])
    return {
        "cost": rt_cost, "n": tn, "wr": twr, "pf": tpf, "ev": tev,
        "net": (eq - INITIAL_EQUITY) / INITIAL_EQUITY * 100, "dd": max_dd * 100,
        "h1": f"{h1n}笔 PF={h1pf:.2f}", "h2": f"{h2n}笔 PF={h2pf:.2f}",
    }


if __name__ == "__main__":
    for c in (0.0008, 0.0010):
        r = run_combined_stop_router(c)
        print(
            f"[5m 3-Tier Stop-Only Router | Taker {c*100:.2f}% RT] "
            f"N={r['n']} WR={r['wr']:.1f}% PF={r['pf']:.2f} EV={r['ev']:+.3f}R "
            f"Net={r['net']:+.2f}% MaxDD={r['dd']:.1f}% | H1({r['h1']}) | H2({r['h2']})"
        )
