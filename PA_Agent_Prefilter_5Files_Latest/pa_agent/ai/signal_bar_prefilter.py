"""Millisecond deterministic 5m Signal-Bar Pre-Filter (Code Pre-Screen -> LLM Final Review).

Filters out ~98%+ of low-volatility / non-signal-bar / blacklisted 5m bars in <2ms so the
expensive reasoning LLM is ONLY invoked on high-probability Al Brooks Signal-Bar Stop-Order
candidates validated across 2024-2026 BTCUSDT 5m replay (305,852 bars):
  - Whitelisted setups: ii_inside_bar, breakout_pullback, h2l2_mtf, failed_bo_fade
  - Blacklisted on 5m: H1/L1 first pullback, Wedge 3-push, Double Top/Bottom MTR
  - Strict Signal-Bar Stop-Order-Only (no limit orders, no market orders).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from pa_agent.ai.trend_context import (
    VOL_5M_HIGH_TREND,
    VOL_5M_MIN_ACTIVE,
    build_trend_context,
    _direction_vote_on_slice,
    _score_to_direction,
    EMA_SLOPE_LOOKBACK,
)

MIN_STOP_ATR: float = 2.2
BE_PARTIAL_R: float = 1.2
TARGET_R: float = 2.4


@dataclass(frozen=True)
class PrefilterResult:
    """Output of the deterministic 5m Signal-Bar pre-filter."""

    should_call_llm: bool
    skip_reason: str | None
    volatility_regime: str
    atr_pct: float | None
    candidate_setup: str | None = None
    candidate_direction: str | None = None   # "做多" | "做空"
    signal_bar_seq: int | None = None        # always 1 (K1 newest closed bar)
    stop_trigger_price: float | None = None  # signal_bar high + tick / low - tick
    min_stop_price: float | None = None      # structural stop >= 2.2 ATR
    partial_be_price: float | None = None    # +1.2R partial 50% & move stop to BE
    target_price: float | None = None        # +2.4R structural target
    htf_summary: str = ""


def _infer_tick(frame: Any) -> float:
    try:
        from pa_agent.util.price_tick import infer_price_tick_from_frame
        t = infer_price_tick_from_frame(frame)
        if t and t > 0:
            return float(t)
    except Exception:
        pass
    return 0.1


def evaluate_5m_signal_bar_prefilter(
    frame_5m: Any,
    *,
    htf_frames: Sequence[Any] | None = None,
    min_atr_pct: float = VOL_5M_MIN_ACTIVE,
) -> PrefilterResult:
    """Run millisecond 5m Signal-Bar Stop-Order pre-filter before waking the LLM."""
    bars = tuple(getattr(frame_5m, "bars", ()) or ())
    indicators = getattr(frame_5m, "indicators", None)
    ema20 = tuple(getattr(indicators, "ema20", ()) or ())
    atr14 = tuple(getattr(indicators, "atr14", ()) or ())

    if len(bars) < 45 or not ema20 or not atr14:
        return PrefilterResult(False, "K线或指标数据不足（需≥45根）", "unknown", None)

    atr = float(atr14[0])
    ema = float(ema20[0])
    b0 = bars[0]  # K1 (newest closed)
    if math.isnan(atr) or math.isnan(ema) or atr <= 0 or b0.close <= 0:
        return PrefilterResult(False, "ATR/EMA 指标无效", "unknown", None)

    sc, _ = _direction_vote_on_slice(
        bars[:40], ema20[:40], atr, window=40, slope_lookback=EMA_SLOPE_LOOKBACK
    )
    rec_dir = _score_to_direction(sc)
    tctx = build_trend_context(frame_5m, rec_dir, htf_frames=htf_frames)
    atr_pct = atr / float(b0.close)
    vol_regime = str(tctx.get("volatility_regime") or "unknown")
    htf_snaps = tctx.get("htf_snapshots") or []
    htf_map = {str(s["timeframe"]).lower(): str(s["direction"]) for s in htf_snaps}
    dir_1h = htf_map.get("1h", str(tctx.get("background_direction") or "neutral"))
    dir_4h = htf_map.get("4h", str(tctx.get("background_direction") or "neutral"))
    htf_summary = f"1h={dir_1h}, 4h={dir_4h}, bg={tctx.get('background_direction')}"

    # Gate 1: Volatility floor
    if atr_pct < min_atr_pct:
        return PrefilterResult(
            False,
            f"5m 低波动死鱼区（ATR占比 {atr_pct*100:.3f}% < {min_atr_pct*100:.2f}%），短路跳过 LLM",
            vol_regime,
            round(atr_pct, 6),
            htf_summary=htf_summary,
        )

    rng = float(b0.high) - float(b0.low)
    if rng <= 0:
        return PrefilterResult(False, "K1 无振幅", vol_regime, round(atr_pct, 6), htf_summary=htf_summary)

    body_r = abs(float(b0.close) - float(b0.open)) / rng
    cpos = (float(b0.close) - float(b0.low)) / rng
    bside = 1 if b0.close > b0.open else (-1 if b0.close < b0.open else 0)
    rng_atr = rng / atr
    tick = _infer_tick(frame_5m)

    strong_bull = bside == 1 and body_r >= 0.50 and cpos >= 0.72 and 0.5 <= rng_atr <= 2.4
    strong_bear = bside == -1 and body_r >= 0.50 and cpos <= 0.28 and 0.5 <= rng_atr <= 2.4

    # Check ii double inside bar (K1 inside K2 inside K3)
    b1, b2 = bars[1], bars[2]
    is_ii = (
        float(b0.high) <= float(b1.high) and float(b0.low) >= float(b1.low)
        and float(b1.high) <= float(b2.high) and float(b1.low) >= float(b2.low)
    )

    cand_setup: str | None = None
    cand_side = 0
    trig = 0.0
    sl = 0.0

    # Whitelisted Setup 1: ii Double Inside Bar (aligned with 1h+4h)
    if is_ii:
        if dir_1h == "bullish" and dir_4h == "bullish" and float(b0.close) > ema:
            trig = float(b0.high) + tick
            risk = max(trig - (float(b2.low) - 0.3 * atr), MIN_STOP_ATR * atr)
            cand_setup, cand_side, sl = "ii_inside_bar", 1, trig - risk
        elif dir_1h == "bearish" and dir_4h == "bearish" and float(b0.close) < ema:
            trig = float(b0.low) - tick
            risk = max((float(b2.high) + 0.3 * atr) - trig, MIN_STOP_ATR * atr)
            cand_setup, cand_side, sl = "ii_inside_bar", -1, trig + risk

    # Tier 2: Active Range [0.25%, 0.32%) -> Failed-Breakout Reversal Signal Bar
    if cand_side == 0 and atr_pct < VOL_5M_HIGH_TREND:
        prior = bars[2:42]
        r_hi = max(float(x.high) for x in prior)
        r_lo = min(float(x.low) for x in prior)
        if (r_hi - r_lo) >= 4.5 * atr:
            hi_2 = max(float(b0.high), float(b1.high))
            lo_2 = min(float(b0.low), float(b1.low))
            if hi_2 > r_hi + 0.2 * atr and (hi_2 - ema) >= 2.2 * atr and strong_bear and float(b0.close) <= r_hi + 0.1 * atr and dir_4h != "bullish":
                trig = float(b0.low) - tick
                risk = max((hi_2 + 0.3 * atr) - trig, MIN_STOP_ATR * atr)
                cand_setup, cand_side, sl = "failed_bo_fade", -1, trig + risk
            elif lo_2 < r_lo - 0.2 * atr and (ema - lo_2) >= 2.2 * atr and strong_bull and float(b0.close) >= r_lo - 0.1 * atr and dir_4h != "bearish":
                trig = float(b0.high) + tick
                risk = max(trig - (lo_2 - 0.3 * atr), MIN_STOP_ATR * atr)
                cand_setup, cand_side, sl = "failed_bo_fade", 1, trig - risk

    # Tier 3: High Volatility Trend (>= 0.32%) -> H2/L2 MTF & Breakout Pullback
    if cand_side == 0 and atr_pct >= VOL_5M_HIGH_TREND:
        ema_slope = (ema - float(ema20[12])) / atr if len(ema20) > 12 and not math.isnan(float(ema20[12])) else 0.0
        prev_win = bars[1:9]
        bear_c = sum(1 for x in prev_win if float(x.close) < float(x.open))
        bull_c = sum(1 for x in prev_win if float(x.close) > float(x.open))

        if dir_1h == "bullish" and dir_4h == "bullish" and ema_slope > 0.25 and bear_c >= 3 and min(float(x.low) for x in bars[:4]) <= ema + 0.2 * atr and strong_bull:
            trig = float(b0.high) + tick
            risk = max(trig - (min(float(x.low) for x in bars[:7]) - 0.3 * atr), MIN_STOP_ATR * atr)
            cand_setup, cand_side, sl = "h2l2_mtf", 1, trig - risk
        elif dir_1h == "bearish" and dir_4h == "bearish" and ema_slope < -0.25 and bull_c >= 3 and max(float(x.high) for x in bars[:4]) >= ema - 0.2 * atr and strong_bear:
            trig = float(b0.low) - tick
            risk = max((max(float(x.high) for x in bars[:7]) + 0.3 * atr) - trig, MIN_STOP_ATR * atr)
            cand_setup, cand_side, sl = "h2l2_mtf", -1, trig + risk

        if cand_side == 0:
            prior20 = bars[4:24]
            r_hi = max(float(x.high) for x in prior20)
            r_lo = min(float(x.low) for x in prior20)
            rec4 = bars[1:5]
            if dir_1h == "bullish" and dir_4h != "bearish" and any(float(x.close) > r_hi for x in rec4) and float(b0.low) <= r_hi + 0.4 * atr and strong_bull:
                trig = float(b0.high) + tick
                risk = max(trig - (min(float(b0.low), float(b1.low)) - 0.3 * atr), MIN_STOP_ATR * atr)
                cand_setup, cand_side, sl = "breakout_pullback", 1, trig - risk
            elif dir_1h == "bearish" and dir_4h != "bullish" and any(float(x.close) < r_lo for x in rec4) and float(b0.high) >= r_lo - 0.4 * atr and strong_bear:
                trig = float(b0.low) - tick
                risk = max((max(float(b0.high), float(b1.high)) + 0.3 * atr) - trig, MIN_STOP_ATR * atr)
                cand_setup, cand_side, sl = "breakout_pullback", -1, trig + risk

    if cand_side == 0:
        return PrefilterResult(
            False,
            f"未触发白名单强信号K（当前波动档位={vol_regime}，K1 body={body_r:.2f}, cpos={cpos:.2f}），短路跳过 LLM",
            vol_regime,
            round(atr_pct, 6),
            htf_summary=htf_summary,
        )

    risk_d = abs(trig - sl)
    be_px = trig + cand_side * BE_PARTIAL_R * risk_d
    tp_px = trig + cand_side * TARGET_R * risk_d
    return PrefilterResult(
        should_call_llm=True,
        skip_reason=None,
        volatility_regime=vol_regime,
        atr_pct=round(atr_pct, 6),
        candidate_setup=cand_setup,
        candidate_direction="做多" if cand_side == 1 else "做空",
        signal_bar_seq=1,
        stop_trigger_price=round(trig, 2),
        min_stop_price=round(sl, 2),
        partial_be_price=round(be_px, 2),
        target_price=round(tp_px, 2),
        htf_summary=htf_summary,
    )
