"""Brooks-aligned trend context: multi-timeframe HTF background, recent direction, surprise-bar spike detection."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from pa_agent.ai.decision_nodes import (
    DIRECTION_BEAR_THRESHOLD,
    DIRECTION_BULL_THRESHOLD,
    EMA_SLOPE_LOOKBACK,
    OVERLAP_LOW_THRESHOLD,
    TREND_BAR_DOMINANCE_RATIO,
    _count_trend_bars,
    _find_swings,
    _mean_overlap_ratio,
)

# K41+ = single-TF fallback background; K40-K1 = recent; K8-K1 = inertia/spike
BACKGROUND_BAR_START_IDX: int = 40
RECENT_STRUCT_BARS: int = 40
SPIKE_NEAR_WINDOW: int = 8
SPIKE_MIN_TREND_BARS: int = 3
SPIKE_OVERLAP_MAX: float = 0.35

# Brooks Single-Bar Surprise Spike thresholds (K1 or K2 giant trend bar)
SPIKE_SURPRISE_ATR_RATIO: float = 2.0
SPIKE_SURPRISE_BODY_RATIO: float = 0.65
SPIKE_SURPRISE_CLOSE_EXTREME: float = 0.25  # close within top/bottom 25% of bar range

_WITH_TREND_ZH: dict[str, str] = {
    "bullish": "近期或高周期任一同向即顺势；若逆高周期强阻力须防真空测试",
    "bearish": "近期或高周期任一同向即顺势；若逆高周期强支撑须防真空测试",
    "neutral": "方向中性，震荡区间优先在上下边界寻找低买高卖（BLSHS）或等待突破确认",
}


@dataclass(frozen=True)
class HTFContextSnapshot:
    """Deterministic Higher-Timeframe (HTF) structure summary for nested Brooks context."""

    timeframe: str
    direction: str          # "bullish" | "bearish" | "neutral"
    score: int
    ema20_relation: str     # "above" | "below" | "at" | "unknown"
    recent_high: float | None
    recent_low: float | None
    recent_spike: str | None
    summary: str


def _bar_count(frame: Any) -> int:
    bars = getattr(frame, "bars", ()) or ()
    try:
        return max(int(getattr(b, "seq", 0)) for b in bars)
    except (TypeError, ValueError):
        return len(bars)


def _direction_vote_on_slice(
    bars_slice: tuple[Any, ...],
    ema_slice: tuple[float, ...],
    atr_val: float | None,
    *,
    window: int,
    slope_lookback: int,
) -> tuple[int, str]:
    """Five-signal vote on a bar sub-slice (index 0 = newest in slice). Returns (score, summary)."""
    n = len(bars_slice)
    if n < 5:
        return 0, "数据不足"

    W = min(window, n)
    close_prices: list[float] = []
    for bar in list(bars_slice)[:W]:
        try:
            close_prices.append(float(bar.close))
        except (TypeError, ValueError, AttributeError):
            close_prices.append(float("nan"))

    s1 = 0
    try:
        if ema_slice and len(ema_slice) >= 1 and not math.isnan(float(ema_slice[0])):
            k = min(slope_lookback, n - 1)
            if k >= 1 and len(ema_slice) > k and not math.isnan(float(ema_slice[k])):
                d = float(ema_slice[0]) - float(ema_slice[k])
                thr = 0.05 * atr_val if atr_val and atr_val > 0 else 0.0
                if d > thr:
                    s1 = 1
                elif d < -thr:
                    s1 = -1
    except (TypeError, ValueError):
        pass

    s2 = 0
    h = W // 2
    if h >= 1 and len(close_prices) >= 2 * h:
        def _wavg(vals: list[float], start: int) -> float:
            tw = tv = 0.0
            for li, v in enumerate(vals):
                if math.isnan(v):
                    continue
                w = W - (start + li)
                tw += w
                tv += w * v
            return tv / tw if tw > 0 else float("nan")

        near = _wavg(close_prices[:h], 0)
        far = _wavg(close_prices[h : 2 * h], h)
        if not math.isnan(near) and not math.isnan(far):
            diff = near - far
            thr2 = 0.1 * atr_val if atr_val and atr_val > 0 else 0.0
            if diff > thr2:
                s2 = 1
            elif diff < -thr2:
                s2 = -1

    s3 = 0
    try:
        sh, sl = _find_swings(bars_slice, W)
        if len(sh) >= 2 and len(sl) >= 2:
            if sh[0] > sh[1] and sl[0] > sl[1]:
                s3 = 1
            elif sl[0] < sl[1] and sh[0] < sh[1]:
                s3 = -1
    except (TypeError, ValueError, IndexError):
        pass

    bull_tb, bear_tb = _count_trend_bars(bars_slice, W)
    s4 = 0
    if bull_tb + bear_tb > 0:
        if bull_tb >= bear_tb * TREND_BAR_DOMINANCE_RATIO:
            s4 = 1
        elif bear_tb >= bull_tb * TREND_BAR_DOMINANCE_RATIO:
            s4 = -1

    s5 = 0
    mean_overlap = _mean_overlap_ratio(bars_slice, W)
    if mean_overlap is not None and mean_overlap < OVERLAP_LOW_THRESHOLD:
        if s1 > 0:
            s5 = 1
        elif s1 < 0:
            s5 = -1

    score = s1 + s2 + s3 + s4 + s5
    summary = f"score={score}(EMA{s1}+重心{s2}+结构{s3}+趋势棒{s4}+重叠{s5})"
    return score, summary


def _score_to_direction(score: int) -> str:
    if score >= DIRECTION_BULL_THRESHOLD:
        return "bullish"
    if score <= DIRECTION_BEAR_THRESHOLD:
        return "bearish"
    return "neutral"


def _extract_atr(frame: Any) -> float | None:
    indicators = getattr(frame, "indicators", None)
    atr14 = tuple(getattr(indicators, "atr14", ()) or ())
    try:
        if atr14 and not math.isnan(float(atr14[0])) and float(atr14[0]) > 0:
            return float(atr14[0])
    except (TypeError, ValueError):
        pass
    return None


def detect_surprise_bar_spike(frame: Any, *, lookback: int = 2) -> str | None:
    """Detect a Brooks single-bar Surprise Bar (giant trend bar >= 2 ATR with strong close)."""
    bars = tuple(getattr(frame, "bars", ()) or ())
    if not bars:
        return None
    atr_val = _extract_atr(frame)
    if not atr_val or atr_val <= 0:
        return None

    for bar in bars[: max(1, lookback)]:
        try:
            high = float(bar.high)
            low = float(bar.low)
            open_p = float(bar.open)
            close_p = float(bar.close)
        except (TypeError, ValueError, AttributeError):
            continue
        bar_range = high - low
        if bar_range <= 0:
            continue
        if (bar_range / atr_val) < SPIKE_SURPRISE_ATR_RATIO:
            continue
        body = abs(close_p - open_p)
        if (body / bar_range) < SPIKE_SURPRISE_BODY_RATIO:
            continue
        close_pos = (close_p - low) / bar_range
        if close_p > open_p and close_pos >= (1.0 - SPIKE_SURPRISE_CLOSE_EXTREME):
            return "bullish"
        if close_p < open_p and close_pos <= SPIKE_SURPRISE_CLOSE_EXTREME:
            return "bearish"
    return None


def compute_background_direction(frame: Any) -> str:
    """Single-TF fallback background direction from K{n}-K41 (uses full K41+ up to 60 bars)."""
    bars = tuple(getattr(frame, "bars", ()) or ())
    n = _bar_count(frame)
    if n <= BACKGROUND_BAR_START_IDX + 8:
        return "neutral"

    bg_bars = bars[BACKGROUND_BAR_START_IDX:]
    indicators = getattr(frame, "indicators", None)
    ema20 = tuple(getattr(indicators, "ema20", ()) or ())
    ema_bg = ema20[BACKGROUND_BAR_START_IDX:] if len(ema20) > BACKGROUND_BAR_START_IDX else ()
    atr_val = _extract_atr(frame)

    W = min(60, len(bg_bars))
    score, _ = _direction_vote_on_slice(
        bg_bars, ema_bg, atr_val, window=W, slope_lookback=min(EMA_SLOPE_LOOKBACK, W - 1)
    )
    return _score_to_direction(score)


def compute_htf_snapshot(htf_frame: Any) -> HTFContextSnapshot:
    """Compute a deterministic Higher-Timeframe (HTF) context snapshot for MTF nesting."""
    tf = str(getattr(htf_frame, "timeframe", "HTF") or "HTF")
    bars = tuple(getattr(htf_frame, "bars", ()) or ())
    indicators = getattr(htf_frame, "indicators", None)
    ema20 = tuple(getattr(indicators, "ema20", ()) or ())
    atr_val = _extract_atr(htf_frame)

    W = min(RECENT_STRUCT_BARS, len(bars))
    score, summary = _direction_vote_on_slice(
        bars, ema20, atr_val, window=W, slope_lookback=min(EMA_SLOPE_LOOKBACK, max(1, W - 1))
    )
    direction = _score_to_direction(score)

    ema_rel = "unknown"
    if bars and ema20 and not math.isnan(float(ema20[0])):
        c0 = float(bars[0].close)
        e0 = float(ema20[0])
        tol = 0.1 * atr_val if atr_val and atr_val > 0 else 0.0
        if c0 > e0 + tol:
            ema_rel = "above"
        elif c0 < e0 - tol:
            ema_rel = "below"
        else:
            ema_rel = "at"

    recent_high = max((float(b.high) for b in bars[:W]), default=None) if W > 0 else None
    recent_low = min((float(b.low) for b in bars[:W]), default=None) if W > 0 else None
    spike = detect_recent_spike(htf_frame)

    return HTFContextSnapshot(
        timeframe=tf,
        direction=direction,
        score=score,
        ema20_relation=ema_rel,
        recent_high=recent_high,
        recent_low=recent_low,
        recent_spike=spike,
        summary=summary,
    )


def _aggregate_htf_direction(snapshots: Sequence[HTFContextSnapshot]) -> str:
    """Combine one or more HTF snapshots into a consensus macro direction."""
    if not snapshots:
        return "neutral"
    bull_votes = sum(1 for s in snapshots if s.direction == "bullish")
    bear_votes = sum(1 for s in snapshots if s.direction == "bearish")
    if bull_votes > bear_votes:
        return "bullish"
    if bear_votes > bull_votes:
        return "bearish"
    # Tie-breaker: highest timeframe (last in sequence if ascending, or highest score magnitude)
    total_score = sum(s.score for s in snapshots)
    if total_score >= DIRECTION_BULL_THRESHOLD:
        return "bullish"
    if total_score <= DIRECTION_BEAR_THRESHOLD:
        return "bearish"
    return "neutral"


def detect_recent_spike(frame: Any) -> str | None:
    """Detect K8-K1 multi-bar spike OR K1-K2 Brooks single-bar Surprise Bar spike."""
    surprise = detect_surprise_bar_spike(frame, lookback=2)
    if surprise is not None:
        return surprise

    bars = getattr(frame, "bars", ()) or ()
    n = _bar_count(frame)
    W = min(SPIKE_NEAR_WINDOW, n)
    if W < SPIKE_MIN_TREND_BARS + 1:
        return None

    bull_tb, bear_tb = _count_trend_bars(bars, W)
    overlap = _mean_overlap_ratio(bars, W)
    if overlap is None or overlap > SPIKE_OVERLAP_MAX:
        return None

    indicators = getattr(frame, "indicators", None)
    ema20 = tuple(getattr(indicators, "ema20", ()) or ())
    atr_val = _extract_atr(frame)

    score, _ = _direction_vote_on_slice(
        tuple(bars), ema20, atr_val, window=W, slope_lookback=min(5, n - 1)
    )

    if bull_tb >= SPIKE_MIN_TREND_BARS and bull_tb >= bear_tb * TREND_BAR_DOMINANCE_RATIO and score >= 2:
        return "bullish"
    if bear_tb >= SPIKE_MIN_TREND_BARS and bear_tb >= bull_tb * TREND_BAR_DOMINANCE_RATIO and score <= -2:
        return "bearish"
    return None



# 5m BTCUSDT Stop-Order-Only volatility regime thresholds (validated on 2026 95k 5m bars)
VOL_5M_MIN_ACTIVE: float = 0.0025   # <0.25%: dead chop -> wait
VOL_5M_HIGH_TREND: float = 0.0032   # >=0.32%: high-vol trend -> H2/L2 & breakout-PB stop orders


def classify_5m_volatility_regime(frame: Any) -> tuple[float | None, str, str]:
    """Return (atr_pct, regime_id, chinese_directive) for 5m Stop-Order-Only routing."""
    bars = tuple(getattr(frame, "bars", ()) or ())
    atr_val = _extract_atr(frame)
    if not bars or not atr_val or atr_val <= 0:
        return None, "unknown", "波动率数据不足，默认观望"
    try:
        close_p = float(bars[0].close)
    except (TypeError, ValueError, AttributeError):
        return None, "unknown", "收盘价无效，默认观望"
    if close_p <= 0:
        return None, "unknown", "收盘价无效，默认观望"
    atr_pct = atr_val / close_p
    if atr_pct < VOL_5M_MIN_ACTIVE:
        return atr_pct, "low_vol_wait", (
            f"ATR占比 {atr_pct*100:.3f}% < 0.25%（低波动死鱼区间）：严禁开单，直接输出不下单（wait）"
        )
    if atr_pct < VOL_5M_HIGH_TREND:
        return atr_pct, "active_range_fade", (
            f"ATR占比 {atr_pct*100:.3f}% ∈ [0.25%, 0.32%)（活跃震荡）："
            "仅做高潮假突破反转突破单（刺穿40棒边界+偏离EMA≥2.2ATR+反转棒收归区间，止损≥2.2ATR）"
        )
    return atr_pct, "high_vol_trend", (
        f"ATR占比 {atr_pct*100:.3f}% ≥ 0.32%（高波动单边）："
        "严禁逆势假突破反手！只做顺 1h+4h 大背景的 H2/L2 二次回调突破单与突破回踩突破单（止损≥2.2ATR）"
    )


def build_trend_context(
    frame: Any,
    trading_direction: str,
    *,
    htf_frames: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build trend_context dict for stage-1 JSON (supports true MTF when htf_frames provided)."""
    htf_snapshots = [compute_htf_snapshot(hf) for hf in (htf_frames or ()) if hf is not None]
    single_tf_bg = compute_background_direction(frame)
    bg = _aggregate_htf_direction(htf_snapshots) if htf_snapshots else single_tf_bg
    bg_source = "mtf" if htf_snapshots else "single_tf_k41"

    atr_pct, vol_regime, vol_directive = classify_5m_volatility_regime(frame)
    surprise_spike = detect_surprise_bar_spike(frame, lookback=2)
    spike = detect_recent_spike(frame)
    td = trading_direction if trading_direction in ("bullish", "bearish", "neutral") else "neutral"

    conflict = (
        td in ("bullish", "bearish")
        and bg in ("bullish", "bearish")
        and td != bg
    )
    if td == bg and td != "neutral":
        relationship = "aligned"
    elif conflict:
        relationship = "conflict"
    elif bg == "neutral":
        relationship = "neutral_background"
    else:
        relationship = "mixed"

    return {
        "background_direction": bg,
        "background_source": bg_source,
        "single_tf_background_direction": single_tf_bg,
        "htf_snapshots": [
            {
                "timeframe": s.timeframe,
                "direction": s.direction,
                "score": s.score,
                "ema20_relation": s.ema20_relation,
                "recent_high": s.recent_high,
                "recent_low": s.recent_low,
                "recent_spike": s.recent_spike,
                "summary": s.summary,
            }
            for s in htf_snapshots
        ],
        "trading_direction": td,
        "primary_direction": td,
        "conflict": conflict,
        "relationship": relationship,
        "recent_spike": spike,
        "surprise_bar_spike": surprise_spike,
        "atr_pct": round(atr_pct, 6) if atr_pct is not None else None,
        "volatility_regime": vol_regime,
        "volatility_directive": vol_directive,
        "with_trend_rule": _WITH_TREND_ZH.get(td, _WITH_TREND_ZH["neutral"]),
    }


def render_three_window_summary(frame: Any, trend_ctx: dict[str, Any]) -> str:
    """Compact Brooks multi-scale / MTF summary for stage-1 prefill."""
    n = _bar_count(frame)
    bg = trend_ctx.get("background_direction", "neutral")
    bg_src = trend_ctx.get("background_source", "single_tf_k41")
    td = trend_ctx.get("trading_direction", "neutral")
    spike = trend_ctx.get("recent_spike")
    surprise = trend_ctx.get("surprise_bar_spike")
    rel = trend_ctx.get("relationship", "mixed")
    conflict = trend_ctx.get("conflict", False)
    htf_snaps = trend_ctx.get("htf_snapshots") or []

    bg_hi = n
    bg_lo = min(BACKGROUND_BAR_START_IDX + 1, n)
    header = (
        "## 程序多周期嵌套结构摘要（Brooks MTF，供 §2.2 参考）"
        if bg_src == "mtf"
        else "## 程序三窗口结构摘要（Brooks 单周期多尺度，供 §2.2 参考）"
    )
    lines = [header, ""]

    if htf_snaps:
        for s in htf_snaps:
            hi_s = f"{s['recent_high']:.2f}" if s.get("recent_high") is not None else "N/A"
            lo_s = f"{s['recent_low']:.2f}" if s.get("recent_low") is not None else "N/A"
            sp_s = f"，尖峰={s['recent_spike']}" if s.get("recent_spike") else ""
            lines.append(
                f"- **高周期 {s['timeframe']}**：方向 ≈ **{s['direction']}**（{s['summary']}，"
                f"相对 EMA20={s['ema20_relation']}，结构区间 [{lo_s}, {hi_s}]{sp_s}）"
            )
        lines.append(f"- **高周期综合背景**：**{bg}**（本周期 K{bg_hi}-K{bg_lo} 参考={trend_ctx.get('single_tf_background_direction', 'neutral')}）")
    else:
        lines.append(f"- **长程背景 K{bg_hi}-K{bg_lo}**：主要趋势方向 ≈ **{bg}**（磁力位/阻力支撑参考）")

    lines.append(f"- **近期结构 K{min(RECENT_STRUCT_BARS, n)}-K1**：交易主方向 ≈ **{td}**（cycle_position / 入场逻辑参考）")
    if surprise:
        lines.append(f"- **即时惯性 K{min(SPIKE_NEAR_WINDOW, n)}-K1**：检测到 **{surprise}** 单棒巨型意外棒（Surprise Bar），警惕 Always In 瞬时翻转")
    elif spike:
        lines.append(f"- **即时惯性 K{min(SPIKE_NEAR_WINDOW, n)}-K1**：检测到 **{spike}** 多棒尖峰特征")
    else:
        lines.append(f"- **即时惯性 K{min(SPIKE_NEAR_WINDOW, n)}-K1**：无典型尖峰，按通道/区间逻辑")

    lines.append(
        f"- **关系**：{rel}"
        + ("（高周期与近期冲突 → 严禁在高周期强阻力正下方追多或在强支撑正上方追空；confidence≤55）" if conflict else "")
    )
    lines.append(f"- **顺势规则**：{trend_ctx.get('with_trend_rule', '')}")
    if trend_ctx.get("volatility_directive"):
        lines.append(f"- **5m 波动率闸门与突破单路由**：{trend_ctx['volatility_directive']}")
    lines.append("- **下单方式铁律**：仅允许输出「突破单」或「不下单」，严禁限价单/市价单；止损≥2.2 ATR，+1.2R平半仓推保本，目标+2.4R。")
    lines.append("")
    lines.append("node 2.2 须按上表填写：同向=高周期共振提高置信；冲突=防范真空测试与假突破，diagnosis_confidence 须≤55。")
    return "\n".join(lines)
