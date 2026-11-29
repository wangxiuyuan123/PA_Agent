from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pa_agent.ai.brooks_cycle_engine import (
    BrooksMTFContext,
    ENGINE_VERSION,
    EXEC_MODE_H2L2_PURE,
    OHLCVBar,
    PLAYBOOK_WAIT,
    TF_DURATION_MS,
    TimeframeCycleSnapshot,
    compute_atr_series,
    compute_ema_series,
    normalize_bars_chronological,
    synthesize_mtf_context,
)

# V9.0-FROZEN 锁定生产参数（严格匹配 Dev 2025 PF=1.15/1.10 & OOS 2026 PF=1.16/1.11）
DEFAULT_MIN_5M_ATR_PCT = 0.0020  # 0.20% 最低活跃波动底座
DEFAULT_MIN_STOP_PCT = 0.0052  # 0.52% 最小真实结构止损
DEFAULT_MAX_STOP_PCT = 0.0115  # 1.15% 最大结构止损
DEFAULT_COOLDOWN_BARS = 12  # 同向 12 根 5m（60 分钟）冷却
H2L2_STOP_LOOKBACK_BARS = 10  # 局部波段结构止损回看棒数
H2L2_STOP_ATR_BUFFER = 0.20  # 结构极点外缓冲 ATR 倍数


@dataclass
class PrefilterCandidate:
    passed: bool
    setup_type: str  # h2l2_mtf | none
    direction: str  # long | short | none
    entry_stop_price: float = 0.0  # 纯信号 K 突破单触发价
    initial_stop_price: float = 0.0  # 局部波段结构止损价
    playbook: str = PLAYBOOK_WAIT
    reason: str = ""
    veto_reasons: List[str] = field(default_factory=list)
    mtf_context: Optional[BrooksMTFContext] = None
    stop_distance_pct: float = 0.0
    estimated_fee_r_8bps: float = 0.0
    execution_mode: str = EXEC_MODE_H2L2_PURE
    engine_version: str = ENGINE_VERSION


def _is_crisp_bull_signal_bar(bar: OHLCVBar, atr: float) -> bool:
    if bar.range < 0.50 * atr or bar.range > 2.25 * atr:
        return False
    return bar.is_bull and bar.body_ratio >= 0.42 and bar.close_pos >= 0.65


def _is_crisp_bear_signal_bar(bar: OHLCVBar, atr: float) -> bool:
    if bar.range < 0.50 * atr or bar.range > 2.25 * atr:
        return False
    return bar.is_bear and bar.body_ratio >= 0.42 and bar.close_pos <= 0.35


def _max_consecutive_wrong_side_ema(
    bars: Sequence[OHLCVBar],
    ema20: Sequence[float],
    side: str,
) -> int:
    max_run = 0
    cur_run = 0
    for b, e in zip(bars, ema20):
        wrong = (b.close < e) if side == "long" else (b.close > e)
        if wrong:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def _detect_true_h2_l2_signal(
    bars: Sequence[OHLCVBar],
    ema20: Sequence[float],
    atr14: Sequence[float],
    side: str,
) -> bool:
    """
    V9.0-FROZEN 核心形态 `h2l2_mtf`（严格两腿回调 + HL/LH 波段保护 + 5m EMA20 夺回）：
    1) 近 18 棒先创顺势波段极点，极点后完成 >= 2 段清晰回调微推（low<prev_low 且 close<prev_close）；
    2) 保持 HL / LH 波段结构（不得跌破/突破前序波段起点）；
    3) 回调段连续收盘位于 5m EMA20 逆侧不得 >= 3 棒（防接 5m 反转飞刀）；
    4) 回调触及 5m EMA20 ±0.75 ATR 支撑/阻力带；
    5) K1 为饱满顺势信号棒，收盘重新夺回 5m EMA20 顺侧并越过 K2 中轴。
    """
    if len(bars) < 26:
        return False
    k1, k2 = bars[-1], bars[-2]
    a1 = max(atr14[-1], 1e-12)
    e1 = ema20[-1]
    win = bars[-18:]
    prior_base = bars[-26:-12]

    if side == "long":
        if not _is_crisp_bull_signal_bar(k1, a1):
            return False
        if k1.close <= e1 or k1.close <= (k2.high + k2.low) * 0.5:
            return False
        if (k1.close - e1) > 1.45 * a1 or (e1 - k1.low) > 1.35 * a1:
            return False

        hi_idx = max(range(len(win) - 3), key=lambda i: win[i].high)
        pb_slice = win[hi_idx:]
        if len(pb_slice) < 5:
            return False

        pb_low = min(b.low for b in pb_slice)
        prior_low = min(b.low for b in prior_base)
        if pb_low <= prior_low:
            return False

        pb_ema = ema20[-len(pb_slice):]
        if _max_consecutive_wrong_side_ema(pb_slice[:-1], pb_ema[:-1], "long") >= 3:
            return False

        touched_ema = any(b.low <= e + 0.75 * a1 for b, e in zip(pb_slice, pb_ema))
        if not touched_ema:
            return False

        down_legs = 0
        in_down = False
        for i in range(1, len(pb_slice) - 1):
            is_down_bar = (
                pb_slice[i].low < pb_slice[i - 1].low
                and pb_slice[i].close < pb_slice[i - 1].close
            )
            is_up_pause = pb_slice[i].high > pb_slice[i - 1].high and pb_slice[i].is_bull
            if is_down_bar and not in_down:
                down_legs += 1
                in_down = True
            elif is_up_pause:
                in_down = False
        return down_legs >= 2

    else:
        if not _is_crisp_bear_signal_bar(k1, a1):
            return False
        if k1.close >= e1 or k1.close >= (k2.high + k2.low) * 0.5:
            return False
        if (e1 - k1.close) > 1.45 * a1 or (k1.high - e1) > 1.35 * a1:
            return False

        lo_idx = min(range(len(win) - 3), key=lambda i: win[i].low)
        pb_slice = win[lo_idx:]
        if len(pb_slice) < 5:
            return False

        pb_high = max(b.high for b in pb_slice)
        prior_high = max(b.high for b in prior_base)
        if pb_high >= prior_high:
            return False

        pb_ema = ema20[-len(pb_slice):]
        if _max_consecutive_wrong_side_ema(pb_slice[:-1], pb_ema[:-1], "short") >= 3:
            return False

        touched_ema = any(b.high >= e - 0.75 * a1 for b, e in zip(pb_slice, pb_ema))
        if not touched_ema:
            return False

        up_legs = 0
        in_up = False
        for i in range(1, len(pb_slice) - 1):
            is_up_bar = (
                pb_slice[i].high > pb_slice[i - 1].high
                and pb_slice[i].close > pb_slice[i - 1].close
            )
            is_dn_pause = pb_slice[i].low < pb_slice[i - 1].low and pb_slice[i].is_bear
            if is_up_bar and not in_up:
                up_legs += 1
                in_up = True
            elif is_dn_pause:
                in_up = False
        return up_legs >= 2


def _compute_structural_stop_and_validate(
    bars: Sequence[OHLCVBar],
    atr: float,
    side: str,
    entry_stop: float,
    tick_size: float,
    min_stop_pct: float,
    max_stop_pct: float,
) -> Tuple[bool, float, float, str]:
    win = bars[-min(H2L2_STOP_LOOKBACK_BARS, len(bars)):]

    if side == "long":
        struct_extreme = min(b.low for b in win)
        init_stop = struct_extreme - max(H2L2_STOP_ATR_BUFFER * atr, tick_size)
        stop_dist = entry_stop - init_stop
    else:
        struct_extreme = max(b.high for b in win)
        init_stop = struct_extreme + max(H2L2_STOP_ATR_BUFFER * atr, tick_size)
        stop_dist = init_stop - entry_stop

    if stop_dist <= 0 or entry_stop <= 0:
        return False, 0.0, 0.0, "非法止损方向"

    stop_pct = stop_dist / entry_stop
    if stop_pct < min_stop_pct:
        return (
            False,
            init_stop,
            stop_pct,
            f"结构止损过窄({stop_pct:.3%} < {min_stop_pct:.2%})，费率磨损超红线，放弃该单",
        )
    if stop_pct > max_stop_pct:
        return (
            False,
            init_stop,
            stop_pct,
            f"结构止损过宽({stop_pct:.3%} > {max_stop_pct:.2%})，2R目标难达防截断，放弃该单",
        )

    return True, init_stop, stop_pct, ""


def run_signal_bar_prefilter(
    bars_5m_raw: Sequence[Any],
    htf_frames: Dict[str, Sequence[Any]],
    exec_close_ms: Optional[int] = None,
    tick_size: float = 0.1,
    prev_snapshots: Optional[Dict[str, TimeframeCycleSnapshot]] = None,
    min_5m_atr_pct: float = DEFAULT_MIN_5M_ATR_PCT,
    min_stop_pct: float = DEFAULT_MIN_STOP_PCT,
    max_stop_pct: float = DEFAULT_MAX_STOP_PCT,
    cooldown_bars: int = DEFAULT_COOLDOWN_BARS,
    execution_mode: str = EXEC_MODE_H2L2_PURE,
) -> PrefilterCandidate:
    """
    V9.0-FROZEN 生产主预筛引擎（唯一放行高纯度 `h2l2_mtf` 纯信号 K 突破单）。
    """
    frames: Dict[str, Sequence[Any]] = {"5m": bars_5m_raw}
    frames.update(htf_frames)

    mtf = synthesize_mtf_context(
        frames_by_tf=frames,
        exec_timeframe="5m",
        exec_close_ms=exec_close_ms,
        prev_snapshots=prev_snapshots,
        execution_mode=execution_mode,
    )

    if mtf.playbook == PLAYBOOK_WAIT or (
        not mtf.allowed_setups["long"] and not mtf.allowed_setups["short"]
    ):
        return PrefilterCandidate(
            passed=False,
            setup_type="none",
            direction="none",
            playbook=PLAYBOOK_WAIT,
            reason=f"Brooks {ENGINE_VERSION} ({mtf.execution_mode}) 周期/闸门判定观望，短路跳过",
            veto_reasons=list(mtf.veto_reasons),
            mtf_context=mtf,
            execution_mode=mtf.execution_mode,
            engine_version=ENGINE_VERSION,
        )

    s5 = mtf.snapshots["5m"]
    if s5.atr_pct < min_5m_atr_pct:
        veto = f"5m波动率低于费用可行性底座(ATR%={s5.atr_pct:.3%} < {min_5m_atr_pct:.2%})"
        mtf.veto_reasons.append(veto)
        return PrefilterCandidate(
            passed=False,
            setup_type="none",
            direction="none",
            playbook=PLAYBOOK_WAIT,
            reason=veto,
            veto_reasons=list(mtf.veto_reasons),
            mtf_context=mtf,
            execution_mode=mtf.execution_mode,
            engine_version=ENGINE_VERSION,
        )

    bars = normalize_bars_chronological(bars_5m_raw)
    closes = [b.close for b in bars]
    ema20 = compute_ema_series(closes, 20)
    atr14 = compute_atr_series(bars, 14)
    k1 = bars[-1]
    a1 = max(atr14[-1], 1e-12)
    cur_close_ms = mtf.exec_close_ms
    cooldown_ms = cooldown_bars * TF_DURATION_MS["5m"]

    corridor_rejects: List[str] = []

    for side in ("long", "short"):
        if "h2l2_mtf" not in mtf.allowed_setups[side]:
            continue

        last_ts = s5.last_signal_ts_by_side.get(side, 0)
        if cooldown_bars > 0 and last_ts > 0 and (cur_close_ms - last_ts) < cooldown_ms:
            continue

        if not _detect_true_h2_l2_signal(bars, ema20, atr14, side):
            continue

        entry_stop = (k1.high + tick_size) if side == "long" else (k1.low - tick_size)
        ok_stop, init_stop, stop_pct, stop_err = _compute_structural_stop_and_validate(
            bars=bars,
            atr=a1,
            side=side,
            entry_stop=entry_stop,
            tick_size=tick_size,
            min_stop_pct=min_stop_pct,
            max_stop_pct=max_stop_pct,
        )
        if not ok_stop:
            corridor_rejects.append(stop_err)
            continue

        s5.last_signal_ts_by_side[side] = cur_close_ms
        fee_r_8bps = round(0.0008 / max(stop_pct, 1e-12), 4)
        phase_str = mtf.pro_background.actionable_phase if mtf.pro_background else mtf.playbook

        return PrefilterCandidate(
            passed=True,
            setup_type="h2l2_mtf",
            direction=side,
            entry_stop_price=round(entry_stop, 6),
            initial_stop_price=round(init_stop, 6),
            playbook=mtf.playbook,
            reason=(
                f"[{ENGINE_VERSION}] 命中h2l2_mtf({side}) | V1相位={phase_str} | "
                f"结构止损={stop_pct:.2%}(0.08%费率≈{fee_r_8bps:.2f}R)"
            ),
            veto_reasons=list(mtf.veto_reasons),
            mtf_context=mtf,
            stop_distance_pct=round(stop_pct, 6),
            estimated_fee_r_8bps=fee_r_8bps,
            execution_mode=mtf.execution_mode,
            engine_version=ENGINE_VERSION,
        )

    all_vetos = list(mtf.veto_reasons) + corridor_rejects
    return PrefilterCandidate(
        passed=False,
        setup_type="none",
        direction="none",
        playbook=mtf.playbook,
        reason=(
            corridor_rejects[0]
            if corridor_rejects
            else f"{ENGINE_VERSION} 双轴背景允许，但当前 5m K1 未形成合格 h2l2_mtf 突破单信号棒"
        ),
        veto_reasons=all_vetos,
        mtf_context=mtf,
        execution_mode=mtf.execution_mode,
        engine_version=ENGINE_VERSION,
    )


# 向后兼容全别名（统一收敛至 V9.0-FROZEN 生产主入口）
run_signal_bar_prefilter_v3 = run_signal_bar_prefilter
run_signal_bar_prefilter_v4 = run_signal_bar_prefilter
run_signal_bar_prefilter_v5 = run_signal_bar_prefilter
run_signal_bar_prefilter_v6 = run_signal_bar_prefilter
run_signal_bar_prefilter_v7 = run_signal_bar_prefilter
run_signal_bar_prefilter_v8 = run_signal_bar_prefilter
run_signal_bar_prefilter_v9 = run_signal_bar_prefilter
run_signal_bar_prefilter_v9_h2l2_pure = run_signal_bar_prefilter
