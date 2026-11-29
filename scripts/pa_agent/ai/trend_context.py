from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from pa_agent.ai.brooks_cycle_engine import (
    BrooksMTFContext,
    ENGINE_VERSION,
    EXEC_MODE_H2L2_PURE,
    TimeframeCycleSnapshot,
    PLAYBOOK_RANGE_FADE,
    PLAYBOOK_TREND_FOLLOW,
    PLAYBOOK_BROAD_BLSHS,
    PLAYBOOK_WAIT,
    analyze_timeframe_cycle,
    format_mtf_context_for_prompt,
    synthesize_mtf_context,
)


@dataclass
class TrendContext:
    trading_direction: str
    background_direction: str
    conflict: bool
    confidence_cap: int
    has_recent_spike: bool
    spike_direction: str
    volatility_regime: str
    engine_version: str = ENGINE_VERSION
    htf_summary: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    prompt_block: str = ""
    brooks_mtf: Optional[BrooksMTFContext] = None


def _map_playbook_to_legacy_vol_regime(ctx: BrooksMTFContext) -> str:
    if ctx.playbook == PLAYBOOK_WAIT:
        return "low_vol_wait"
    if ctx.playbook == PLAYBOOK_RANGE_FADE:
        return "active_range_fade"
    if ctx.playbook in (PLAYBOOK_TREND_FOLLOW, PLAYBOOK_BROAD_BLSHS):
        return "high_vol_trend"
    return "low_vol_wait"


def classify_5m_volatility_regime(
    bars_5m: Sequence[Any],
    htf_frames: Optional[Dict[str, Sequence[Any]]] = None,
    exec_close_ms: Optional[int] = None,
    execution_mode: str = EXEC_MODE_H2L2_PURE,
) -> str:
    frames: Dict[str, Sequence[Any]] = {"5m": bars_5m}
    if htf_frames:
        frames.update(htf_frames)
    ctx = synthesize_mtf_context(
        frames_by_tf=frames,
        exec_timeframe="5m",
        exec_close_ms=exec_close_ms,
        execution_mode=execution_mode,
    )
    return _map_playbook_to_legacy_vol_regime(ctx)


def compute_htf_snapshot(
    htf_bars: Sequence[Any],
    timeframe: str,
    prev_state: Optional[TimeframeCycleSnapshot] = None,
) -> Dict[str, Any]:
    snap = analyze_timeframe_cycle(htf_bars, timeframe=timeframe, prev_state=prev_state)
    return {
        "timeframe": timeframe,
        "direction": snap.always_in,
        "score": snap.always_in_score,
        "v1_trend_score": snap.v1_trend_score,
        "cycle_position": snap.cycle_position,
        "regime_group": snap.regime_group,
        "ema20_relation": snap.ema20_relation,
        "ema_dist_atr": snap.ema_dist_atr,
        "recent_high": snap.location.range_high,
        "recent_low": snap.location.range_low,
        "range_position_0_1": snap.location.position_0_1,
        "range_zone": snap.location.zone,
        "range_width_atr": snap.location.range_width_atr,
        "has_spike": snap.has_recent_spike,
        "spike_direction": snap.spike_direction,
        "is_barbwire": snap.is_barbwire,
        "is_climax": snap.climax.is_climax,
        "climax_direction": snap.climax.direction,
        "vol_percentile": snap.vol_percentile,
    }


def build_trend_context(
    exec_bars: Sequence[Any],
    exec_timeframe: str = "5m",
    htf_frames: Optional[Dict[str, Sequence[Any]]] = None,
    exec_close_ms: Optional[int] = None,
    prev_snapshots: Optional[Dict[str, TimeframeCycleSnapshot]] = None,
    execution_mode: str = EXEC_MODE_H2L2_PURE,
) -> TrendContext:
    frames: Dict[str, Sequence[Any]] = {exec_timeframe: exec_bars}
    if htf_frames:
        for tf, b in htf_frames.items():
            if b:
                frames[tf] = b

    mtf = synthesize_mtf_context(
        frames_by_tf=frames,
        exec_timeframe=exec_timeframe,
        exec_close_ms=exec_close_ms,
        prev_snapshots=prev_snapshots,
        execution_mode=execution_mode,
    )
    s_exec = mtf.snapshots[exec_timeframe]

    htf_summary: Dict[str, Dict[str, Any]] = {}
    for tf, snap in mtf.snapshots.items():
        if tf == exec_timeframe:
            continue
        htf_summary[tf] = {
            "direction": snap.always_in,
            "score": snap.always_in_score,
            "v1_trend_score": snap.v1_trend_score,
            "cycle_position": snap.cycle_position,
            "regime_group": snap.regime_group,
            "ema20_relation": snap.ema20_relation,
            "ema_dist_atr": snap.ema_dist_atr,
            "recent_high": snap.location.range_high,
            "recent_low": snap.location.range_low,
            "range_position_0_1": snap.location.position_0_1,
            "range_zone": snap.location.zone,
            "range_width_atr": snap.location.range_width_atr,
            "is_climax": snap.climax.is_climax,
            "is_barbwire": snap.is_barbwire,
        }

    return TrendContext(
        trading_direction=s_exec.always_in,
        background_direction=mtf.primary_direction,
        conflict=mtf.conflict,
        confidence_cap=mtf.confidence_cap,
        has_recent_spike=s_exec.has_recent_spike,
        spike_direction=s_exec.spike_direction,
        volatility_regime=_map_playbook_to_legacy_vol_regime(mtf),
        engine_version=ENGINE_VERSION,
        htf_summary=htf_summary,
        prompt_block=format_mtf_context_for_prompt(mtf),
        brooks_mtf=mtf,
    )
