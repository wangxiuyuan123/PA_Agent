from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from pa_agent.ai.brooks_cycle_engine import (
    ENGINE_VERSION,
    TimeframeCycleSnapshot,
    analyze_timeframe_cycle,
)


def forecast_local_cycle(
    bars: Sequence[Any],
    timeframe: str = "5m",
    prev_state: Optional[TimeframeCycleSnapshot] = None,
) -> Dict[str, Any]:
    snap = analyze_timeframe_cycle(bars, timeframe=timeframe, prev_state=prev_state)
    return {
        "engine_version": ENGINE_VERSION,
        "cycle_position": snap.cycle_position,
        "regime_group": snap.regime_group,
        "always_in": snap.always_in,
        "always_in_score": snap.always_in_score,
        "v1_trend_score": snap.v1_trend_score,
        "v1_cycle": snap.v1_cycle,
        "is_barbwire": snap.is_barbwire,
        "is_climax": snap.climax.is_climax,
        "ema_dist_atr": snap.ema_dist_atr,
        "range_position_0_1": snap.location.position_0_1,
        "range_zone": snap.location.zone,
        "range_width_atr": snap.location.range_width_atr,
        "vol_percentile": snap.vol_percentile,
        "cycle_probabilities": snap.cycle_probabilities,
        "notes": snap.notes,
    }
