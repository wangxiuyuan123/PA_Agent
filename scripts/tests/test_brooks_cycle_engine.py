from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import List

from pa_agent.ai.brooks_cycle_engine import (
    ENGINE_VERSION,
    EXEC_MODE_H2L2_PURE,
    OHLCVBar,
    PLAYBOOK_RANGE_FADE,
    PLAYBOOK_TREND_FOLLOW,
    PLAYBOOK_WAIT,
    TF_DURATION_MS,
    align_htf_bars_no_lookahead,
    compute_atr_series,
    compute_ema_series,
    compute_tf_brooks_state,
    compute_tf_brooks_state_from_bars,
    synthesize_mtf_context,
)
from pa_agent.ai.signal_bar_prefilter import run_signal_bar_prefilter


@dataclass
class _MockIndicators:
    ema20: List[float]
    atr14: List[float]


@dataclass
class _MockKlineFrame:
    timeframe: str
    bars: List[OHLCVBar]
    indicators: _MockIndicators


def make_healthy_trend_bars(
    n: int,
    start_ts: int,
    tf_ms: int,
    end_price: float = 116_800.0,
    scale: float = 300.0,
    direction: int = 1,
) -> List[OHLCVBar]:
    pattern = (0.85, -0.50, 0.80, -0.35)
    total_delta = sum(pattern[i % 4] * scale * direction for i in range(n))
    p = end_price - total_delta
    bars: List[OHLCVBar] = []
    for i in range(n):
        move = pattern[i % 4] * scale * direction
        o = p
        c = p + move
        hi = max(o, c) + 0.12 * scale
        lo = min(o, c) - 0.12 * scale
        bars.append(OHLCVBar(start_ts + i * tf_ms, o, hi, lo, c, 100.0))
        p = c
    return bars


def make_parabolic_bars(
    n: int,
    start_ts: int,
    tf_ms: int,
    end_price: float = 116_800.0,
    step: float = 400.0,
    wick: float = 60.0,
    direction: int = 1,
) -> List[OHLCVBar]:
    p = end_price - direction * n * step
    bars: List[OHLCVBar] = []
    for i in range(n):
        o = p
        c = p + direction * step
        hi = max(o, c) + wick
        lo = min(o, c) - wick
        bars.append(OHLCVBar(start_ts + i * tf_ms, o, hi, lo, c, 100.0))
        p = c
    return bars


def make_flat_range_bars(
    n: int,
    start_ts: int,
    tf_ms: int,
    center: float = 100_000.0,
    amp: float = 5_000.0,
    wick: float = 500.0,
) -> List[OHLCVBar]:
    bars: List[OHLCVBar] = []
    for i in range(n):
        phase = (2.0 * math.pi * 3.0 * i) / max(1, n - 1)
        prev_phase = (2.0 * math.pi * 3.0 * max(0, i - 1)) / max(1, n - 1)
        o = center + amp * math.sin(prev_phase)
        c = center + amp * math.sin(phase)
        hi = max(o, c) + wick
        lo = min(o, c) - wick
        bars.append(OHLCVBar(start_ts + i * tf_ms, o, hi, lo, c, 100.0))
    return bars


class TestBrooksCycleEngineV9Frozen(unittest.TestCase):
    def test_01_zero_lookahead_alignment(self):
        tf_1h = TF_DURATION_MS["1h"]
        base = 1_700_000_000_000 - (1_700_000_000_000 % tf_1h)
        bars_1h = [OHLCVBar(base + i * tf_1h, 100, 102, 99, 101) for i in range(5)]
        exec_close_ms = base + 2 * tf_1h + 30 * 60_000
        aligned = align_htf_bars_no_lookahead(bars_1h, "1h", exec_close_ms)
        self.assertEqual(len(aligned), 2)
        self.assertEqual(aligned[-1].ts_open, base + 1 * tf_1h)

    def test_02_v1_native_frame_equals_chronological_bars(self):
        tf_1h = TF_DURATION_MS["1h"]
        base = 1_700_000_000_000
        bars_asc = make_healthy_trend_bars(47, base, tf_1h, end_price=120.0, scale=1.0, direction=1)
        ema_asc = compute_ema_series([b.close for b in bars_asc], 20)
        atr_asc = compute_atr_series(bars_asc, 14)

        st_asc = compute_tf_brooks_state_from_bars(bars_asc, "1h", ema20=ema_asc, atr14=atr_asc)
        frame_desc = _MockKlineFrame(
            timeframe="1h",
            bars=list(reversed(bars_asc)),
            indicators=_MockIndicators(
                ema20=list(reversed(ema_asc)),
                atr14=list(reversed(atr_asc)),
            ),
        )
        st_desc = compute_tf_brooks_state(frame_desc)
        self.assertIsNotNone(st_asc)
        self.assertIsNotNone(st_desc)
        self.assertEqual(st_asc.trend_score, st_desc.trend_score)
        self.assertEqual(st_asc.efficiency_ratio, st_desc.efficiency_ratio)
        self.assertEqual(st_asc.overlap_10, st_desc.overlap_10)
        self.assertEqual(st_asc.cycle, st_desc.cycle)
        self.assertGreater(st_asc.trend_score, 0.50)

    def test_03_frozen_production_routing_only_allows_h2l2(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_5m = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=116_840.0, scale=120.0)

        ctx = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx.engine_version, ENGINE_VERSION)
        self.assertEqual(ctx.execution_mode, EXEC_MODE_H2L2_PURE)
        self.assertEqual(ctx.playbook, PLAYBOOK_TREND_FOLLOW)
        self.assertEqual(ctx.primary_direction, "bullish")
        self.assertEqual(ctx.allowed_setups["long"], ["h2l2_mtf"])
        self.assertEqual(ctx.allowed_setups["short"], [])

    def test_04_v1_transition_conflict_returns_wait(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_5m = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=116_250.0, scale=80.0, direction=-1)

        ctx = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx.pro_background.actionable_phase, "transition_conflict")
        self.assertEqual(ctx.playbook, PLAYBOOK_WAIT)
        self.assertEqual(ctx.primary_direction, "neutral")
        self.assertEqual(ctx.allowed_setups, {"long": [], "short": []})

    def test_05_tr_outer_blshs_preserves_bg_and_disables_fade_execution(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_flat_range_bars(48, end_ms - 48 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], center=100_000.0, amp=6_500.0, wick=1_200.0)
        bars_4h = make_flat_range_bars(48, end_ms - 48 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], center=100_000.0, amp=6_000.0, wick=1_000.0)
        bars_1h = make_flat_range_bars(48, end_ms - 48 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], center=100_000.0, amp=5_000.0, wick=500.0)

        bars_5m_top = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=105_000.0, scale=80.0)
        ctx_top = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m_top, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx_top.pro_background.actionable_phase, "tr_outer_blshs")
        self.assertEqual(ctx_top.playbook, PLAYBOOK_RANGE_FADE)
        self.assertEqual(ctx_top.primary_direction, "bearish")
        self.assertEqual(ctx_top.allowed_setups, {"long": [], "short": []})

        bars_5m_mid = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=100_200.0, scale=60.0)
        ctx_mid = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m_mid, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx_mid.pro_background.actionable_phase, "tr_middle_chop")
        self.assertEqual(ctx_mid.playbook, PLAYBOOK_WAIT)
        self.assertEqual(ctx_mid.primary_direction, "neutral")

    def test_06_15m_healthy_pullback_allowed_vs_true_knife_vetoed(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_5m = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=116_840.0, scale=120.0)

        bars_15m_ok = make_healthy_trend_bars(48, end_ms - 48 * TF_DURATION_MS["15m"], TF_DURATION_MS["15m"], end_price=116_750.0, scale=180.0)
        ctx_ok = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m, "15m": bars_15m_ok, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx_ok.allowed_setups["long"], ["h2l2_mtf"])

        bars_15m_knife = list(bars_15m_ok[:-2])
        p = bars_15m_knife[-1].close
        t0 = bars_15m_knife[-1].ts_open + TF_DURATION_MS["15m"]
        bars_15m_knife.append(OHLCVBar(t0, p, p + 20.0, p - 450.0, p - 420.0, 300.0))
        p2 = p - 420.0
        bars_15m_knife.append(OHLCVBar(t0 + TF_DURATION_MS["15m"], p2, p2 + 20.0, p2 - 480.0, p2 - 440.0, 320.0))

        ctx_veto = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m, "15m": bars_15m_knife, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx_veto.primary_direction, "bullish")
        self.assertEqual(ctx_veto.allowed_setups["long"], [])
        self.assertTrue(any("15m出现反向强飞刀" in v for v in ctx_veto.veto_reasons))

    def test_07_fee_feasibility_low_vol_rejected(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_15m = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["15m"], TF_DURATION_MS["15m"], end_price=116_800.0, scale=180.0)
        bars_5m_low = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=116_840.0, scale=50.0)

        cand = run_signal_bar_prefilter(
            bars_5m_raw=bars_5m_low,
            htf_frames={"15m": bars_15m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_close_ms=end_ms,
        )
        self.assertFalse(cand.passed)
        self.assertTrue(any("费用可行性底座" in v for v in cand.veto_reasons))

    def test_08_frozen_h2l2_mtf_passes_and_enforces_cooldown(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_15m = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["15m"], TF_DURATION_MS["15m"], end_price=116_800.0, scale=180.0)

        tf_5m = TF_DURATION_MS["5m"]
        start_5m = end_ms - 40 * tf_5m
        bars_5m: List[OHLCVBar] = []
        for i in range(31):
            p = 115_000.0 + i * 60.0
            bars_5m.append(OHLCVBar(start_5m + i * tf_5m, p, p + 220.0, p - 130.0, p + 60.0, 100.0))
        bars_5m.append(OHLCVBar(start_5m + 31 * tf_5m, 116_860.0, 117_100.0, 116_800.0, 117_020.0, 160.0))
        bars_5m.append(OHLCVBar(start_5m + 32 * tf_5m, 117_020.0, 117_040.0, 116_650.0, 116_720.0, 120.0))
        bars_5m.append(OHLCVBar(start_5m + 33 * tf_5m, 116_720.0, 116_780.0, 116_450.0, 116_520.0, 120.0))
        bars_5m.append(OHLCVBar(start_5m + 34 * tf_5m, 116_520.0, 116_850.0, 116_480.0, 116_780.0, 130.0))
        bars_5m.append(OHLCVBar(start_5m + 35 * tf_5m, 116_780.0, 116_800.0, 116_380.0, 116_460.0, 120.0))
        bars_5m.append(OHLCVBar(start_5m + 36 * tf_5m, 116_460.0, 116_520.0, 116_180.0, 116_280.0, 130.0))
        bars_5m.append(OHLCVBar(start_5m + 37 * tf_5m, 116_280.0, 116_560.0, 116_240.0, 116_490.0, 130.0))
        bars_5m.append(OHLCVBar(start_5m + 38 * tf_5m, 116_490.0, 116_520.0, 116_220.0, 116_360.0, 110.0))
        bars_5m.append(OHLCVBar(start_5m + 39 * tf_5m, 116_360.0, 116_860.0, 116_320.0, 116_800.0, 200.0))

        cand = run_signal_bar_prefilter(
            bars_5m_raw=bars_5m,
            htf_frames={"15m": bars_15m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_close_ms=end_ms,
        )
        self.assertTrue(cand.passed, msg=f"Expected h2l2_mtf pass, got reason={cand.reason}, vetos={cand.veto_reasons}")
        self.assertEqual(cand.engine_version, ENGINE_VERSION)
        self.assertEqual(cand.setup_type, "h2l2_mtf")
        self.assertEqual(cand.direction, "long")
        self.assertGreaterEqual(cand.stop_distance_pct, 0.0052)
        self.assertLessEqual(cand.stop_distance_pct, 0.0115)

        next_bar = OHLCVBar(start_5m + 40 * tf_5m, 116_800.0, 117_050.0, 116_760.0, 117_010.0, 180.0)
        cand_cd = run_signal_bar_prefilter(
            bars_5m_raw=bars_5m + [next_bar],
            htf_frames={"15m": bars_15m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_close_ms=end_ms + tf_5m,
            prev_snapshots=cand.mtf_context.snapshots if cand.mtf_context else None,
        )
        self.assertFalse(cand_cd.passed)

    def test_09_breakout_pullback_permanently_removed_in_frozen_release(self):
        """封板红线：纯突破回踩（单腿回踩）已被永久移除，不得意外触发开单。"""
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, scale=300.0)
        bars_15m = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["15m"], TF_DURATION_MS["15m"], end_price=116_800.0, scale=180.0)

        tf_5m = TF_DURATION_MS["5m"]
        start_5m = end_ms - 40 * tf_5m
        bars_5m: List[OHLCVBar] = []
        for i in range(35):
            o = 116_050.0 + (120.0 if i % 2 == 0 else -120.0)
            c = 116_180.0 if i % 2 == 0 else 115_980.0
            bars_5m.append(OHLCVBar(start_5m + i * tf_5m, o, 116_450.0, 116_020.0, c, 100.0))
        bars_5m.append(OHLCVBar(start_5m + 35 * tf_5m, 116_150.0, 116_820.0, 116_120.0, 116_750.0, 200.0))
        bars_5m.append(OHLCVBar(start_5m + 36 * tf_5m, 116_750.0, 116_780.0, 116_500.0, 116_580.0, 120.0))
        bars_5m.append(OHLCVBar(start_5m + 37 * tf_5m, 116_580.0, 116_620.0, 116_400.0, 116_480.0, 110.0))
        bars_5m.append(OHLCVBar(start_5m + 38 * tf_5m, 116_480.0, 116_610.0, 116_410.0, 116_530.0, 110.0))
        bars_5m.append(OHLCVBar(start_5m + 39 * tf_5m, 116_530.0, 116_900.0, 116_480.0, 116_850.0, 180.0))

        cand = run_signal_bar_prefilter(
            bars_5m_raw=bars_5m,
            htf_frames={"15m": bars_15m, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
            exec_close_ms=end_ms,
        )
        self.assertFalse(cand.passed)
        self.assertEqual(cand.setup_type, "none")

    def test_10_strong_momentum_remains_active(self):
        end_ms = 1_700_000_000_000 - (1_700_000_000_000 % TF_DURATION_MS["1d"])
        bars_1d = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["1d"], TF_DURATION_MS["1d"], end_price=116_800.0, scale=1200.0)
        bars_4h = make_healthy_trend_bars(47, end_ms - 47 * TF_DURATION_MS["4h"], TF_DURATION_MS["4h"], end_price=116_800.0, scale=600.0)
        bars_1h_strong = make_parabolic_bars(48, end_ms - 48 * TF_DURATION_MS["1h"], TF_DURATION_MS["1h"], end_price=116_800.0, step=400.0, wick=60.0)
        bars_5m = make_healthy_trend_bars(60, end_ms - 60 * TF_DURATION_MS["5m"], TF_DURATION_MS["5m"], end_price=116_840.0, scale=120.0)

        ctx = synthesize_mtf_context(
            frames_by_tf={"5m": bars_5m, "1h": bars_1h_strong, "4h": bars_4h, "1d": bars_1d},
            exec_timeframe="5m",
            exec_close_ms=end_ms,
        )
        self.assertEqual(ctx.playbook, PLAYBOOK_TREND_FOLLOW)
        self.assertEqual(ctx.primary_direction, "bullish")
        self.assertEqual(ctx.allowed_setups["long"], ["h2l2_mtf"])


if __name__ == "__main__":
    unittest.main()
