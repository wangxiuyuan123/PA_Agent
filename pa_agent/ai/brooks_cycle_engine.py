from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math


# 封板版本元数据
ENGINE_VERSION = "V9.0-FROZEN"
ENGINE_TAG = "v9.0-h2l2-pure-frozen"

# 支持的时间周期毫秒映射
TF_DURATION_MS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

# 8 态布鲁克斯周期常量（严格兼容现有系统与 UI）
CYCLE_SPIKE = "spike"
CYCLE_MICRO_CHANNEL = "micro_channel"
CYCLE_TIGHT_CHANNEL = "tight_channel"
CYCLE_NORMAL_CHANNEL = "normal_channel"
CYCLE_BROAD_CHANNEL = "broad_channel"
CYCLE_TRENDING_TR = "trending_tr"
CYCLE_TRADING_RANGE = "trading_range"
CYCLE_EXTREME_TR = "extreme_tr"

ALL_CYCLES = (
    CYCLE_SPIKE,
    CYCLE_MICRO_CHANNEL,
    CYCLE_TIGHT_CHANNEL,
    CYCLE_NORMAL_CHANNEL,
    CYCLE_BROAD_CHANNEL,
    CYCLE_TRENDING_TR,
    CYCLE_TRADING_RANGE,
    CYCLE_EXTREME_TR,
)

# 粗粒度制度分组
REGIME_STRONG_TREND = "strong_trend"
REGIME_NORMAL_TREND = "normal_trend"
REGIME_BROAD_CHANNEL = "broad_channel"
REGIME_TRADING_RANGE = "trading_range"

# MTF 操作剧本
PLAYBOOK_TREND_FOLLOW = "trend_follow"
PLAYBOOK_BROAD_BLSHS = "broad_blshs"
PLAYBOOK_RANGE_FADE = "range_fade"
PLAYBOOK_WAIT = "wait"

# V9.0-FROZEN 唯一生产执行模式常量（保留旧名别名以防上游导入报错）
EXEC_MODE_H2L2_PURE = "h2l2_pure"
EXEC_MODE_PRODUCTION = EXEC_MODE_H2L2_PURE


# ------------------------------------------------------------------------------
# V1 原生双轴数据模型（完整保留，100% 兼容上游调用）
# ------------------------------------------------------------------------------

@dataclass(frozen=True)
class TimeframeBrooksState:
    """Continuous Al Brooks cycle & trend metrics for a single closed timeframe (V1 exact)."""

    timeframe: str
    close: float
    ema20: float
    atr14: float
    trend_score: float  # continuous [-1.0, +1.0]
    efficiency_ratio: float  # Kaufman ER [0, 1]
    overlap_10: float  # mean bar-to-bar overlap [0, 1]
    ema_crosses_20: int
    ema_side_pct_20: float  # fraction of last 20 bars closing above EMA20
    dist_atr: float  # (close - ema20) / atr14
    struct_dir: float  # +1.0 (HH+HL), -1.0 (LL+LH), 0.0 (mixed)
    range_high_40: float
    range_low_40: float
    range_pos_40: float  # [0, 1]
    gap_run: int  # signed consecutive bars strictly above (+k) / below (-k) EMA20
    cycle: str  # tight_trend | broad_channel | trading_range | barbwire


@dataclass(frozen=True)
class ProBrooksBackground:
    """2-Axis Al Brooks Background Diagnosis for 5m Execution (V1 exact)."""

    macro_regime: str  # strong_bull_trend | strong_bear_trend | trading_range
    macro_score: float  # 0.45*1d + 0.55*4h
    actionable_phase: str  # trend_breakout_momentum | tr_outer_blshs | transition_conflict | tr_middle_chop
    actionable_direction: str  # bullish | bearish | neutral
    live_dist_1h_atr: Optional[float]
    live_dist_4h_atr: Optional[float]
    live_dist_1d_atr: Optional[float]
    pos_in_1h_range: Optional[float]
    tf_states: Dict[str, TimeframeBrooksState]
    directive_zh: str


# ------------------------------------------------------------------------------
# 统一 MTF 数据模型
# ------------------------------------------------------------------------------

@dataclass
class OHLCVBar:
    ts_open: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def range(self) -> float:
        return max(0.0, self.high - self.low)

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def signed_body(self) -> float:
        return self.close - self.open

    @property
    def body_ratio(self) -> float:
        r = self.range
        return (self.body / r) if r > 1e-12 else 0.0

    @property
    def close_pos(self) -> float:
        r = self.range
        return ((self.close - self.low) / r) if r > 1e-12 else 0.5

    @property
    def upper_wick_ratio(self) -> float:
        r = self.range
        return ((self.high - max(self.open, self.close)) / r) if r > 1e-12 else 0.0

    @property
    def lower_wick_ratio(self) -> float:
        r = self.range
        return ((min(self.open, self.close) - self.low) / r) if r > 1e-12 else 0.0

    @property
    def is_bull(self) -> bool:
        return self.close > self.open

    @property
    def is_bear(self) -> bool:
        return self.close < self.open


@dataclass
class ClimaxAssessment:
    is_climax: bool = False
    direction: str = "neutral"
    severity: float = 0.0
    ema_dist_atr: float = 0.0
    consecutive_trend_bars: int = 0
    reasons: List[str] = field(default_factory=list)


@dataclass
class RangeLocation:
    range_high: float = 0.0
    range_low: float = 0.0
    position_0_1: float = 0.5
    zone: str = "middle_third"
    at_top_edge: bool = False
    at_bottom_edge: bool = False
    range_width_atr: float = 0.0


@dataclass
class TimeframeCycleSnapshot:
    timeframe: str
    bar_count: int
    last_ts_open: int
    last_close: float
    ema20: float
    atr14: float
    atr_pct: float
    vol_percentile: float

    cycle_position: str
    regime_group: str
    always_in: str
    always_in_score: float
    ema20_relation: str
    is_barbwire: bool
    has_recent_spike: bool
    spike_direction: str
    bars_in_regime: int

    overlap_ratio_fast: float
    overlap_ratio_slow: float
    efficiency_ratio_fast: float
    efficiency_ratio_slow: float
    ema_side_ratio_20: float
    ema_cross_count_20: int
    pullback_depth: float
    swing_structure: str

    v1_trend_score: float = 0.0
    v1_cycle: str = "trading_range"
    v1_gap_run: int = 0
    ema_dist_atr: float = 0.0
    last_bar_close_pos: float = 0.5
    last_bar_body_ratio: float = 0.0
    last_bar_range_atr: float = 0.0
    last_bar_is_bull: bool = False
    last_bar_is_bear: bool = False
    consecutive_strong_bull_bars: int = 0
    consecutive_strong_bear_bars: int = 0
    last_signal_ts_by_side: Dict[str, int] = field(
        default_factory=lambda: {"long": 0, "short": 0}
    )

    location: RangeLocation = field(default_factory=RangeLocation)
    climax: ClimaxAssessment = field(default_factory=ClimaxAssessment)
    cycle_probabilities: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BrooksMTFContext:
    exec_timeframe: str
    exec_close_ms: int
    playbook: str  # trend_follow | range_fade | wait
    primary_direction: str  # bullish | bearish | neutral (纯 V1 双轴方向)
    macro_bias: str
    immediate_15m_gate: str
    conflict: bool
    confidence_cap: int
    engine_version: str = ENGINE_VERSION
    execution_mode: str = EXEC_MODE_H2L2_PURE

    pro_background: Optional[ProBrooksBackground] = None

    snapshots: Dict[str, TimeframeCycleSnapshot] = field(default_factory=dict)
    allowed_setups: Dict[str, List[str]] = field(
        default_factory=lambda: {"long": [], "short": []}
    )
    veto_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_version": self.engine_version,
            "exec_timeframe": self.exec_timeframe,
            "exec_close_ms": self.exec_close_ms,
            "execution_mode": self.execution_mode,
            "playbook": self.playbook,
            "primary_direction": self.primary_direction,
            "macro_bias": self.macro_bias,
            "immediate_15m_gate": self.immediate_15m_gate,
            "conflict": self.conflict,
            "confidence_cap": self.confidence_cap,
            "pro_background": asdict(self.pro_background) if self.pro_background else None,
            "allowed_setups": self.allowed_setups,
            "veto_reasons": self.veto_reasons,
            "warnings": self.warnings,
            "snapshots": {tf: snap.to_dict() for tf, snap in self.snapshots.items()},
        }


# ------------------------------------------------------------------------------
# 1. 输入标准化与零未来函数对齐守卫
# ------------------------------------------------------------------------------

def _extract_attr(bar: Any, names: Sequence[str], default: float = 0.0) -> float:
    if isinstance(bar, dict):
        for n in names:
            if n in bar and bar[n] is not None:
                return float(bar[n])
        return default
    for n in names:
        val = getattr(bar, n, None)
        if val is not None:
            return float(val)
    return default


def normalize_bars_chronological(raw_bars: Sequence[Any]) -> List[OHLCVBar]:
    """标准化为按时间戳严格升序排列的 OHLCVBar 列表（bars[-1] = 最新已收盘 K1）。"""
    out: List[OHLCVBar] = []
    for idx, b in enumerate(raw_bars):
        if isinstance(b, OHLCVBar):
            out.append(b)
            continue
        ts_val = _extract_attr(
            b, ("ts_open", "open_time", "timestamp", "ts", "time"), default=float(idx)
        )
        ts_int = int(ts_val)
        if 1_000_000_000 <= ts_int < 10_000_000_000:
            ts_int *= 1000
        out.append(
            OHLCVBar(
                ts_open=ts_int,
                open=_extract_attr(b, ("open", "o")),
                high=_extract_attr(b, ("high", "h")),
                low=_extract_attr(b, ("low", "l")),
                close=_extract_attr(b, ("close", "c")),
                volume=_extract_attr(b, ("volume", "vol", "v"), 0.0),
            )
        )
    if len(out) > 1:
        out.sort(key=lambda x: x.ts_open)
        dedup: List[OHLCVBar] = []
        for bar in out:
            if dedup and dedup[-1].ts_open == bar.ts_open:
                dedup[-1] = bar
            else:
                dedup.append(bar)
        out = dedup
    return out


def align_htf_bars_no_lookahead(
    htf_raw_bars: Sequence[Any],
    htf_timeframe: str,
    exec_close_ms: int,
) -> List[OHLCVBar]:
    """
    【防未来函数硬红线】
    严格过滤高周期 K 线，仅保留在执行周期收盘时刻前（含）已完全收盘的高周期 K 线：
        htf_bar.ts_open + TF_DURATION_MS[htf_timeframe] <= exec_close_ms
    """
    bars = normalize_bars_chronological(htf_raw_bars)
    tf_ms = TF_DURATION_MS.get(htf_timeframe)
    if tf_ms is None:
        raise ValueError(f"Unsupported timeframe for zero-lookahead guard: {htf_timeframe}")
    if exec_close_ms <= 0:
        return bars
    return [b for b in bars if (b.ts_open + tf_ms) <= exec_close_ms]


# ------------------------------------------------------------------------------
# 2. 基础序列指标（逐棒计算）
# ------------------------------------------------------------------------------

def compute_ema_series(closes: Sequence[float], period: int = 20) -> List[float]:
    if not closes:
        return []
    alpha = 2.0 / (period + 1.0)
    ema = [closes[0]]
    for c in closes[1:]:
        ema.append(alpha * c + (1.0 - alpha) * ema[-1])
    return ema


def compute_atr_series(bars: Sequence[OHLCVBar], period: int = 14) -> List[float]:
    if not bars:
        return []
    trs: List[float] = []
    for i, b in enumerate(bars):
        if i == 0:
            tr = b.range
        else:
            prev_c = bars[i - 1].close
            tr = max(b.high - b.low, abs(b.high - prev_c), abs(b.low - prev_c))
        trs.append(max(tr, 1e-12))

    atrs: List[float] = []
    for i, tr in enumerate(trs):
        if i == 0:
            atrs.append(tr)
        elif i < period:
            atrs.append(sum(trs[: i + 1]) / (i + 1))
        else:
            atrs.append((atrs[-1] * (period - 1) + tr) / period)
    return atrs


def compute_rolling_vol_percentile(
    bars: Sequence[OHLCVBar],
    atr_series: Sequence[float],
    lookback: int = 288,
) -> float:
    if not bars or not atr_series:
        return 0.5
    n = min(len(bars), len(atr_series))
    start = max(0, n - lookback)
    ratios = [(atr_series[i] / max(bars[i].close, 1e-12)) for i in range(start, n)]
    if len(ratios) < 5:
        return 0.5
    current = ratios[-1]
    le_count = sum(1 for r in ratios[:-1] if r <= current)
    return le_count / max(1, len(ratios) - 1)


# ------------------------------------------------------------------------------
# 3. V1 Pro_Brooks_2Axis 精确单周期与双轴引擎（100% 忠实复现）
# ------------------------------------------------------------------------------

def compute_tf_brooks_state_from_bars(
    bars: Sequence[OHLCVBar],
    timeframe: str,
    ema20: Optional[Sequence[float]] = None,
    atr14: Optional[Sequence[float]] = None,
) -> Optional[TimeframeBrooksState]:
    n = len(bars)
    if n < 40:
        return None
    if ema20 is None:
        ema20 = compute_ema_series([b.close for b in bars], 20)
    if atr14 is None:
        atr14 = compute_atr_series(bars, 14)
    if len(ema20) < 20 or len(atr14) < 1:
        return None

    c0 = float(bars[-1].close)
    ema0 = float(ema20[-1])
    atr0 = float(atr14[-1])
    if math.isnan(ema0) or math.isnan(atr0) or atr0 <= 0:
        return None

    lookback = 20
    net_move = c0 - float(bars[-1 - lookback].close)
    path_len = sum(
        abs(float(bars[-1 - k].close) - float(bars[-2 - k].close))
        for k in range(lookback)
    )
    er = abs(net_move) / path_len if path_len > 1e-12 else 0.0
    signed_er = net_move / path_len if path_len > 1e-12 else 0.0

    ema10 = float(ema20[-11]) if len(ema20) > 10 else float("nan")
    slope_norm = (
        max(-2.0, min(2.0, (ema0 - ema10) / atr0)) / 2.0
        if not math.isnan(ema10)
        else 0.0
    )

    dist_atr = (c0 - ema0) / atr0
    dist_norm = max(-1.0, min(1.0, dist_atr / 2.5))

    above_cnt = 0
    crosses = 0
    prev_ab: Optional[bool] = None
    for idx in range(n - lookback, n):
        ek = float(ema20[idx])
        if math.isnan(ek):
            continue
        ab = float(bars[idx].close) > ek
        if ab:
            above_cnt += 1
        if prev_ab is not None and ab != prev_ab:
            crosses += 1
        prev_ab = ab
    side_pct = above_cnt / lookback
    side_norm = (side_pct - 0.5) * 2.0

    body_sum = sum(float(bars[-1 - k].close) - float(bars[-1 - k].open) for k in range(10))
    rng_sum = sum(max(float(bars[-1 - k].high) - float(bars[-1 - k].low), 1e-12) for k in range(10))
    body_pressure = body_sum / rng_sum if rng_sum > 1e-12 else 0.0

    ov_sum = 0.0
    ov_cnt = 0
    for k in range(10):
        bk, bp = bars[-1 - k], bars[-2 - k]
        union = max(float(bk.high), float(bp.high)) - min(float(bk.low), float(bp.low))
        if union > 1e-12:
            ov_sum += (
                max(0.0, min(float(bk.high), float(bp.high)) - max(float(bk.low), float(bp.low)))
                / union
            )
            ov_cnt += 1
    overlap_10 = ov_sum / ov_cnt if ov_cnt else 0.5

    near_20 = bars[-20:]
    far_20 = bars[-40:-20]
    h_near = max(float(b.high) for b in near_20)
    h_far = max(float(b.high) for b in far_20)
    l_near = min(float(b.low) for b in near_20)
    l_far = min(float(b.low) for b in far_20)
    struct_dir = (
        1.0
        if (h_near > h_far and l_near > l_far)
        else (-1.0 if (h_near < h_far and l_near < l_far) else 0.0)
    )

    r_hi = max(h_near, h_far)
    r_lo = min(l_near, l_far)
    r_pos = (c0 - r_lo) / (r_hi - r_lo) if (r_hi - r_lo) > 1e-12 else 0.5

    gap_run = 0
    if float(bars[-1].low) > ema0:
        for k in range(min(n, len(ema20))):
            ek = float(ema20[-1 - k])
            if not math.isnan(ek) and float(bars[-1 - k].low) > ek:
                gap_run += 1
            else:
                break
    elif float(bars[-1].high) < ema0:
        for k in range(min(n, len(ema20))):
            ek = float(ema20[-1 - k])
            if not math.isnan(ek) and float(bars[-1 - k].high) < ek:
                gap_run -= 1
            else:
                break

    score = (
        0.22 * slope_norm
        + 0.18 * dist_norm
        + 0.22 * signed_er
        + 0.18 * side_norm
        + 0.12 * struct_dir
        + 0.08 * body_pressure
    )

    if er >= 0.38 and overlap_10 <= 0.45 and crosses <= 2:
        cycle = "tight_trend"
    elif er >= 0.20 and crosses <= 4 and abs(side_norm) >= 0.35:
        cycle = "broad_channel"
    elif overlap_10 >= 0.60 and er <= 0.18:
        cycle = "barbwire"
    else:
        cycle = "trading_range"

    return TimeframeBrooksState(
        timeframe=timeframe.lower(),
        close=c0,
        ema20=ema0,
        atr14=atr0,
        trend_score=round(score, 4),
        efficiency_ratio=round(er, 4),
        overlap_10=round(overlap_10, 4),
        ema_crosses_20=crosses,
        ema_side_pct_20=round(side_pct, 3),
        dist_atr=round(dist_atr, 3),
        struct_dir=struct_dir,
        range_high_40=r_hi,
        range_low_40=r_lo,
        range_pos_40=round(r_pos, 3),
        gap_run=gap_run,
        cycle=cycle,
    )


def compute_tf_brooks_state(frame: Any) -> Optional[TimeframeBrooksState]:
    """V1 原生接口兼容：从 PA_Agent KlineFrame (bars[0]=最新K1) 计算 TimeframeBrooksState。"""
    bars_desc = tuple(getattr(frame, "bars", ()) or ())
    indicators = getattr(frame, "indicators", None)
    ema_desc = tuple(getattr(indicators, "ema20", ()) or ())
    atr_desc = tuple(getattr(indicators, "atr14", ()) or ())
    tf = str(getattr(frame, "timeframe", "unknown") or "unknown").lower()

    n = len(bars_desc)
    if n < 40 or len(ema_desc) < 20 or len(atr_desc) < 1:
        return None

    bars_asc = [
        OHLCVBar(
            ts_open=int(_extract_attr(b, ("ts_open", "open_time", "timestamp", "ts", "time"), float(i))),
            open=float(b.open),
            high=float(b.high),
            low=float(b.low),
            close=float(b.close),
            volume=float(getattr(b, "volume", 0.0) or 0.0),
        )
        for i, b in enumerate(reversed(bars_desc))
    ]
    ema_asc = [float(x) for x in reversed(ema_desc)]
    atr_asc = [float(x) for x in reversed(atr_desc)]
    return compute_tf_brooks_state_from_bars(bars_asc, tf, ema20=ema_asc, atr14=atr_asc)


def evaluate_pro_brooks_background_from_states(
    c0: float,
    tf_states: Dict[str, TimeframeBrooksState],
) -> Optional[ProBrooksBackground]:
    s1h = tf_states.get("1h")
    s4h = tf_states.get("4h")
    s1d = tf_states.get("1d")
    if s1h is None:
        return None

    live_1h = (c0 - s1h.ema20) / max(s1h.atr14, 1e-12)
    live_4h = ((c0 - s4h.ema20) / max(s4h.atr14, 1e-12)) if s4h is not None else None
    live_1d = ((c0 - s1d.ema20) / max(s1d.atr14, 1e-12)) if s1d is not None else None
    pos_1h = (c0 - s1h.range_low_40) / max(s1h.range_high_40 - s1h.range_low_40, 1e-9)

    if s4h is not None and s1d is not None:
        macro_score = 0.45 * s1d.trend_score + 0.55 * s4h.trend_score
        strong_bull = macro_score >= 0.35 and (live_4h is not None and live_4h > 0.10) and (live_1d is not None and live_1d > 0.0)
        strong_bear = macro_score <= -0.35 and (live_4h is not None and live_4h < -0.10) and (live_1d is not None and live_1d < 0.0)
    elif s4h is not None:
        macro_score = s4h.trend_score
        strong_bull = macro_score >= 0.35 and (live_4h is not None and live_4h > 0.10)
        strong_bear = macro_score <= -0.35 and (live_4h is not None and live_4h < -0.10)
    else:
        macro_score = 0.0
        strong_bull = False
        strong_bear = False

    if strong_bull:
        macro_regime = "strong_bull_trend"
    elif strong_bear:
        macro_regime = "strong_bear_trend"
    else:
        macro_regime = "trading_range"

    l4_ok_long = (live_4h is None) or (live_4h > -2.2)
    l4_ok_short = (live_4h is None) or (live_4h < 2.2)

    if strong_bull and live_1h > 1.2:
        phase = "trend_breakout_momentum"
        direction = "bullish"
        directive = (
            f"【强多头突破动量】4h+1d 强多共振（macro={macro_score:+.2f}）且 1h 实时动量发力（+{live_1h:.2f} ATR），"
            "仅放行顺势 H2 二次回调信号 K 突破单，严禁逆势摸顶。"
        )
    elif strong_bear and live_1h < -1.2:
        phase = "trend_breakout_momentum"
        direction = "bearish"
        directive = (
            f"【强空头突破动量】4h+1d 强空共振（macro={macro_score:+.2f}）且 1h 实时动量发力（{live_1h:.2f} ATR），"
            "仅放行顺势 L2 二次回调信号 K 突破单，严禁逆势抄底。"
        )
    elif strong_bull or strong_bear:
        phase = "transition_conflict"
        direction = "neutral"
        directive = (
            f"【宏观趋势转折/深度回调冲突】4h+1d 偏向 {macro_regime}，但 1h 实时动量未同步（live_1h={live_1h:+.2f} ATR），"
            "实测此区域极易演化为反转陷阱，强制观望等待 1h 动量恢复。"
        )
    elif pos_1h <= 0.20 and live_1h <= -1.2 and l4_ok_long:
        phase = "tr_outer_blshs"
        direction = "bullish"
        directive = (
            f"【震荡区间下沿区】宏观非单边（macro={macro_score:+.2f}），价格触及 1h 区间底部 {pos_1h*100:.0f}% "
            f"（V9.0-FROZEN 2.0R 执行层已永久停用区间反手，仅作宏观参考）。"
        )
    elif pos_1h >= 0.80 and live_1h >= 1.2 and l4_ok_short:
        phase = "tr_outer_blshs"
        direction = "bearish"
        directive = (
            f"【震荡区间上沿区】宏观非单边（macro={macro_score:+.2f}），价格触及 1h 区间顶部 {pos_1h*100:.0f}% "
            f"（V9.0-FROZEN 2.0R 执行层已永久停用区间反手，仅作宏观参考）。"
        )
    else:
        phase = "tr_middle_chop"
        direction = "neutral"
        directive = (
            f"【震荡区间中部无优势区】宏观偏震荡（macro={macro_score:+.2f}）且处于 1h 区间 {pos_1h*100:.0f}% 位置，"
            "按 Al Brooks 区间纪律默认观望（wait），避免中部洗盘。"
        )

    return ProBrooksBackground(
        macro_regime=macro_regime,
        macro_score=round(macro_score, 4),
        actionable_phase=phase,
        actionable_direction=direction,
        live_dist_1h_atr=round(live_1h, 3),
        live_dist_4h_atr=round(live_4h, 3) if live_4h is not None else None,
        live_dist_1d_atr=round(live_1d, 3) if live_1d is not None else None,
        pos_in_1h_range=round(pos_1h, 3),
        tf_states=tf_states,
        directive_zh=directive,
    )


def evaluate_pro_brooks_background(
    exec_frame: Any,
    htf_frames: Sequence[Any],
) -> Optional[ProBrooksBackground]:
    """V1 原生接口兼容。"""
    exec_bars = tuple(getattr(exec_frame, "bars", ()) or ())
    if not exec_bars:
        return None
    c0 = float(exec_bars[0].close)

    tf_states: Dict[str, TimeframeBrooksState] = {}
    for hf in htf_frames:
        if hf is None:
            continue
        st = compute_tf_brooks_state(hf)
        if st is not None:
            tf_states[st.timeframe] = st

    if "1h" not in tf_states or "4h" not in tf_states or "1d" not in tf_states:
        return None
    return evaluate_pro_brooks_background_from_states(c0, tf_states)


def render_pro_brooks_background(bg: ProBrooksBackground) -> str:
    l4_str = f"{bg.live_dist_4h_atr:+.2f}" if bg.live_dist_4h_atr is not None else "N/A"
    l1d_str = f"{bg.live_dist_1d_atr:+.2f}" if bg.live_dist_1d_atr is not None else "N/A"
    l1h_str = f"{bg.live_dist_1h_atr:+.2f}" if bg.live_dist_1h_atr is not None else "N/A"
    lines = [
        f"### 专业级 5m 双轴周期背景诊断（{ENGINE_VERSION}，零未来函数验证）",
        f"- **宏观周期**：`{bg.macro_regime}`（加权分 `{bg.macro_score:+.3f}`；4h EMA偏离 `{l4_str} ATR`，1d EMA偏离 `{l1d_str} ATR`）",
        f"- **盘中相位**：`{bg.actionable_phase}` → **建议背景方向：`{bg.actionable_direction}`**（1h 区间位置 `{(bg.pos_in_1h_range or 0)*100:.0f}%`，1h EMA偏离 `{l1h_str} ATR`）",
    ]
    for tf in ("1d", "4h", "1h"):
        st = bg.tf_states.get(tf)
        if st:
            lines.append(
                f"  - `{tf}`：周期=`{st.cycle}`，趋势分=`{st.trend_score:+.2f}`，效率比 ER=`{st.efficiency_ratio:.2f}`，"
                f"重叠=`{st.overlap_10:.2f}`，20棒穿EMA=`{st.ema_crosses_20}`次，区间=[{st.range_low_40:.1f}, {st.range_high_40:.1f}]"
            )
    lines.append(f"- **执行指引**：{bg.directive_zh}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# 4. 辅助几何特征（5m 铁丝网、尖峰、15m 真飞刀、8 态周期映射）
# ------------------------------------------------------------------------------

def compute_overlap_ratio(bars: Sequence[OHLCVBar]) -> float:
    if len(bars) < 2:
        return 0.5
    ratios: List[float] = []
    for i in range(1, len(bars)):
        b1, b2 = bars[i - 1], bars[i]
        inter = max(0.0, min(b1.high, b2.high) - max(b1.low, b2.low))
        union = max(b1.high, b2.high) - min(b1.low, b2.low)
        ratios.append((inter / union) if union > 1e-12 else 1.0)
    return sum(ratios) / len(ratios)


def compute_efficiency_ratio(bars: Sequence[OHLCVBar]) -> float:
    if len(bars) < 2:
        return 0.0
    net_move = abs(bars[-1].close - bars[0].open)
    total_range = sum(max(b.range, 1e-12) for b in bars)
    return min(1.0, net_move / max(total_range, 1e-12))


def detect_barbwire(
    bars: Sequence[OHLCVBar],
    ema20: Sequence[float],
    atr14: Sequence[float],
) -> bool:
    if len(bars) < 6:
        return False
    win = bars[-6:]
    win_ema = ema20[-6:]
    cur_atr = max(atr14[-1], 1e-12)
    ov = compute_overlap_ratio(win)
    doji_cnt = sum(1 for b in win if b.body_ratio <= 0.40)
    touch_ema_cnt = sum(
        1 for b, e in zip(win, win_ema)
        if (b.low - 0.15 * cur_atr) <= e <= (b.high + 0.15 * cur_atr)
    )
    box_height = max(b.high for b in win) - min(b.low for b in win)
    return ov >= 0.62 and doji_cnt >= 3 and touch_ema_cnt >= 3 and box_height <= 2.4 * cur_atr


def detect_recent_spike(
    bars: Sequence[OHLCVBar],
    atr14: Sequence[float],
) -> Tuple[bool, str, bool]:
    if len(bars) < 5:
        return False, "neutral", False

    for idx in (-1, -2):
        b = bars[idx]
        a = max(atr14[idx], 1e-12)
        if b.range >= 1.9 * a and b.body_ratio >= 0.58:
            if b.is_bull and b.close_pos >= 0.72:
                if idx == -2 and bars[-1].is_bear and bars[-1].body >= 0.60 * b.body:
                    continue
                return True, "bullish", False
            if b.is_bear and b.close_pos <= 0.28:
                if idx == -2 and bars[-1].is_bull and bars[-1].body >= 0.60 * b.body:
                    continue
                return True, "bearish", False

    win = bars[-5:]
    win_atr = atr14[-5:]
    bull_trend = sum(
        1 for b, a in zip(win, win_atr)
        if b.is_bull and b.body_ratio >= 0.50 and b.close_pos >= 0.68 and b.range >= 0.75 * max(a, 1e-12)
    )
    bear_trend = sum(
        1 for b, a in zip(win, win_atr)
        if b.is_bear and b.body_ratio >= 0.50 and b.close_pos <= 0.32 and b.range >= 0.75 * max(a, 1e-12)
    )
    ov = compute_overlap_ratio(win)
    eff = compute_efficiency_ratio(win)

    if bull_trend >= 3 and ov <= 0.44 and eff >= 0.42:
        return True, "bullish", False
    if bear_trend >= 3 and ov <= 0.44 and eff >= 0.42:
        return True, "bearish", False

    cur_atr = max(atr14[-1], 1e-12)
    net_move = win[-1].close - win[0].open
    bull_micro = all(
        win[i].low >= win[i - 1].low - 0.08 * max(win_atr[i], 1e-12)
        for i in range(1, len(win))
    )
    bear_micro = all(
        win[i].high <= win[i - 1].high + 0.08 * max(win_atr[i], 1e-12)
        for i in range(1, len(win))
    )
    if bull_micro and net_move >= 1.4 * cur_atr and eff >= 0.36:
        return True, "bullish", True
    if bear_micro and net_move <= -1.4 * cur_atr and eff >= 0.36:
        return True, "bearish", True

    return False, "neutral", False


def _count_consecutive_strong_bars(
    bars: Sequence[OHLCVBar],
    atr14: Sequence[float],
) -> Tuple[int, int]:
    n = len(bars)
    bull_cnt = 0
    for i in range(n - 1, max(-1, n - 7), -1):
        b = bars[i]
        a = max(atr14[i], 1e-12)
        if b.is_bull and b.body_ratio >= 0.50 and b.close_pos >= 0.68 and b.range >= 0.80 * a:
            bull_cnt += 1
        else:
            break

    bear_cnt = 0
    for i in range(n - 1, max(-1, n - 7), -1):
        b = bars[i]
        a = max(atr14[i], 1e-12)
        if b.is_bear and b.body_ratio >= 0.50 and b.close_pos <= 0.32 and b.range >= 0.80 * a:
            bear_cnt += 1
        else:
            break

    return bull_cnt, bear_cnt


def _map_v1_state_to_8_state(
    v1: Optional[TimeframeBrooksState],
    has_spike: bool,
    is_micro: bool,
    is_bw: bool,
) -> Tuple[str, str]:
    if is_bw or (v1 is not None and v1.cycle == "barbwire"):
        return CYCLE_EXTREME_TR, REGIME_TRADING_RANGE
    if has_spike:
        return (CYCLE_MICRO_CHANNEL if is_micro else CYCLE_SPIKE), REGIME_STRONG_TREND
    if v1 is None:
        return CYCLE_TRADING_RANGE, REGIME_TRADING_RANGE

    if v1.cycle == "tight_trend":
        return CYCLE_TIGHT_CHANNEL, REGIME_STRONG_TREND
    if v1.cycle == "broad_channel":
        if abs(v1.trend_score) >= 0.45 and v1.ema_crosses_20 <= 2:
            return CYCLE_NORMAL_CHANNEL, REGIME_NORMAL_TREND
        return CYCLE_BROAD_CHANNEL, REGIME_BROAD_CHANNEL
    if abs(v1.trend_score) >= 0.25 and v1.struct_dir != 0.0:
        return CYCLE_TRENDING_TR, REGIME_BROAD_CHANNEL
    return CYCLE_TRADING_RANGE, REGIME_TRADING_RANGE


def _compute_cycle_probabilities(cycle: str, location: RangeLocation) -> Dict[str, float]:
    base_matrix: Dict[str, Dict[str, float]] = {
        CYCLE_SPIKE: {
            CYCLE_SPIKE: 0.24, CYCLE_MICRO_CHANNEL: 0.22, CYCLE_TIGHT_CHANNEL: 0.28,
            CYCLE_NORMAL_CHANNEL: 0.14, CYCLE_BROAD_CHANNEL: 0.05,
            CYCLE_TRENDING_TR: 0.03, CYCLE_TRADING_RANGE: 0.03, CYCLE_EXTREME_TR: 0.01,
        },
        CYCLE_MICRO_CHANNEL: {
            CYCLE_SPIKE: 0.12, CYCLE_MICRO_CHANNEL: 0.28, CYCLE_TIGHT_CHANNEL: 0.34,
            CYCLE_NORMAL_CHANNEL: 0.14, CYCLE_BROAD_CHANNEL: 0.06,
            CYCLE_TRENDING_TR: 0.03, CYCLE_TRADING_RANGE: 0.02, CYCLE_EXTREME_TR: 0.01,
        },
        CYCLE_TIGHT_CHANNEL: {
            CYCLE_SPIKE: 0.08, CYCLE_MICRO_CHANNEL: 0.10, CYCLE_TIGHT_CHANNEL: 0.38,
            CYCLE_NORMAL_CHANNEL: 0.24, CYCLE_BROAD_CHANNEL: 0.10,
            CYCLE_TRENDING_TR: 0.05, CYCLE_TRADING_RANGE: 0.04, CYCLE_EXTREME_TR: 0.01,
        },
        CYCLE_NORMAL_CHANNEL: {
            CYCLE_SPIKE: 0.06, CYCLE_MICRO_CHANNEL: 0.04, CYCLE_TIGHT_CHANNEL: 0.12,
            CYCLE_NORMAL_CHANNEL: 0.36, CYCLE_BROAD_CHANNEL: 0.22,
            CYCLE_TRENDING_TR: 0.10, CYCLE_TRADING_RANGE: 0.08, CYCLE_EXTREME_TR: 0.02,
        },
        CYCLE_BROAD_CHANNEL: {
            CYCLE_SPIKE: 0.05, CYCLE_MICRO_CHANNEL: 0.02, CYCLE_TIGHT_CHANNEL: 0.05,
            CYCLE_NORMAL_CHANNEL: 0.12, CYCLE_BROAD_CHANNEL: 0.34,
            CYCLE_TRENDING_TR: 0.16, CYCLE_TRADING_RANGE: 0.22, CYCLE_EXTREME_TR: 0.04,
        },
        CYCLE_TRENDING_TR: {
            CYCLE_SPIKE: 0.07, CYCLE_MICRO_CHANNEL: 0.02, CYCLE_TIGHT_CHANNEL: 0.05,
            CYCLE_NORMAL_CHANNEL: 0.10, CYCLE_BROAD_CHANNEL: 0.18,
            CYCLE_TRENDING_TR: 0.28, CYCLE_TRADING_RANGE: 0.24, CYCLE_EXTREME_TR: 0.06,
        },
        CYCLE_TRADING_RANGE: {
            CYCLE_SPIKE: 0.12, CYCLE_MICRO_CHANNEL: 0.03, CYCLE_TIGHT_CHANNEL: 0.05,
            CYCLE_NORMAL_CHANNEL: 0.06, CYCLE_BROAD_CHANNEL: 0.12,
            CYCLE_TRENDING_TR: 0.12, CYCLE_TRADING_RANGE: 0.38, CYCLE_EXTREME_TR: 0.12,
        },
        CYCLE_EXTREME_TR: {
            CYCLE_SPIKE: 0.16, CYCLE_MICRO_CHANNEL: 0.03, CYCLE_TIGHT_CHANNEL: 0.04,
            CYCLE_NORMAL_CHANNEL: 0.04, CYCLE_BROAD_CHANNEL: 0.08,
            CYCLE_TRENDING_TR: 0.10, CYCLE_TRADING_RANGE: 0.25, CYCLE_EXTREME_TR: 0.30,
        },
    }
    probs = dict(base_matrix.get(cycle, base_matrix[CYCLE_TRADING_RANGE]))
    if cycle in (CYCLE_TRADING_RANGE, CYCLE_EXTREME_TR) and (
        location.at_top_edge or location.at_bottom_edge
    ):
        probs[CYCLE_SPIKE] += 0.06
        probs[CYCLE_TRADING_RANGE] += 0.06
    total = sum(probs.values())
    return {k: round(v / max(total, 1e-12), 4) for k, v in probs.items()}


# ------------------------------------------------------------------------------
# 5. 单周期快照入口
# ------------------------------------------------------------------------------

def analyze_timeframe_cycle(
    raw_bars: Sequence[Any],
    timeframe: str,
    prev_state: Optional[TimeframeCycleSnapshot] = None,
    vol_lookback: int = 288,
) -> TimeframeCycleSnapshot:
    bars = normalize_bars_chronological(raw_bars)
    if not bars:
        raise ValueError(f"Empty bars provided for timeframe={timeframe}")

    closes = [b.close for b in bars]
    ema20 = compute_ema_series(closes, 20)
    atr14 = compute_atr_series(bars, 14)

    cur_bar = bars[-1]
    cur_close = cur_bar.close
    cur_ema = ema20[-1]
    cur_atr = max(atr14[-1], 1e-12)
    atr_pct = cur_atr / max(cur_close, 1e-12)
    vol_pct = compute_rolling_vol_percentile(bars, atr14, lookback=vol_lookback)

    v1 = compute_tf_brooks_state_from_bars(bars, timeframe, ema20=ema20, atr14=atr14)
    is_bw = detect_barbwire(bars, ema20, atr14)
    has_spike, spike_dir, is_micro = detect_recent_spike(bars, atr14)
    consec_bull, consec_bear = _count_consecutive_strong_bars(bars, atr14)

    win40 = bars[-40:] if len(bars) >= 40 else bars
    r_hi = v1.range_high_40 if v1 else max(b.high for b in win40)
    r_lo = v1.range_low_40 if v1 else min(b.low for b in win40)
    r_w = max(r_hi - r_lo, 1e-12)
    pos = max(0.0, min(1.0, (cur_close - r_lo) / r_w))
    zone = "upper_third" if pos >= 0.67 else ("lower_third" if pos <= 0.33 else "middle_third")
    location = RangeLocation(
        range_high=r_hi,
        range_low=r_lo,
        position_0_1=round(pos, 4),
        zone=zone,
        at_top_edge=(pos >= 0.80),
        at_bottom_edge=(pos <= 0.20),
        range_width_atr=round(r_w / cur_atr, 2),
    )

    ema_dist_atr = (cur_close - cur_ema) / cur_atr
    ema_rel = "above" if ema_dist_atr >= 0.20 else ("below" if ema_dist_atr <= -0.20 else "straddling")

    v1_score = v1.trend_score if v1 else 0.0
    ai_score = round(v1_score * 5.0, 3)
    if v1_score >= 0.35:
        ai_dir = "bullish"
    elif v1_score <= -0.35:
        ai_dir = "bearish"
    else:
        ai_dir = "neutral"

    cycle_pos, regime_grp = _map_v1_state_to_8_state(v1, has_spike, is_micro, is_bw)
    if regime_grp == REGIME_TRADING_RANGE and not has_spike:
        ai_dir = "neutral"

    if (
        prev_state is not None
        and prev_state.always_in == ai_dir
        and prev_state.regime_group == regime_grp
    ):
        bars_in_regime = prev_state.bars_in_regime + 1
    else:
        bars_in_regime = 1

    ov_fast = v1.overlap_10 if v1 else compute_overlap_ratio(bars[-11:])
    ov_slow = compute_overlap_ratio(bars[-24:] if len(bars) >= 24 else bars)
    eff_fast = v1.efficiency_ratio if v1 else compute_efficiency_ratio(bars[-12:])
    eff_slow = compute_efficiency_ratio(bars[-24:] if len(bars) >= 24 else bars)
    ema_side_ratio_20 = round(((v1.ema_side_pct_20 - 0.5) * 2.0) if v1 else 0.0, 3)
    ema_cross_20 = v1.ema_crosses_20 if v1 else 0
    swing_struct = (
        "hh_hl"
        if (v1 and v1.struct_dir > 0)
        else ("ll_lh" if (v1 and v1.struct_dir < 0) else "mixed")
    )

    climax = ClimaxAssessment(
        is_climax=(abs(ema_dist_atr) >= 4.0),
        direction=("bullish" if ema_dist_atr >= 4.0 else ("bearish" if ema_dist_atr <= -4.0 else "neutral")),
        severity=min(1.0, max(0.0, (abs(ema_dist_atr) - 3.0) * 0.4)),
        ema_dist_atr=round(ema_dist_atr, 2),
        consecutive_trend_bars=max(consec_bull, consec_bear),
    )

    probs = _compute_cycle_probabilities(cycle_pos, location)
    carried_cooldown = (
        dict(prev_state.last_signal_ts_by_side)
        if prev_state is not None and prev_state.last_signal_ts_by_side
        else {"long": 0, "short": 0}
    )

    notes: List[str] = []
    if is_bw:
        notes.append("检测到铁丝网(Barbwire)")
    if has_spike:
        notes.append(f"近期存在{spike_dir}向尖峰")

    return TimeframeCycleSnapshot(
        timeframe=timeframe.lower(),
        bar_count=len(bars),
        last_ts_open=cur_bar.ts_open,
        last_close=cur_close,
        ema20=round(cur_ema, 6),
        atr14=round(cur_atr, 6),
        atr_pct=round(atr_pct, 6),
        vol_percentile=round(vol_pct, 4),
        cycle_position=cycle_pos,
        regime_group=regime_grp,
        always_in=ai_dir,
        always_in_score=ai_score,
        ema20_relation=ema_rel,
        is_barbwire=is_bw,
        has_recent_spike=has_spike,
        spike_direction=spike_dir,
        bars_in_regime=bars_in_regime,
        overlap_ratio_fast=round(ov_fast, 3),
        overlap_ratio_slow=round(ov_slow, 3),
        efficiency_ratio_fast=round(eff_fast, 3),
        efficiency_ratio_slow=round(eff_slow, 3),
        ema_side_ratio_20=ema_side_ratio_20,
        ema_cross_count_20=ema_cross_20,
        pullback_depth=0.30,
        swing_structure=swing_struct,
        v1_trend_score=v1_score,
        v1_cycle=v1.cycle if v1 else "trading_range",
        v1_gap_run=v1.gap_run if v1 else 0,
        ema_dist_atr=round(ema_dist_atr, 3),
        last_bar_close_pos=round(cur_bar.close_pos, 3),
        last_bar_body_ratio=round(cur_bar.body_ratio, 3),
        last_bar_range_atr=round(cur_bar.range / cur_atr, 3),
        last_bar_is_bull=cur_bar.is_bull,
        last_bar_is_bear=cur_bar.is_bear,
        consecutive_strong_bull_bars=consec_bull,
        consecutive_strong_bear_bars=consec_bear,
        last_signal_ts_by_side=carried_cooldown,
        location=location,
        climax=climax,
        cycle_probabilities=probs,
        notes=notes,
    )


# ------------------------------------------------------------------------------
# 6. 15m 真飞刀闸门 & V9.0-FROZEN 生产多周期综合引擎
# ------------------------------------------------------------------------------

def _is_15m_opposing_knife(s_15m: Optional[TimeframeCycleSnapshot], side: str) -> bool:
    """15m 真反向飞刀闸门：不误杀单根正常回调棒，仅拦截强反向尖峰/连续强反向棒/巨型意外棒。"""
    if s_15m is None:
        return False

    if side == "long":
        if s_15m.regime_group == REGIME_STRONG_TREND and s_15m.always_in == "bearish":
            return True
        if s_15m.has_recent_spike and s_15m.spike_direction == "bearish":
            return True
        if s_15m.consecutive_strong_bear_bars >= 2:
            return True
        if (
            s_15m.last_bar_is_bear
            and s_15m.last_bar_range_atr >= 1.85
            and s_15m.last_bar_body_ratio >= 0.58
            and s_15m.last_bar_close_pos <= 0.25
        ):
            return True
    else:
        if s_15m.regime_group == REGIME_STRONG_TREND and s_15m.always_in == "bullish":
            return True
        if s_15m.has_recent_spike and s_15m.spike_direction == "bullish":
            return True
        if s_15m.consecutive_strong_bull_bars >= 2:
            return True
        if (
            s_15m.last_bar_is_bull
            and s_15m.last_bar_range_atr >= 1.85
            and s_15m.last_bar_body_ratio >= 0.58
            and s_15m.last_bar_close_pos >= 0.75
        ):
            return True
    return False


def synthesize_mtf_context(
    frames_by_tf: Dict[str, Sequence[Any]],
    exec_timeframe: str = "5m",
    exec_close_ms: Optional[int] = None,
    prev_snapshots: Optional[Dict[str, TimeframeCycleSnapshot]] = None,
    execution_mode: str = EXEC_MODE_H2L2_PURE,
) -> BrooksMTFContext:
    """
    V9.0-FROZEN 生产多周期综合引擎：
    - 背景诊断层（playbook & primary_direction）：100% 保真 V1 `Pro_Brooks_2Axis` 双轴内核；
    - 执行路由层（allowed_setups）：唯一放行经双期双费率验证的 `h2l2_mtf`；
    - 永久停用负期望的 `breakout_pullback`、`failed_bo_fade` 与 `ii_inside_bar`。
    """
    if exec_timeframe not in frames_by_tf or not frames_by_tf[exec_timeframe]:
        raise ValueError(f"Execution timeframe '{exec_timeframe}' is missing or empty")

    # 封板版统一锁定为 h2l2_pure（接受旧调用传参以保持向后兼容）
    _ = execution_mode
    mode = EXEC_MODE_H2L2_PURE

    exec_bars = normalize_bars_chronological(frames_by_tf[exec_timeframe])
    exec_tf_ms = TF_DURATION_MS[exec_timeframe]
    if exec_close_ms is None:
        exec_close_ms = exec_bars[-1].ts_open + exec_tf_ms

    prev_map = prev_snapshots or {}
    snapshots: Dict[str, TimeframeCycleSnapshot] = {}
    v1_states: Dict[str, TimeframeBrooksState] = {}

    snapshots[exec_timeframe] = analyze_timeframe_cycle(
        exec_bars,
        timeframe=exec_timeframe,
        prev_state=prev_map.get(exec_timeframe),
    )

    for tf, raw in frames_by_tf.items():
        if tf == exec_timeframe or not raw:
            continue
        aligned = align_htf_bars_no_lookahead(raw, tf, exec_close_ms)
        if len(aligned) >= 10:
            snapshots[tf] = analyze_timeframe_cycle(
                aligned,
                timeframe=tf,
                prev_state=prev_map.get(tf),
            )
            st = compute_tf_brooks_state_from_bars(aligned, tf)
            if st is not None:
                v1_states[tf.lower()] = st

    s_exec = snapshots[exec_timeframe]
    s_15m = snapshots.get("15m")
    c0 = exec_bars[-1].close

    pro_bg = evaluate_pro_brooks_background_from_states(c0, v1_states)

    warnings: List[str] = []
    veto_reasons: List[str] = []
    allowed: Dict[str, List[str]] = {"long": [], "short": []}
    confidence_cap = 88
    conflict = False

    if pro_bg is None:
        playbook = PLAYBOOK_WAIT
        primary_direction = "neutral"
        macro_bias = "neutral"
        veto_reasons.append("高周期已收盘K线不足40根，V1双轴背景未就绪，观望")
    else:
        if pro_bg.macro_regime == "strong_bull_trend":
            macro_bias = "bullish"
        elif pro_bg.macro_regime == "strong_bear_trend":
            macro_bias = "bearish"
        else:
            macro_bias = "neutral"

        primary_direction = pro_bg.actionable_direction

        if pro_bg.actionable_phase == "trend_breakout_momentum" and primary_direction in ("bullish", "bearish"):
            playbook = PLAYBOOK_TREND_FOLLOW
            side = "long" if primary_direction == "bullish" else "short"
            allowed[side].append("h2l2_mtf")

        elif pro_bg.actionable_phase == "tr_outer_blshs" and primary_direction in ("bullish", "bearish"):
            playbook = PLAYBOOK_RANGE_FADE
            veto_reasons.append("V9.0-FROZEN 生产策略：2.0R框架永久停用区间反手，观望等待趋势动量")

        elif pro_bg.actionable_phase == "transition_conflict":
            playbook = PLAYBOOK_WAIT
            primary_direction = "neutral"
            conflict = True
            confidence_cap = 55
            veto_reasons.append(
                f"V1转折冲突区(macro={pro_bg.macro_regime}, live_1h={pro_bg.live_dist_1h_atr:+.2f}ATR)，观望防陷阱"
            )
        else:
            playbook = PLAYBOOK_WAIT
            primary_direction = "neutral"
            veto_reasons.append(
                f"V1区间中段无优势区(pos_1h={(pro_bg.pos_in_1h_range or 0.5):.0%}, "
                f"live_1h={(pro_bg.live_dist_1h_atr or 0.0):+.2f}ATR)，观望"
            )

    # 执行层安全闸门（仅过滤 allowed_setups，绝不污染背景层 primary_direction）
    if s_exec.is_barbwire and (allowed["long"] or allowed["short"]):
        allowed = {"long": [], "short": []}
        confidence_cap = min(confidence_cap, 40)
        veto_reasons.append(f"{exec_timeframe}处于铁丝网(Barbwire)，拦截微观开单")

    for side in ("long", "short"):
        if allowed[side] and _is_15m_opposing_knife(s_15m, side):
            allowed[side] = []
            veto_reasons.append(f"15m出现反向强飞刀/极端突破棒，拦截5m {side} 信号")

    if s_exec.has_recent_spike:
        if s_exec.spike_direction == "bearish" and "h2l2_mtf" in allowed["long"]:
            allowed["long"].remove("h2l2_mtf")
            warnings.append("5m刚出现空头强尖峰，暂缓H2多单")
        elif s_exec.spike_direction == "bullish" and "h2l2_mtf" in allowed["short"]:
            allowed["short"].remove("h2l2_mtf")
            warnings.append("5m刚出现多头强尖峰，暂缓L2空单")

    if (
        primary_direction != "neutral"
        and s_exec.always_in != "neutral"
        and s_exec.always_in != primary_direction
    ):
        conflict = True
        confidence_cap = min(confidence_cap, 65)
        warnings.append(f"执行层({exec_timeframe}={s_exec.always_in})与双轴背景({primary_direction})短暂逆向")

    immediate_15m_gate = s_15m.always_in if s_15m else s_exec.always_in

    return BrooksMTFContext(
        exec_timeframe=exec_timeframe,
        exec_close_ms=exec_close_ms,
        playbook=playbook,
        primary_direction=primary_direction,
        macro_bias=macro_bias,
        immediate_15m_gate=immediate_15m_gate,
        conflict=conflict,
        confidence_cap=confidence_cap,
        engine_version=ENGINE_VERSION,
        execution_mode=mode,
        pro_background=pro_bg,
        snapshots=snapshots,
        allowed_setups=allowed,
        veto_reasons=veto_reasons,
        warnings=warnings,
    )


def format_mtf_context_for_prompt(ctx: BrooksMTFContext) -> str:
    lines: List[str] = []
    if ctx.pro_background is not None:
        lines.append(render_pro_brooks_background(ctx.pro_background))
        lines.append("")
    lines.extend([
        f"【{ENGINE_VERSION} 纯突破单顺势执行路由摘要 (mode={ctx.execution_mode})】",
        f"- 操作剧本: {ctx.playbook} | 双轴背景方向: {ctx.primary_direction} | "
        f"宏观周期: {ctx.macro_bias} | 15m状态: {ctx.immediate_15m_gate}",
        f"- 路由放行(Stop Order Only): 多头={ctx.allowed_setups['long'] or ['无']} | 空头={ctx.allowed_setups['short'] or ['无']}",
    ])
    if ctx.veto_reasons:
        lines.append("- 硬拦截项: " + "；".join(ctx.veto_reasons))
    if ctx.warnings:
        lines.append("- 风险提示: " + "；".join(ctx.warnings))
    return "\n".join(lines)
