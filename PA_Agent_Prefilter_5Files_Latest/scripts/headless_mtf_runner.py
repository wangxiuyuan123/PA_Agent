#!/usr/bin/env python3
"""Headless TradingView-only Multi-Timeframe (MTF) Price Action Runner.

Zero-GUI CLI entry point for running PA_Agent's upgraded Brooks MTF engine
(1d + 4h macro context -> 15m/5m execution timeframe) on local TradingView CSV
history or future live TradingView feeds.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.indicators.atr import atr_full
from pa_agent.indicators.ema import ema_full
from pa_agent.ai.kline_features import compute_kline_geometry_features
from pa_agent.ai.market_features import compute_simple_market_features
from pa_agent.ai.signal_bar_prefilter import evaluate_5m_signal_bar_prefilter
from pa_agent.ai.trend_context import (
    EMA_SLOPE_LOOKBACK,
    build_trend_context,
    render_three_window_summary,
    _direction_vote_on_slice,
    _score_to_direction,
)


def load_tv_csv(csv_path: Path) -> list[KlineBar]:
    bars: list[KlineBar] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bars.append(
                KlineBar(
                    seq=1,
                    ts_open=float(row["timestamp_ms"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                    amount=float(row.get("quote_volume") or 0.0),
                    closed=True,
                )
            )
    return bars


def build_frame(bars_asc: list[KlineBar], symbol: str, tf: str, n: int = 100) -> KlineFrame:
    win = bars_asc[-(n + 50) :]
    ema20 = ema_full([b.close for b in win], period=20)
    atr14 = atr_full([b.high for b in win], [b.low for b in win], [b.close for b in win], period=14)
    bars_desc = list(reversed(win[-n:]))
    reseq = tuple(
        KlineBar(
            seq=i + 1,
            ts_open=b.ts_open,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            amount=b.amount,
            closed=True,
        )
        for i, b in enumerate(bars_desc)
    )
    return KlineFrame(
        symbol=symbol,
        timeframe=tf,
        bars=reseq,
        indicators=IndicatorBundle(
            ema20=tuple(reversed(ema20[-n:])),
            atr14=tuple(reversed(atr14[-n:])),
        ),
        snapshot_ts_local_ms=int(reseq[0].ts_open),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PA_Agent Headless MTF Brooks Runner (TradingView-only)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "btcusdt_2026")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--exec-tf", default="5m", choices=["5m", "15m", "1h"])
    parser.add_argument("--htf", nargs="+", default=["1h", "4h", "1d"])
    parser.add_argument("--bars", type=int, default=100)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    exec_bars = load_tv_csv(args.data_dir / f"{args.symbol}_{args.exec_tf}_2026.csv")
    exec_frame = build_frame(exec_bars, args.symbol, args.exec_tf, n=args.bars)

    htf_frames = []
    for tf in args.htf:
        p = args.data_dir / f"{args.symbol}_{tf}_2026.csv"
        if p.exists():
            htf_frames.append(build_frame(load_tv_csv(p), args.symbol, tf, n=args.bars))

    score, desc = _direction_vote_on_slice(
        exec_frame.bars[:40],
        exec_frame.indicators.ema20[:40],
        exec_frame.indicators.atr14[0],
        window=40,
        slope_lookback=EMA_SLOPE_LOOKBACK,
    )
    rec_dir = _score_to_direction(score)
    trend_ctx = build_trend_context(exec_frame, rec_dir, htf_frames=htf_frames)
    prefilter = evaluate_5m_signal_bar_prefilter(exec_frame, htf_frames=htf_frames)
    mf = compute_simple_market_features(exec_frame)
    kf = compute_kline_geometry_features(exec_frame)

    k1 = exec_frame.bars[0]
    k1_utc = dt.datetime.fromtimestamp(k1.ts_open / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    report = {
        "symbol": args.symbol,
        "source": "TradingView (BINANCE:BTCUSDT)",
        "exec_timeframe": args.exec_tf,
        "htf_timeframes": args.htf,
        "latest_closed_bar_utc": k1_utc,
        "close": k1.close,
        "ema20": round(exec_frame.indicators.ema20[0], 2),
        "atr14": round(exec_frame.indicators.atr14[0], 2),
        "recent_vote": desc,
        "trend_context": trend_ctx,
        "market_features": {
            "zone": mf.zone,
            "price_position": mf.price_position,
            "range_high": mf.range_high,
            "range_low": mf.range_low,
            "swing_structure": mf.swing_structure,
            "barbwire_candidate": mf.barbwire_candidate,
            "breakout_quality": mf.breakout_quality,
            "mm_as_tp_ok": mf.mm_as_tp_ok,
            "scale_conflict": mf.scale_conflict,
            "hl_count": mf.hl_count,
            "supports": list(mf.supports),
            "resistances": list(mf.resistances),
        },
        "k1_geometry": {
            "bar_type": kf[0].bar_type,
            "body_ratio": kf[0].body_ratio,
            "close_position": kf[0].close_position,
            "range_atr_ratio": kf[0].range_atr_ratio,
        },
        "prefilter": {
            "should_call_llm": prefilter.should_call_llm,
            "skip_reason": prefilter.skip_reason,
            "candidate_setup": prefilter.candidate_setup,
            "candidate_direction": prefilter.candidate_direction,
            "stop_trigger_price": prefilter.stop_trigger_price,
            "min_stop_price": prefilter.min_stop_price,
            "partial_be_price": prefilter.partial_be_price,
            "target_price": prefilter.target_price,
        },
        "mtf_prompt_block": render_three_window_summary(exec_frame, trend_ctx),
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(report["mtf_prompt_block"])
    print(f"\n[Pre-Filter] call_llm={prefilter.should_call_llm} | setup={prefilter.candidate_setup} | reason={prefilter.skip_reason}")
    print(f"[Headless MTF OK] {args.symbol} {args.exec_tf} @ {k1_utc} | close={k1.close:.2f} | "
          f"bg={trend_ctx['background_direction']} ({trend_ctx['background_source']}) | "
          f"zone={mf.zone} | scale_conflict={mf.scale_conflict}")


if __name__ == "__main__":
    main()
