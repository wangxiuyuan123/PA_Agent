"""Trading decision stance profiles for Stage 2 prompt injection (Signal-Bar Stop-Order-Only)."""
from __future__ import annotations

from typing import Literal

DecisionStance = Literal["conservative", "balanced", "aggressive", "extreme_aggressive"]

STANCE_LABELS_ZH: dict[str, str] = {
    "conservative": "保守",
    "balanced": "均衡",
    "aggressive": "激进",
    "extreme_aggressive": "极度激进",
}

_STANCE_ALIASES: dict[str, DecisionStance] = {
    "conservative": "conservative",
    "保守": "conservative",
    "balanced": "balanced",
    "均衡": "balanced",
    "aggressive": "aggressive",
    "激进": "aggressive",
    "extreme_aggressive": "extreme_aggressive",
    "extreme": "extreme_aggressive",
    "极度激进": "extreme_aggressive",
}


def normalize_stance(value: str | None) -> DecisionStance:
    """Coerce settings/UI value to a known stance id."""
    if not value:
        return "conservative"
    key = str(value).strip().lower()
    if key in _STANCE_ALIASES:
        return _STANCE_ALIASES[key]
    raw = str(value).strip()
    if raw in _STANCE_ALIASES:
        return _STANCE_ALIASES[raw]
    return "conservative"


def stance_label_zh(stance: str | None) -> str:
    """Return Chinese label for UI."""
    return STANCE_LABELS_ZH.get(normalize_stance(stance), "保守")


def build_decision_stance_guidance(stance: str | None) -> str:
    """Return Stage-2-only guidance block for the current trading stance (Signal-Bar Stop-Order-Only)."""
    normalized = normalize_stance(stance)
    label = stance_label_zh(normalized)

    common_rules = (
        "通用约束（各档都必须严格遵守）：\n"
        "- 仍必须完整输出 decision_trace，按 §9–§11、§14 走适用节点，不得伪造 trace。\n"
        "- **信号 K 突破单铁律（Signal-Bar Stop-Order Only）**：本系统**彻底禁用一切限价挂单、市价单与 §9.0P 计划型挂单**。\n"
        "  所有开单都**必须**基于已收盘的清晰强信号 K（`signal_bar.bar` 非空、`signal_bar.quality` 必须为 strong/good，严禁 weak/invalid），\n"
        "  且 `order_type` 只能为「突破单」（做多入场价严格高于信号 K 最高点 1 tick，做空入场价严格低于信号 K 最低点 1 tick）。\n"
        "  无合格信号 K 时，§9.0 判「否」并直接输出 `order_type=不下单`，禁止改挂限价单。\n"
        "- **定价（Al Brooks 交易者方程）**：先定信号 K 突破入场 `entry`、波段结构失效 `stop`（5m 下宽度 ≥ 2.2 ATR）与结构目标 `TP1/TP2`，\n"
        "  严禁为凑盈亏比破坏结构止损或强行扩宽止损。波段/反转方案优先保持 RR ≥ 1.5（推荐 +1.2R 平半仓推保本、目标 +2.4R）；\n"
        "  所有方案必须满足 §10.3 交易者方程（胜率 × 回报 > 败率 × 风险）。\n"
        "- **5m 波动率三档路由**：`ATR/close < 0.25%` 强制观望；`0.25%–0.32%` 仅做高潮假突破反转信号 K 突破单；\n"
        "  `≥ 0.32%` 仅做顺 `1h+4h` 的 H2/L2 二次回调或突破回踩信号 K 突破单。\n"
        "- **direction=neutral（震荡区间 BLSHS）**：仅在区间上沿阻力区出现强阴反转信号 K 时允许做空突破单，\n"
        "  或在区间下沿支撑区出现强阳反转信号 K 时允许做多突破单；区间中部无清晰信号 K 一律观望。\n"
        "- **方案连续性**：若上一轮可执行方案未失效，默认 wait；同结构位 3 根内禁止反手（出现单棒巨型意外棒时可豁免）。\n"
        "- 完成 10.3 后必须在 decision 中填写 `estimated_win_rate`（0–100）与 `estimated_win_rate_reasoning`；\n"
        "  `order_type=不下单` 时 `estimated_win_rate` 必须为 null。\n"
        "- **decision 与 trace/terminal 必须一致**：10.3=否、terminal.outcome 为 wait/reject、或 §14 判「是」时，\n"
        "  `decision.order_type` 必须为「不下单」，所有价格与依据字段为 null。\n"
    )

    if normalized == "conservative":
        profile = (
            "【保守】= 严选高质量信号 K 突破单。\n"
            "- §9 入场：仅接受形态饱满、收盘贴近极值、与高周期背景共振的强信号 K 突破单；次优/模糊信号一律不下单。\n"
            "- §10：结构止损清晰且 10.3 交易者方程显著为正，边际情况判「否」。\n"
            "- §14：从严扫描；有疑虑即不下单。\n"
            "- trade_confidence：低于 60 或结构存在明显歧义时，优先 `order_type=不下单`。\n"
        )
    elif normalized == "balanced":
        profile = (
            "【均衡】= 在严格要求强信号 K 突破单的前提下，兼顾趋势延续与区间边界反转。\n"
            "- §9 入场：必须有已收盘的合格信号 K（禁止无信号 K 或弱/无效信号 K 下单），若高周期与周期位置一致，允许二类标准回调信号 K 突破单。\n"
            "- §10：10.3 交易者方程为正且止损结构清晰时可判「是」。\n"
            "- §14：仅明确触犯硬性禁止项时不下单。\n"
            "- trade_confidence：45 以上且信号 K 与逻辑链完整时可输出突破单。\n"
        )
    elif normalized == "aggressive":
        profile = (
            "【激进】= 在严守“必须有合格信号 K + 仅做突破单”底线的前提下，接受更早启动的信号 K 突破。\n"
            "- §9 入场：仍必须有明确的已收盘信号 K（严禁无信号 K 或弱信号 K，严禁限价挂单），须在 reason 中写明风险点与失效条件。\n"
            "- §10：10.3 方程为正且结构止损合理时可判「是」。\n"
            "- trade_confidence：40 以上且逻辑链完整时可输出突破单。\n"
        )
    else:
        profile = (
            "【极度激进】= 在满足“清晰信号 K 突破单 + 10.3 方程通过 + 未触犯 §14”时积极执行，仍严禁无信号 K 或限价挂单。\n"
            "- **拟下单路径**：仅当存在合格信号 K 且 10.3 判「是」时，输出 `order_type=突破单`，以信号 K 极值 ±1 tick 定入场价。\n"
            "- **不下单路径**：无合格信号 K、10.3=否、或 §14=是时，必须输出 `order_type=不下单`，所有价格字段为 null。\n"
        )

    return (
        f"## 交易倾向（当前：{label} / {normalized}）\n\n"
        f"{common_rules}\n"
        f"{profile}\n"
        "请在 decision.reasoning 与 trade_confidence_reasoning 中体现信号 K 质量与交易者方程如何支持本次突破单裁定。"
    )
