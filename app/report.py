from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtest import backtest
from app.config import get_settings
from app.strategy import StrategyParams, add_breakdown, rank_universe

_OPTIONAL_REPORT_COLUMNS: dict[str, float | bool] = {
    "adv_turnover_20d": 0.0,
    "adv_volume_20d": 0.0,
    "high_vol_flag": False,
    "spike_flag": False,
}


@dataclass
class ReportParams:
    date: str
    strategy: str
    start: str | None = None
    end: str | None = None


def _load_features(trade_date: str) -> pd.DataFrame:
    settings = get_settings()
    features_path = Path(settings.feature_cache_dir) / "features_daily"
    if not features_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(features_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    target = pd.to_datetime(trade_date)
    return df[df["trade_date"] == target].copy()


def _regime_status(daily: pd.DataFrame) -> tuple[str, float]:
    exposure = 1.0
    status = "Unknown"
    if "ma200_regime_flag" in daily.columns:
        regime = daily["ma200_regime_flag"].dropna()
        if not regime.empty:
            flag = int(regime.iloc[0])
            if flag == 1:
                status = "TAIEX >= MA200"
                exposure = 1.0
            else:
                status = "TAIEX < MA200"
                exposure = 0.5
    return status, exposure


def _risk_flags(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    high_vol_cutoff = df["vol_20d"].quantile(0.9) if not df["vol_20d"].dropna().empty else np.nan
    df["high_vol_flag"] = df["vol_20d"] >= high_vol_cutoff if not np.isnan(high_vol_cutoff) else False
    df["spike_flag"] = df["ret_1d"].abs() > 0.3
    return df


def _ensure_optional_report_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column, default in _OPTIONAL_REPORT_COLUMNS.items():
        column_x = f"{column}_x"
        column_y = f"{column}_y"
        if column in out.columns:
            out[column] = out[column].fillna(default)
            continue
        if column_x in out.columns and column_y in out.columns:
            out[column] = out[column_x].where(out[column_x].notna(), out[column_y]).fillna(default)
            continue
        if column_x in out.columns:
            out[column] = out[column_x].fillna(default)
            continue
        if column_y in out.columns:
            out[column] = out[column_y].fillna(default)
            continue
        out[column] = default
    return out


def _why_selected(row: pd.Series) -> list[str]:
    reasons = []
    if row.get("factor_momentum", 0) > 0:
        reasons.append("Positive momentum")
    if row.get("factor_quality", 0) > 0:
        reasons.append("Positive quality (ROE)")
    if row.get("factor_growth", 0) > 0:
        reasons.append("Positive growth (revenue YoY)")
    if row.get("factor_risk", 0) < 0:
        reasons.append("Lower volatility penalty")
    if not reasons:
        reasons.append("Balanced factor profile")
    return reasons


def generate_report(params: ReportParams) -> dict:
    if params.strategy != "tw_multifactor":
        raise ValueError("unsupported strategy")

    daily = _load_features(params.date)
    if daily.empty:
        return {}

    daily = _risk_flags(daily)
    daily = _ensure_optional_report_columns(daily)
    status, exposure = _regime_status(daily)
    ranked = rank_universe(daily, StrategyParams(top_n=20))
    ranked = add_breakdown(ranked, exposure)
    ranked = ranked.merge(
        daily[
            [
                "symbol",
                "adv_turnover_20d",
                "adv_volume_20d",
                "high_vol_flag",
                "spike_flag",
            ]
        ],
        on="symbol",
        how="left",
    )
    ranked = _ensure_optional_report_columns(ranked)
    ranked["why_selected"] = ranked.apply(_why_selected, axis=1)

    recommendations = ranked[
        [
            "symbol",
            "score",
            "factor_momentum",
            "factor_quality",
            "factor_growth",
            "factor_risk",
            "adv_turnover_20d",
            "adv_volume_20d",
            "high_vol_flag",
            "spike_flag",
            "breakdown_json",
            "why_selected",
        ]
    ].copy()

    report = {
        "date": params.date,
        "strategy": params.strategy,
        "regime_status": status,
        "target_exposure": exposure,
        "recommendations": recommendations.to_dict(orient="records"),
    }

    if params.start and params.end:
        metrics = backtest(params.start, params.end, StrategyParams()).get("report", {}).get("metrics", {})
        report["backtest"] = metrics

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifacts_path = artifacts_dir / f"report_{params.date}.json"
    artifacts_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    reports_dir = Path("docs") / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / f"{params.date}.md"
    md_lines = [
        "# Weekly Investor Report",
        "",
        f"- Date: {params.date}",
        f"- Regime: {status}",
        f"- Target Exposure: {exposure:.2f}",
        "",
        "## Top 20 Recommendations",
        "| Symbol | Score | Momentum | Quality | Growth | Risk | ADV Turnover | ADV Volume | High Vol | Spike |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for _, row in recommendations.iterrows():
        md_lines.append(
            f"| {row['symbol']} | {row['score']:.4f} | {row['factor_momentum']:.3f} | "
            f"{row['factor_quality']:.3f} | {row['factor_growth']:.3f} | {row['factor_risk']:.3f} | "
            f"{row['adv_turnover_20d']:.2f} | {row['adv_volume_20d']:.2f} | "
            f"{'Y' if row['high_vol_flag'] else 'N'} | {'Y' if row['spike_flag'] else 'N'} |"
        )
    md_lines.append("")
    md_lines.append("## Why Selected")
    for _, row in recommendations.iterrows():
        md_lines.append(f"### {row['symbol']}")
        for reason in row["why_selected"]:
            md_lines.append(f"- {reason}")
        md_lines.append("")

    if params.start and params.end and "backtest" in report:
        metrics = report["backtest"]
        md_lines.extend(
            [
                "## Backtest Snapshot",
                f"- CAGR: {metrics.get('cagr', 0.0):.6f}",
                f"- Annual Vol: {metrics.get('annual_vol', 0.0):.6f}",
                f"- Sharpe: {metrics.get('sharpe', 0.0):.6f}",
                f"- Max Drawdown: {metrics.get('max_drawdown', 0.0):.6f}",
                f"- Worst Month Return: {metrics.get('worst_month_return', 0.0):.6f}",
            ]
        )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report
