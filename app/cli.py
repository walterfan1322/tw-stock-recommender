import argparse
import json

from app.backtest import AllocationParams, backtest, backtest_hybrid, compare_strategies
from app.features import build_features
from app.hybrid_strategy import HybridParams, build_hybrid_recommendations
from app.hybrid_train import TrainParams, train_hybrid
from app.ingest import ingest_eod, ingest_index
from app.ml_dataset import build_ml_dataset, build_walk_forward_splits
from app.point_in_time import (
    PointInTimeRequest,
    build_point_in_time_dataset,
    export_point_in_time_dataset,
    summarize_point_in_time_dataset,
)
from app.report import ReportParams, generate_report
from app.strategy import StrategyParams, build_recommendations


def _parse_csv_arg(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(prog="app.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--date", required=True)
    ingest_parser.add_argument("--source", required=True)

    index_parser = subparsers.add_parser("ingest-index")
    index_parser.add_argument("--date", required=True)
    index_parser.add_argument("--index", required=True)

    features_parser = subparsers.add_parser("build-features")
    features_parser.add_argument("--start", required=True)
    features_parser.add_argument("--end", required=True)

    recommend_parser = subparsers.add_parser("recommend")
    recommend_parser.add_argument("--date", required=True)
    recommend_parser.add_argument("--strategy", required=True)
    recommend_parser.add_argument("--top", type=int, default=20)
    recommend_parser.add_argument("--adv-turnover-min", type=float, default=0.0)
    recommend_parser.add_argument("--adv-volume-min", type=float, default=0.0)
    recommend_parser.add_argument("--min-price", type=float, default=0.0)
    recommend_parser.add_argument("--vol-exclude-pct", type=float, default=0.10)
    recommend_parser.add_argument("--exclude-spike", action="store_true")

    backtest_parser = subparsers.add_parser("backtest")
    backtest_parser.add_argument("--start", required=True)
    backtest_parser.add_argument("--end", required=True)
    backtest_parser.add_argument("--strategy", required=True)
    backtest_parser.add_argument("--top", type=int, default=20)
    backtest_parser.add_argument("--allocation-mode", default="black_litterman")
    backtest_parser.add_argument("--allocation-max-weight", type=float, default=0.08)
    backtest_parser.add_argument("--allocation-lookback", type=int, default=60)
    backtest_parser.add_argument("--allocation-view-confidence", type=float, default=0.30)

    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--date", required=True)
    report_parser.add_argument("--strategy", required=True)
    report_parser.add_argument("--start")
    report_parser.add_argument("--end")

    ml_parser = subparsers.add_parser("build-ml-dataset")
    ml_parser.add_argument("--start", required=True)
    ml_parser.add_argument("--end", required=True)
    ml_parser.add_argument("--horizon", type=int, default=20)

    wf_parser = subparsers.add_parser("list-walkforward")
    wf_parser.add_argument("--start", required=True)
    wf_parser.add_argument("--end", required=True)
    wf_parser.add_argument("--train", type=int, required=True)
    wf_parser.add_argument("--test", type=int, required=True)
    wf_parser.add_argument("--step", type=int, required=True)

    hybrid_parser = subparsers.add_parser("train-hybrid")
    hybrid_parser.add_argument("--start", required=True)
    hybrid_parser.add_argument("--end", required=True)
    hybrid_parser.add_argument("--horizon", type=int, default=20)
    hybrid_parser.add_argument("--train", type=int, required=True)
    hybrid_parser.add_argument("--test", type=int, required=True)
    hybrid_parser.add_argument("--step", type=int, required=True)

    compare_parser = subparsers.add_parser("backtest-compare")
    compare_parser.add_argument("--start", required=True)
    compare_parser.add_argument("--end", required=True)
    compare_parser.add_argument("--strategies", required=True)
    compare_parser.add_argument("--allocation-mode", default="black_litterman")
    compare_parser.add_argument("--allocation-max-weight", type=float, default=0.08)
    compare_parser.add_argument("--allocation-lookback", type=int, default=60)
    compare_parser.add_argument("--allocation-view-confidence", type=float, default=0.30)

    pit_summary_parser = subparsers.add_parser("pit-summary")
    pit_summary_parser.add_argument("--start", required=True)
    pit_summary_parser.add_argument("--end", required=True)
    pit_summary_parser.add_argument("--horizon", type=int, default=20)
    pit_summary_parser.add_argument("--required-columns")
    pit_summary_parser.add_argument("--optional-columns")
    pit_summary_parser.add_argument("--symbols")
    pit_summary_parser.add_argument("--no-labels", action="store_true")

    pit_export_parser = subparsers.add_parser("pit-export")
    pit_export_parser.add_argument("--start", required=True)
    pit_export_parser.add_argument("--end", required=True)
    pit_export_parser.add_argument("--horizon", type=int, default=20)
    pit_export_parser.add_argument("--required-columns")
    pit_export_parser.add_argument("--optional-columns")
    pit_export_parser.add_argument("--symbols")
    pit_export_parser.add_argument("--no-labels", action="store_true")
    pit_export_parser.add_argument("--output")
    pit_export_parser.add_argument("--format")

    args = parser.parse_args()

    if args.command == "ingest":
        count = ingest_eod(args.date, args.source)
        print(count)
        return
    if args.command == "ingest-index":
        count = ingest_index(args.date, args.index)
        print(count)
        return
    if args.command == "build-features":
        count = build_features(args.start, args.end)
        print(count)
        return
    if args.command == "recommend":
        if args.strategy not in {"tw_multifactor", "tw_hybrid"}:
            raise ValueError("unsupported strategy")
        params = StrategyParams(
            adv_turnover_min=args.adv_turnover_min,
            adv_volume_min=args.adv_volume_min,
            min_price=args.min_price,
            vol_exclude_pct=args.vol_exclude_pct,
            exclude_spike=args.exclude_spike,
            top_n=args.top,
        )
        if args.strategy == "tw_multifactor":
            result = build_recommendations(args.date, params)
        else:
            result = build_hybrid_recommendations(args.date, params, HybridParams())
        print(len(result))
        return
    if args.command == "backtest":
        if args.strategy not in {"tw_multifactor", "tw_hybrid"}:
            raise ValueError("unsupported strategy")
        params = StrategyParams(top_n=args.top)
        allocation = AllocationParams(
            mode=args.allocation_mode,
            max_weight=args.allocation_max_weight,
            lookback=args.allocation_lookback,
            view_confidence=args.allocation_view_confidence,
        )
        if args.strategy == "tw_multifactor":
            result = backtest(args.start, args.end, params, allocation=allocation)
        else:
            result = backtest_hybrid(
                args.start,
                args.end,
                params,
                HybridParams(),
                allocation=allocation,
            )
        print(len(result.get("equity_curve", [])))
        return
    if args.command == "report":
        if args.strategy != "tw_multifactor":
            raise ValueError("unsupported strategy")
        report = generate_report(
            ReportParams(date=args.date, strategy=args.strategy, start=args.start, end=args.end)
        )
        print(0 if not report else 1)
        return
    if args.command == "build-ml-dataset":
        dataset = build_ml_dataset(args.start, args.end, args.horizon)
        print(len(dataset))
        return
    if args.command == "list-walkforward":
        splits = build_walk_forward_splits(
            args.start, args.end, args.train, args.test, args.step
        )
        for window in splits:
            print(
                f"{window.train_start},{window.train_end},{window.test_start},{window.test_end}"
            )
        return
    if args.command == "train-hybrid":
        result = train_hybrid(
            TrainParams(
                start=args.start,
                end=args.end,
                horizon=args.horizon,
                train_window_days=args.train,
                test_window_days=args.test,
                step_days=args.step,
            )
        )
        print(0 if not result else 1)
        return
    if args.command == "backtest-compare":
        strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
        table = compare_strategies(
            args.start,
            args.end,
            strategies,
            StrategyParams(),
            HybridParams(),
            allocation=AllocationParams(
                mode=args.allocation_mode,
                max_weight=args.allocation_max_weight,
                lookback=args.allocation_lookback,
                view_confidence=args.allocation_view_confidence,
            ),
        )
        if table.empty:
            print("")
            return
        print(table.to_csv(index=False).strip())
        return
    if args.command in {"pit-summary", "pit-export"}:
        request = PointInTimeRequest(
            start=args.start,
            end=args.end,
            horizon=args.horizon,
            required_columns=_parse_csv_arg(args.required_columns),
            optional_columns=_parse_csv_arg(args.optional_columns),
            symbols=_parse_csv_arg(args.symbols) or None,
            include_labels=not args.no_labels,
        )
        if args.command == "pit-summary":
            dataset, label_col = build_point_in_time_dataset(request)
            summary = summarize_point_in_time_dataset(dataset, label_col)
            print(json.dumps(summary, ensure_ascii=False))
            return
        result = export_point_in_time_dataset(
            request,
            output_path=args.output,
            file_format=args.format,
        )
        print(json.dumps(result, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
