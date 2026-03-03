#!/usr/bin/env python3

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd


OUTPUT_DIR = "/Users/alexsod/Polymarket/outputs"
THRESHOLD = 0.04
HOURS_PER_YEAR = 24 * 365


@dataclass
class BacktestResult:
    name: str
    summary: Dict[str, float]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backtest GOP basket vs Republican party spread.")
    parser.add_argument(
        "--input-csv",
        default="/Users/alexsod/Polymarket/outputs/gop_basket_comparison.csv",
        help="Input comparison CSV. Default: gop_basket_comparison.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Directory for summary, equity curves, and trade logs",
    )
    parser.add_argument(
        "--output-stem",
        default="gop_backtest",
        help="Stem for generated output files. Default: gop_backtest",
    )
    parser.add_argument(
        "--persistence-bars",
        type=int,
        default=1,
        help="Require entry/reversal signal to persist for this many consecutive hourly observations. Default: 1",
    )
    parser.add_argument(
        "--ignore-time",
        action="append",
        default=[],
        help="UTC timestamp to ignore in the backtest, e.g. 2025-09-18T19:00:00Z. May be passed multiple times.",
    )
    return parser


def load_data(input_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").reset_index(drop=True)


def desired_position(delta: float, current_position: int) -> int:
    if pd.isna(delta):
        return 0
    if current_position == 0:
        if delta >= THRESHOLD:
            return 1
        if delta <= -THRESHOLD:
            return -1
        return 0
    if current_position == 1:
        if delta <= -THRESHOLD:
            return -1
        if delta <= 0:
            return 0
        return 1
    if delta >= THRESHOLD:
        return 1
    if delta >= 0:
        return 0
    return -1


def raw_signal(delta: float) -> int:
    if pd.isna(delta):
        return 0
    if delta >= THRESHOLD:
        return 1
    if delta <= -THRESHOLD:
        return -1
    return 0


def persisted_signal(series: pd.Series, idx: int, persistence_bars: int) -> int:
    if persistence_bars <= 1:
        return raw_signal(series.iloc[idx])
    if idx < persistence_bars - 1:
        return 0
    window = series.iloc[idx - persistence_bars + 1 : idx + 1]
    signals = window.apply(raw_signal)
    if (signals == 1).all():
        return 1
    if (signals == -1).all():
        return -1
    return 0


def annualized_sharpe(returns: pd.Series) -> float:
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    std = returns.std(ddof=1)
    if std == 0 or pd.isna(std):
        return float("nan")
    return float((returns.mean() / std) * math.sqrt(HOURS_PER_YEAR))


def run_backtest(
    df: pd.DataFrame,
    basket_col: str,
    delta_col: str,
    name: str,
    persistence_bars: int,
    ignore_times: set[pd.Timestamp],
) -> BacktestResult:
    frame = df[["time", "R", basket_col, delta_col]].copy()
    frame = frame.rename(columns={basket_col: "basket", delta_col: "delta"})
    frame["next_R"] = frame["R"].shift(-1)
    frame["next_basket"] = frame["basket"].shift(-1)
    frame["next_time"] = frame["time"].shift(-1)

    frame["position"] = 0
    frame["pnl"] = 0.0
    frame["return"] = 0.0
    frame["gross_exposure"] = 0.0

    position = 0
    open_trade = None
    trades: List[Dict[str, float]] = []

    for idx in range(len(frame) - 1):
        row = frame.iloc[idx]
        row_time = row["time"]
        next_time = row["next_time"]
        if row_time in ignore_times or next_time in ignore_times:
            frame.at[idx, "position"] = position
            continue

        raw_target = desired_position(row["delta"], position)
        persisted_target = persisted_signal(frame["delta"], idx, persistence_bars)

        if raw_target == 0:
            next_position = 0
        elif raw_target == position:
            next_position = position
        elif raw_target == persisted_target:
            next_position = raw_target
        else:
            next_position = position

        frame.at[idx, "position"] = next_position

        if next_position != 0 and open_trade is None:
            open_trade = {
                "entry_time": row["time"].isoformat(),
                "entry_delta": float(row["delta"]),
                "direction": "long_basket_short_republican" if next_position == 1 else "long_republican_short_basket",
                "bars": 0,
                "pnl": 0.0,
            }
        elif next_position == 0 and open_trade is not None:
            open_trade["exit_time"] = row["next_time"].isoformat() if pd.notna(row["next_time"]) else row["time"].isoformat()
            open_trade["exit_delta_signal"] = float(row["delta"])
            trades.append(open_trade)
            open_trade = None
        elif next_position != position and open_trade is not None:
            open_trade["exit_time"] = row["time"].isoformat()
            open_trade["exit_delta_signal"] = float(row["delta"])
            trades.append(open_trade)
            open_trade = {
                "entry_time": row["time"].isoformat(),
                "entry_delta": float(row["delta"]),
                "direction": "long_basket_short_republican" if next_position == 1 else "long_republican_short_basket",
                "bars": 0,
                "pnl": 0.0,
            }

        if next_position == 0 or pd.isna(row["R"]) or pd.isna(row["basket"]) or pd.isna(row["next_R"]) or pd.isna(row["next_basket"]):
            position = next_position
            continue

        gross_exposure = float(row["R"] + row["basket"])
        if gross_exposure == 0:
            position = next_position
            continue

        spread_change = (float(row["next_basket"]) - float(row["basket"])) - (float(row["next_R"]) - float(row["R"]))
        pnl = spread_change if next_position == 1 else -spread_change
        ret = pnl / gross_exposure

        frame.at[idx, "gross_exposure"] = gross_exposure
        frame.at[idx, "pnl"] = pnl
        frame.at[idx, "return"] = ret

        if open_trade is not None:
            open_trade["bars"] += 1
            open_trade["pnl"] += pnl

        position = next_position

    if open_trade is not None:
        last_idx = len(frame) - 2
        open_trade["exit_time"] = frame.iloc[last_idx]["next_time"].isoformat()
        open_trade["exit_delta_signal"] = float(frame.iloc[last_idx]["delta"])
        trades.append(open_trade)

    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        trade_df["win"] = trade_df["pnl"] > 0

    active = frame["position"] != 0
    summary = {
        "threshold": THRESHOLD,
        "persistence_bars": persistence_bars,
        "ignored_times": [ts.isoformat() for ts in sorted(ignore_times)],
        "rows": int(len(frame)),
        "active_bars": int(active.sum()),
        "start_time": frame["time"].iloc[0].isoformat(),
        "end_time": frame["time"].iloc[len(frame) - 2].isoformat(),
        "total_pnl": float(frame["pnl"].sum()),
        "mean_hourly_return": float(frame["return"].mean()),
        "sharpe": annualized_sharpe(frame.loc[active, "return"]),
        "num_trades": int(len(trade_df)),
        "win_rate": float(trade_df["win"].mean()) if not trade_df.empty else float("nan"),
        "avg_trade_pnl": float(trade_df["pnl"].mean()) if not trade_df.empty else float("nan"),
        "median_trade_pnl": float(trade_df["pnl"].median()) if not trade_df.empty else float("nan"),
    }

    equity = frame[["time", "position", "pnl", "return"]].copy()
    equity["cum_pnl"] = equity["pnl"].cumsum()
    equity["cum_return"] = (1.0 + equity["return"]).cumprod() - 1.0
    return BacktestResult(name=name, summary=summary, equity_curve=equity, trades=trade_df)


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    ensure_output_dir(args.output_dir)
    df = load_data(args.input_csv)
    ignore_times = {
        pd.to_datetime(value, utc=True)
        for value in args.ignore_time
    }

    results = [
        run_backtest(
            df,
            basket_col="B_GOP",
            delta_col="Delta_GOP",
            name="strict_gop",
            persistence_bars=args.persistence_bars,
            ignore_times=ignore_times,
        ),
        run_backtest(
            df,
            basket_col="B_GOP_ET",
            delta_col="Delta_GOP_ET",
            name="gop_musk_gabbard",
            persistence_bars=args.persistence_bars,
            ignore_times=ignore_times,
        ),
    ]

    summary = {}
    for result in results:
        summary[result.name] = result.summary
        result.equity_curve.to_csv(
            os.path.join(args.output_dir, f"{args.output_stem}_{result.name}_equity_curve.csv"),
            index=False,
        )
        result.trades.to_csv(
            os.path.join(args.output_dir, f"{args.output_stem}_{result.name}_trades.csv"),
            index=False,
        )

    summary_path = os.path.join(args.output_dir, f"{args.output_stem}_summary.json")
    with open(summary_path, "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Summary: {summary_path}")
    for result in results:
        print(result.name, json.dumps(result.summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
