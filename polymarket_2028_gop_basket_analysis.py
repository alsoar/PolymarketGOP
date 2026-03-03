#!/usr/bin/env python3

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import requests


PARTY_MARKET_SLUG = "which-party-wins-2028-us-presidential-election"
OUTRIGHT_MARKET_SLUG = "presidential-election-winner-2028"

STRICT_REPUBLICANS = [
    "JD Vance",
    "Marco Rubio",
    "Donald Trump",
    "Ron DeSantis",
    "Vivek Ramaswamy",
    "Thomas Massie",
    "Ivanka Trump",
    "Glenn Youngkin",
    "Donald Trump Jr.",
    "Nikki Haley",
    "Greg Abbott",
    "Eric Trump",
]

PLUS_SET = ["Elon Musk", "Tulsi Gabbard"]

DEFAULT_TIMEOUT = 30
MAX_CLOB_RANGE_SECONDS = 14 * 24 * 60 * 60
PLOT_START = pd.Timestamp("2025-10-01T00:00:00Z")
NAME_ALIASES = {
    "JD Vance": "J.D. Vance",
}


@dataclass
class MarketOutcome:
    name: str
    token_id: str


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "polymarket-gop-basket-analysis/1.0"})
    return session


def fetch_json(session: requests.Session, url: str, params: Optional[dict] = None) -> object:
    response = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    return response.json()


def normalize_market_payload(payload: object) -> dict:
    if isinstance(payload, list):
        if not payload:
            raise ValueError("Gamma market payload was an empty list")
        return payload[0]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unexpected Gamma payload type: {type(payload).__name__}")


def fetch_market_by_slug(session: requests.Session, slug: str) -> dict:
    urls: Sequence[Tuple[str, Optional[dict]]] = (
        (f"https://gamma-api.polymarket.com/markets/slug/{slug}", None),
        ("https://gamma-api.polymarket.com/markets", {"slug": slug}),
    )
    last_error: Optional[Exception] = None
    for url, params in urls:
        try:
            payload = fetch_json(session, url, params=params)
            market = normalize_market_payload(payload)
            if market.get("slug") == slug or params is not None:
                return market
        except Exception as exc:  # pragma: no cover - network failure path
            last_error = exc
            logging.warning("Gamma fetch failed for %s via %s: %s", slug, url, exc)
    raise RuntimeError(f"Unable to fetch market for slug {slug!r}: {last_error}")


def fetch_event_by_slug(session: requests.Session, slug: str) -> dict:
    payload = fetch_json(session, "https://gamma-api.polymarket.com/events", params={"slug": slug})
    if not isinstance(payload, list) or not payload:
        raise RuntimeError(f"Unable to fetch event for slug {slug!r}")
    return payload[0]


def parse_json_list(value: object, field_name: str) -> List[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, list):
            raise TypeError(f"{field_name} did not decode to a list")
        return [str(item) for item in parsed]
    raise TypeError(f"Unexpected type for {field_name}: {type(value).__name__}")


def extract_outcomes(market: dict) -> List[MarketOutcome]:
    names = parse_json_list(market.get("outcomes", []), "outcomes")
    token_ids = parse_json_list(
        market.get("clobTokenIds", market.get("token_ids", [])),
        "clobTokenIds/token_ids",
    )
    if len(names) != len(token_ids):
        raise ValueError(
            f"Outcome/token length mismatch for slug {market.get('slug')!r}: "
            f"{len(names)} names vs {len(token_ids)} token ids"
        )
    return [MarketOutcome(name=name, token_id=token_id) for name, token_id in zip(names, token_ids)]


def extract_yes_outcomes_from_event(event: dict) -> List[MarketOutcome]:
    outcomes: List[MarketOutcome] = []
    seen_names = set()
    for market in event.get("markets", []):
        try:
            market_outcomes = parse_json_list(market.get("outcomes", []), "outcomes")
            token_ids = parse_json_list(
                market.get("clobTokenIds", market.get("token_ids", [])),
                "clobTokenIds/token_ids",
            )
        except Exception as exc:
            logging.warning("Skipping malformed event market %s: %s", market.get("slug"), exc)
            continue

        if len(market_outcomes) != len(token_ids) or "Yes" not in market_outcomes:
            continue

        yes_token_id = token_ids[market_outcomes.index("Yes")]
        name = market.get("groupItemTitle")
        if not name:
            question = market.get("question", "")
            if question.startswith("Will ") and question.endswith("?"):
                name = question[5:-1]
            else:
                name = market.get("slug", "")
        if name in seen_names:
            continue
        seen_names.add(name)
        outcomes.append(MarketOutcome(name=name, token_id=yes_token_id))
    return outcomes


def fetch_price_history(
    session: requests.Session,
    token_id: str,
    interval: str,
    start_ts: Optional[int],
    end_ts: Optional[int],
    fidelity: Optional[int],
) -> pd.Series:
    params = {"market": token_id, "interval": interval}
    if start_ts is not None and end_ts is not None:
        effective_fidelity = 60 if fidelity is None else fidelity
        histories = []
        current_start = start_ts
        while current_start < end_ts:
            current_end = min(current_start + MAX_CLOB_RANGE_SECONDS, end_ts)
            chunk_params = {
                "market": token_id,
                "startTs": current_start,
                "endTs": current_end,
                "fidelity": effective_fidelity,
            }
            payload = fetch_json(session, "https://clob.polymarket.com/prices-history", params=chunk_params)
            chunk_history = payload.get("history", []) if isinstance(payload, dict) else []
            histories.extend(chunk_history)
            if current_end >= end_ts:
                break
            current_start = current_end + effective_fidelity * 60
        history = histories
    else:
        if fidelity is not None:
            params["fidelity"] = fidelity
        payload = fetch_json(session, "https://clob.polymarket.com/prices-history", params=params)
        history = payload.get("history", []) if isinstance(payload, dict) else []
    if not history:
        return pd.Series(dtype="float64", name=token_id)

    frame = pd.DataFrame(history)
    if "t" not in frame.columns or "p" not in frame.columns:
        raise ValueError(f"Unexpected history schema for token {token_id}: {frame.columns.tolist()}")

    frame["time"] = pd.to_datetime(frame["t"], unit="s", utc=True)
    frame["p"] = pd.to_numeric(frame["p"], errors="coerce")
    frame = frame.dropna(subset=["time", "p"]).sort_values("time")
    frame = frame.drop_duplicates(subset=["time"], keep="last")
    return frame.set_index("time")["p"].rename(token_id)


def align_hourly(series_by_label: Dict[str, pd.Series]) -> pd.DataFrame:
    non_empty = {label: series.sort_index() for label, series in series_by_label.items() if not series.empty}
    if not non_empty:
        raise ValueError("No historical series were returned from CLOB")

    start = min(series.index.min() for series in non_empty.values()).floor("h")
    end = max(series.index.max() for series in non_empty.values()).ceil("h")
    hourly_index = pd.date_range(start=start, end=end, freq="h", tz="UTC")

    aligned = pd.DataFrame(index=hourly_index)
    for label, series in non_empty.items():
        hourly = series.resample("h").last().reindex(hourly_index).ffill()
        aligned[label] = hourly
    return aligned


def compute_summary(df: pd.DataFrame) -> dict:
    summary = {}
    for column in ["Delta_GOP", "Delta_GOP_ET"]:
        series = df[column].dropna()
        summary[column] = {
            "min": float(series.min()),
            "mean": float(series.mean()),
            "max": float(series.max()),
            "pct_negative": float((series < 0).mean() * 100.0),
        }
        worst = series[series == series.min()]
        summary[column]["worst_points"] = [
            {"time": ts.isoformat(), "value": float(val)} for ts, val in worst.items()
        ]
    return summary


def plot_levels(df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df["R"], label="R")
    ax.plot(df.index, df["B_GOP"], label="GOP")
    ax.plot(df.index, df["B_GOP_ET"], label="GOP + Musk Gabbard")
    ax.set_title("Republican Party vs GOP Candidate Baskets")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Price")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_deltas(df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df["Delta_GOP"], label="R - GOP")
    ax.plot(df.index, df["Delta_GOP_ET"], label="R - GOP + Musk Gabbard")
    ax.axhline(0.0, color="black", linewidth=1, alpha=0.6)
    ax.set_title("Republican Party Minus Basket Deltas")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Delta")
    values = pd.concat([df["Delta_GOP"], df["Delta_GOP_ET"]]).dropna()
    if not values.empty:
        y_min = min(values.min(), 0.0)
        y_max = max(values.max(), 0.0)
        span = max(y_max - y_min, 0.05)
        pad = span * 0.1
        ax.set_ylim(y_min - pad, y_max + pad)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_iso_datetime(value: Optional[str]) -> Optional[pd.Timestamp]:
    if not value:
        return None
    return pd.to_datetime(value, utc=True)


def infer_history_window(source_objects: Iterable[dict]) -> Tuple[int, int]:
    starts = []
    for obj in source_objects:
        if obj is None:
            continue
        parsed = parse_iso_datetime(obj.get("startDate"))
        if parsed is not None:
            starts.append(parsed)
    if not starts:
        raise RuntimeError("Could not infer a start date for historical backfill")
    start_ts = int(min(starts).timestamp())
    end_ts = int(time.time())
    return start_ts, end_ts


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare 2028 Republican party odds vs GOP candidate baskets on Polymarket."
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for CSV, plots, and summary JSON")
    parser.add_argument(
        "--output-stem",
        default="gop_basket",
        help="Stem for generated output filenames. Default: gop_basket",
    )
    parser.add_argument(
        "--interval",
        default="1h",
        help="CLOB history interval when start/end timestamps are not supplied. Default: 1h",
    )
    parser.add_argument("--start-ts", type=int, default=None, help="Optional Unix UTC start timestamp")
    parser.add_argument("--end-ts", type=int, default=None, help="Optional Unix UTC end timestamp")
    parser.add_argument(
        "--fidelity",
        type=int,
        default=None,
        help="Optional CLOB fidelity in minutes. Useful when start/end timestamps are supplied.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable INFO-level logging",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    ensure_output_dir(args.output_dir)

    session = build_session()
    party_source = {"type": "market", "slug": PARTY_MARKET_SLUG}
    outright_source = {"type": "market", "slug": OUTRIGHT_MARKET_SLUG}

    party_object = None
    outright_object = None

    try:
        party_market = fetch_market_by_slug(session, PARTY_MARKET_SLUG)
        party_object = party_market
        party_outcomes = extract_outcomes(party_market)
    except Exception:
        party_event = fetch_event_by_slug(session, PARTY_MARKET_SLUG)
        party_object = party_event
        party_outcomes = extract_yes_outcomes_from_event(party_event)
        party_source = {"type": "event", "slug": PARTY_MARKET_SLUG}

    try:
        outright_market = fetch_market_by_slug(session, OUTRIGHT_MARKET_SLUG)
        outright_object = outright_market
        outright_outcomes = extract_outcomes(outright_market)
    except Exception:
        outright_event = fetch_event_by_slug(session, OUTRIGHT_MARKET_SLUG)
        outright_object = outright_event
        outright_outcomes = extract_yes_outcomes_from_event(outright_event)
        outright_source = {"type": "event", "slug": OUTRIGHT_MARKET_SLUG}

    party_lookup = {outcome.name: outcome.token_id for outcome in party_outcomes}
    token_party_rep = party_lookup.get("Republican")
    if token_party_rep is None:
        raise RuntimeError("Could not find outcome named exactly 'Republican' in the party market")

    token_by_name = {outcome.name: outcome.token_id for outcome in outright_outcomes}

    missing_names: List[str] = []
    selected_names: List[str] = []
    alias_matches: Dict[str, str] = {}
    for name in [*STRICT_REPUBLICANS, *PLUS_SET]:
        matched_name = None
        if name in token_by_name:
            matched_name = name
        elif name in NAME_ALIASES and NAME_ALIASES[name] in token_by_name:
            matched_name = NAME_ALIASES[name]
            alias_matches[name] = matched_name

        if matched_name is not None:
            selected_names.append(matched_name)
        else:
            missing_names.append(name)
            logging.warning("Missing outcome in outright market/event, skipping: %s", name)

    required_tokens: Dict[str, str] = {"R": token_party_rep}
    required_tokens.update({name: token_by_name[name] for name in selected_names})

    start_ts = args.start_ts
    end_ts = args.end_ts
    fidelity = args.fidelity
    if start_ts is None or end_ts is None:
        start_ts, end_ts = infer_history_window([party_object, outright_object])
        if fidelity is None:
            fidelity = 60

    histories = {}
    for label, token_id in required_tokens.items():
        logging.info("Fetching %s (%s)", label, token_id)
        histories[label] = fetch_price_history(
            session=session,
            token_id=token_id,
            interval=args.interval,
            start_ts=start_ts,
            end_ts=end_ts,
            fidelity=fidelity,
        )

    aligned = align_hourly(histories)

    strict_present = [
        name if name in aligned.columns else NAME_ALIASES[name]
        for name in STRICT_REPUBLICANS
        if name in aligned.columns or NAME_ALIASES.get(name) in aligned.columns
    ]
    plus_present = [
        name if name in aligned.columns else NAME_ALIASES[name]
        for name in PLUS_SET
        if name in aligned.columns or NAME_ALIASES.get(name) in aligned.columns
    ]

    aligned["B_GOP"] = aligned[strict_present].sum(axis=1, min_count=1) if strict_present else pd.NA
    aligned["B_GOP_ET"] = (
        aligned["B_GOP"] + aligned[plus_present].sum(axis=1, min_count=1)
        if plus_present
        else aligned["B_GOP"]
    )
    aligned["Delta_GOP"] = aligned["R"] - aligned["B_GOP"]
    aligned["Delta_GOP_ET"] = aligned["R"] - aligned["B_GOP_ET"]

    output_df = aligned.reset_index().rename(columns={"index": "time"})
    output_df["time"] = output_df["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    output_df = output_df[["time", "R", "B_GOP", "B_GOP_ET", "Delta_GOP", "Delta_GOP_ET"]]

    csv_path = os.path.join(args.output_dir, f"{args.output_stem}_comparison.csv")
    levels_plot_path = os.path.join(args.output_dir, f"{args.output_stem}_levels.png")
    deltas_plot_path = os.path.join(args.output_dir, f"{args.output_stem}_deltas.png")
    summary_path = os.path.join(args.output_dir, f"{args.output_stem}_summary.json")

    output_df.to_csv(csv_path, index=False)
    plot_frame = aligned.loc[aligned.index >= PLOT_START].copy()
    plot_levels(plot_frame[["R", "B_GOP", "B_GOP_ET"]], levels_plot_path)
    plot_deltas(plot_frame[["Delta_GOP", "Delta_GOP_ET"]], deltas_plot_path)

    summary = compute_summary(aligned[["Delta_GOP", "Delta_GOP_ET"]].dropna())
    summary.update(
        {
            "token_party_rep": token_party_rep,
            "strict_republicans_used": strict_present,
            "plus_set_used": plus_present,
            "missing_names": missing_names,
            "alias_matches": alias_matches,
            "party_source": party_source,
            "outright_source": outright_source,
            "history_start_ts": start_ts,
            "history_end_ts": end_ts,
            "fidelity_minutes": fidelity,
            "plot_start": PLOT_START.isoformat(),
            "total_hourly_rows": int(len(output_df)),
            "common_hourly_rows": int(output_df.dropna().shape[0]),
            "non_null_R_rows": int(output_df["R"].notna().sum()),
            "non_null_B_GOP_rows": int(output_df["B_GOP"].notna().sum()),
            "non_null_B_GOP_ET_rows": int(output_df["B_GOP_ET"].notna().sum()),
            "rows": int(len(output_df)),
            "time_start": output_df["time"].iloc[0],
            "time_end": output_df["time"].iloc[-1],
        }
    )

    with open(summary_path, "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    print(f"CSV: {csv_path}")
    print(f"Levels plot: {levels_plot_path}")
    print(f"Deltas plot: {deltas_plot_path}")
    print(f"Summary: {summary_path}")
    if missing_names:
        print(f"Skipped missing names: {', '.join(missing_names)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
