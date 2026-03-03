#!/usr/bin/env python3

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


PARTY_EVENT_SLUG = "which-party-wins-2028-us-presidential-election"
WINNER_EVENT_SLUG = "presidential-election-winner-2028"
PLOT_START = pd.Timestamp("2025-10-01T00:00:00Z")
DEFAULT_TIMEOUT = 30
MAX_CLOB_RANGE_SECONDS = 14 * 24 * 60 * 60

DEMOCRATS = [
    "Gavin Newsom",
    "Alexandria Ocasio-Cortez",
    "Kamala Harris",
    "Josh Shapiro",
    "Pete Buttigieg",
    "Jon Ossoff",
    "Andy Beshear",
    "JB Pritzker",
    "Gretchen Whitmer",
    "Wes Moore",
    "Michelle Obama",
    "Ro Khanna",
    "James Talarico",
    "Zohran Mamdani",
    "Tim Walz",
]

DEMOCRATS_PLUS = [
    *DEMOCRATS,
    "Dwayne ‘The Rock’ Johnson",
    "Stephen Smith",
    "Jamie Dimon",
    "Kim Kardashian",
    "LeBron James",
]

NAME_ALIASES = {
    "Dwayne ‘The Rock’ Johnson": "Dwayne 'The Rock' Johnson",
}


@dataclass
class MarketOutcome:
    name: str
    token_id: str


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "polymarket-dem-basket-analysis/1.0"})
    return session


def fetch_json(session: requests.Session, url: str, params: Optional[dict] = None) -> object:
    response = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    return response.json()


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

        name = market.get("groupItemTitle")
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        outcomes.append(MarketOutcome(name=name, token_id=token_ids[market_outcomes.index("Yes")]))
    return outcomes


def fetch_price_history(
    session: requests.Session,
    token_id: str,
    start_ts: int,
    end_ts: int,
    fidelity: int = 60,
) -> pd.Series:
    histories = []
    current_start = start_ts
    while current_start < end_ts:
        current_end = min(current_start + MAX_CLOB_RANGE_SECONDS, end_ts)
        params = {
            "market": token_id,
            "startTs": current_start,
            "endTs": current_end,
            "fidelity": fidelity,
        }
        payload = fetch_json(session, "https://clob.polymarket.com/prices-history", params=params)
        histories.extend(payload.get("history", []) if isinstance(payload, dict) else [])
        if current_end >= end_ts:
            break
        current_start = current_end + fidelity * 60

    if not histories:
        return pd.Series(dtype="float64", name=token_id)

    frame = pd.DataFrame(histories)
    frame["time"] = pd.to_datetime(frame["t"], unit="s", utc=True)
    frame["p"] = pd.to_numeric(frame["p"], errors="coerce")
    frame = frame.dropna(subset=["time", "p"]).sort_values("time")
    frame = frame.drop_duplicates(subset=["time"], keep="last")
    return frame.set_index("time")["p"].rename(token_id)


def infer_history_window(source_objects: Iterable[dict]) -> Tuple[int, int]:
    starts = []
    for obj in source_objects:
        parsed = pd.to_datetime(obj.get("startDate"), utc=True)
        starts.append(parsed)
    start_ts = int(min(starts).timestamp())
    end_ts = int(time.time())
    return start_ts, end_ts


def align_hourly(series_by_label: Dict[str, pd.Series]) -> pd.DataFrame:
    non_empty = {label: series.sort_index() for label, series in series_by_label.items() if not series.empty}
    start = min(series.index.min() for series in non_empty.values()).floor("h")
    end = max(series.index.max() for series in non_empty.values()).ceil("h")
    hourly_index = pd.date_range(start=start, end=end, freq="h", tz="UTC")

    aligned = pd.DataFrame(index=hourly_index)
    for label, series in non_empty.items():
        aligned[label] = series.resample("h").last().reindex(hourly_index).ffill()
    return aligned


def plot_levels(df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df["D"], label="D")
    ax.plot(df.index, df["B_DEM"], label="DEM")
    ax.plot(df.index, df["B_DEM_PLUS"], label="DEM + Extras")
    ax.set_title("Democratic Party vs Democratic Winner Basket")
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
    ax.plot(df.index, df["Delta_DEM"], label="D - DEM")
    ax.plot(df.index, df["Delta_DEM_PLUS"], label="D - DEM + Extras")
    ax.axhline(0.0, color="black", linewidth=1, alpha=0.6)
    ax.set_title("Democratic Party Minus Basket Delta")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Delta")
    values = pd.concat([df["Delta_DEM"], df["Delta_DEM_PLUS"]]).dropna()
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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output_dir = "/Users/alexsod/Polymarket/outputs"
    os.makedirs(output_dir, exist_ok=True)

    session = build_session()
    party_event = fetch_event_by_slug(session, PARTY_EVENT_SLUG)
    winner_event = fetch_event_by_slug(session, WINNER_EVENT_SLUG)

    party_lookup = {outcome.name: outcome.token_id for outcome in extract_yes_outcomes_from_event(party_event)}
    token_party_dem = party_lookup.get("Democratic")
    if token_party_dem is None:
        raise RuntimeError("Could not find Democratic outcome in party event")

    winner_lookup = {outcome.name: outcome.token_id for outcome in extract_yes_outcomes_from_event(winner_event)}

    selected_base = [name for name in DEMOCRATS if name in winner_lookup]
    missing_names = [name for name in DEMOCRATS if name not in winner_lookup]

    selected_plus = []
    missing_plus = []
    alias_matches = {}
    for name in DEMOCRATS_PLUS:
        if name in winner_lookup:
            selected_plus.append(name)
            continue
        alias = NAME_ALIASES.get(name)
        if alias and alias in winner_lookup:
            selected_plus.append(alias)
            alias_matches[name] = alias
        else:
            missing_plus.append(name)

    for name in sorted(set(missing_names + missing_plus)):
        logging.warning("Missing winner-market outcome, skipping: %s", name)

    start_ts, end_ts = infer_history_window([party_event, winner_event])

    histories: Dict[str, pd.Series] = {
        "D": fetch_price_history(session, token_party_dem, start_ts, end_ts),
    }
    for name in sorted(set(selected_plus)):
        logging.info("Fetching %s (%s)", name, winner_lookup[name])
        histories[name] = fetch_price_history(session, winner_lookup[name], start_ts, end_ts)

    aligned = align_hourly(histories)
    aligned["B_DEM"] = aligned[selected_base].sum(axis=1, min_count=1) if selected_base else pd.NA
    aligned["B_DEM_PLUS"] = aligned[selected_plus].sum(axis=1, min_count=1) if selected_plus else pd.NA
    aligned["Delta_DEM"] = aligned["D"] - aligned["B_DEM"]
    aligned["Delta_DEM_PLUS"] = aligned["D"] - aligned["B_DEM_PLUS"]

    output_df = aligned.reset_index().rename(columns={"index": "time"})
    output_df["time"] = output_df["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    output_df = output_df[["time", "D", "B_DEM", "B_DEM_PLUS", "Delta_DEM", "Delta_DEM_PLUS"]]

    csv_path = os.path.join(output_dir, "dem_basket_comparison.csv")
    levels_plot_path = os.path.join(output_dir, "dem_basket_levels.png")
    deltas_plot_path = os.path.join(output_dir, "dem_basket_deltas.png")
    summary_path = os.path.join(output_dir, "dem_basket_summary.json")

    output_df.to_csv(csv_path, index=False)
    plot_frame = aligned.loc[aligned.index >= PLOT_START].copy()
    plot_levels(plot_frame[["D", "B_DEM", "B_DEM_PLUS"]], levels_plot_path)
    plot_deltas(plot_frame[["Delta_DEM", "Delta_DEM_PLUS"]], deltas_plot_path)

    valid = output_df.dropna()
    summary = {
        "token_party_dem": token_party_dem,
        "democrats_used": selected_base,
        "democrats_plus_used": selected_plus,
        "missing_names": missing_names,
        "missing_plus_names": missing_plus,
        "alias_matches": alias_matches,
        "party_source": {"type": "event", "slug": PARTY_EVENT_SLUG},
        "winner_source": {"type": "event", "slug": WINNER_EVENT_SLUG},
        "plot_start": PLOT_START.isoformat(),
        "history_start_ts": start_ts,
        "history_end_ts": end_ts,
        "rows": int(len(output_df)),
        "common_hourly_rows": int(len(valid)),
        "time_start": output_df["time"].iloc[0],
        "time_end": output_df["time"].iloc[-1],
        "delta_min": float(valid["Delta_DEM"].min()) if not valid.empty else None,
        "delta_mean": float(valid["Delta_DEM"].mean()) if not valid.empty else None,
        "delta_max": float(valid["Delta_DEM"].max()) if not valid.empty else None,
        "delta_plus_min": float(valid["Delta_DEM_PLUS"].min()) if not valid.empty else None,
        "delta_plus_mean": float(valid["Delta_DEM_PLUS"].mean()) if not valid.empty else None,
        "delta_plus_max": float(valid["Delta_DEM_PLUS"].max()) if not valid.empty else None,
    }

    with open(summary_path, "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    print(f"CSV: {csv_path}")
    print(f"Levels plot: {levels_plot_path}")
    print(f"Deltas plot: {deltas_plot_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
