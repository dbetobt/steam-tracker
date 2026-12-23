import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "YOUR_THE_ODDS_API_KEY")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "YOUR_DISCORD_WEBHOOK_URL")

# Sports to check automatically (empty windows cost 0 credits)
SPORTS = [
    "americanfootball_nfl",
    "americanfootball_ncaaf",
    "basketball_nba",
    "basketball_ncaab",
]

# Up to 10 books = 1 region unit on The Odds API
BOOKMAKERS = "pinnacle,circa,draftkings,fanduel,betmgm,caesars"
MARKETS = "spreads"  # Keep to 'spreads' for half the credit burn; use 'spreads,totals' if desired
SHARP_BOOK = "pinnacle"

# Polling & Detection Settings
POLL_INTERVAL_SEC = 120       # Poll every 2 minutes
PREGAME_WINDOW_HOURS = 2.5    # Only pull games starting in the next 2.5 hours
STEAM_WINDOW_MIN = 6          # Lookback window for sudden spikes (matches 2-min cadence)
HOLD_WINDOW_MIN = 14          # Post-spike window to confirm stickiness vs. snap-back
MIN_EFF_MOVE = 0.40           # Effective line move threshold (~0.40 pts or heavy vig shift)
MIN_RETAIL_BOOKS = 2          # Retail books required to confirm cross-book cascade
MIN_CREDITS_BUFFER = 500      # Auto-stop if remaining credits drop below this

# Storage path (change to /content/drive/MyDrive/... in Colab)
SNAPSHOT_CSV = "steam_snapshots.csv"


# =====================================================================
# 2. ODDS & EFFECTIVE LINE HELPERS
# =====================================================================
def american_to_implied_prob(odds: float) -> float:
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)


def american_to_decimal(odds: float) -> float:
    if odds < 0:
        return round(1.0 + (100.0 / abs(odds)), 4)
    return round(1.0 + (odds / 100.0), 4)


def compute_effective_line(df: pd.DataFrame, prob_per_half_pt: float = 0.025) -> pd.DataFrame:
    """Combines spread + no-vig probability into one continuous line-equivalent metric."""
    out = df.copy()
    p_side = out["price"].apply(american_to_implied_prob)
    p_opp = out["opp_price"].apply(american_to_implied_prob)
    no_vig_p = p_side / (p_side + p_opp)
    vig_point_adj = (no_vig_p - 0.50) / (prob_per_half_pt * 2.0)
    out["effective_line"] = out["point"] - vig_point_adj
    return out


def check_soft_book_lag(
    latest_df: pd.DataFrame,
    game_id: str,
    sharp_book: str = "pinnacle",
    min_ev: float = 0.02,
) -> list[str]:
    """Compares retail books against Pinnacle's no-vig fair decimal odds for one game."""
    g = latest_df[latest_df["game_id"] == game_id]
    sharp = g[g["book"] == sharp_book]
    if sharp.empty:
        return []

    s_row = sharp.iloc[0]
    p_home_raw = american_to_implied_prob(s_row["price"])
    p_away_raw = american_to_implied_prob(s_row["opp_price"])
    total_p = p_home_raw + p_away_raw

    p_home_fair = p_home_raw / total_p
    p_away_fair = p_away_raw / total_p
    fair_home_dec = 1.0 / p_home_fair
    fair_away_dec = 1.0 / p_away_fair
    sharp_home_pt = s_row["point"]
    sharp_away_pt = -sharp_home_pt

    hits = []
    for _, row in g[g["book"] != sharp_book].iterrows():
        soft_home_pt = row["point"]
        soft_away_pt = -soft_home_pt
        home_dec = american_to_decimal(row["price"])
        away_dec = american_to_decimal(row["opp_price"])

        # Check Home side (+EV and same or better spread than Pinnacle)
        ev_home = (p_home_fair * home_dec) - 1.0
        if soft_home_pt >= sharp_home_pt and ev_home >= min_ev:
            hits.append(
                f"{row['book']} Home `{soft_home_pt:+.1f}` @ `{home_dec:.2f}` "
                f"(Fair `{fair_home_dec:.2f}`, `+{ev_home*100:.1f}% EV`)"
            )

        # Check Away side (+EV and same or better spread than Pinnacle)
        ev_away = (p_away_fair * away_dec) - 1.0
        if soft_away_pt >= sharp_away_pt and ev_away >= min_ev:
            hits.append(
                f"{row['book']} Away `{soft_away_pt:+.1f}` @ `{away_dec:.2f}` "
                f"(Fair `{fair_away_dec:.2f}`, `+{ev_away*100:.1f}% EV`)"
            )

    return hits


def fetch_sport_snapshot(sport_key: str) -> tuple[list[dict], int | None]:
    """Fetches pregame spreads inside the next PREGAME_WINDOW_HOURS. Returns (rows, credits_remaining)."""
    now_utc = datetime.now(timezone.utc)
    end_utc = now_utc + timedelta(hours=PREGAME_WINDOW_HOURS)

    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "bookmakers": BOOKMAKERS,
        "markets": MARKETS,
        "oddsFormat": "american",
        "commenceTimeFrom": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commenceTimeTo": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()

    remaining = resp.headers.get("x-requests-remaining")
    remaining_int = int(remaining) if remaining is not None else None
    games = resp.json()

    if not games:
        return [], remaining_int

    snap_ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []

    for game in games:
        game_id = f"{game['away_team']} @ {game['home_team']}"
        home_team = game["home_team"]
        commence_time = game["commence_time"]

        for bm in game.get("bookmakers", []):
            book_key = bm["key"]
            for market in bm.get("markets", []):
                if market["key"] != "spreads":
                    continue
                outcomes = market.get("outcomes", [])
                if len(outcomes) != 2:
                    continue

                # Anchor every snapshot to the home team's spread so signs match across books
                home_out = next((o for o in outcomes if o["name"] == home_team), None)
                away_out = next((o for o in outcomes if o["name"] != home_team), None)
                if not home_out or not away_out or "point" not in home_out:
                    continue

                rows.append(
                    {
                        "timestamp": snap_ts,
                        "sport": sport_key,
                        "game_id": game_id,
                        "commence_time": commence_time,
                        "book": book_key,
                        "home_team": home_team,
                        "point": float(home_out["point"]),
                        "price": float(home_out["price"]),
                        "opp_price": float(away_out["price"]),
                    }
                )

    return rows, remaining_int


# =====================================================================
# 3. STEAM VS. HEAD-FAKE DETECTOR
# =====================================================================
def detect_alerts(
    snapshots: pd.DataFrame,
    alerted_keys: set,
    sharp_book: str = SHARP_BOOK,
    steam_window_min: int = STEAM_WINDOW_MIN,
    hold_window_min: int = HOLD_WINDOW_MIN,
    min_eff_move: float = MIN_EFF_MOVE,
    min_retail_books: int = MIN_RETAIL_BOOKS,
    snapback_ratio: float = 0.60,
    stickiness_ratio: float = 0.75,
) -> list[dict]:
    if snapshots.empty:
        return []

    df = snapshots.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Use tighter half-point weighting for football vs. basketball
    def get_prob_weight(sport: str) -> float:
        return 0.025 if "football" in sport else 0.017

    new_alerts = []
    for (sport, game_id), gdf in df.groupby(["sport", "game_id"]):
        gdf = compute_effective_line(gdf, prob_per_half_pt=get_prob_weight(sport))

        pivot = (
            gdf.pivot_table(
                index="timestamp",
                columns="book",
                values="effective_line",
                aggfunc="last",
            )
            .resample("2min")
            .last()
            .ffill()
        )

        # Convert minute windows to 2-minute step counts
        s_steps = max(1, steam_window_min // 2)
        h_steps = max(1, hold_window_min // 2)

        if sharp_book not in pivot.columns or len(pivot) <= s_steps + h_steps:
            continue

        retail_cols = [c for c in pivot.columns if c != sharp_book]
        if not retail_cols:
            continue

        retail_mean = pivot[retail_cols].mean(axis=1)

        # Check the latest index that has completed its post-spike hold window
        idx = len(pivot) - 1 - h_steps
        t_now = pivot.index[idx]
        dedup_key = f"{game_id}_{t_now.strftime('%Y%m%d%H%M')}"
        if dedup_key in alerted_keys:
            continue

        pin_delta = pivot[sharp_book].iloc[idx] - pivot[sharp_book].iloc[idx - s_steps]
        ret_deltas = pivot[retail_cols].iloc[idx] - pivot[retail_cols].iloc[idx - s_steps]
        ret_mean_delta = retail_mean.iloc[idx] - retail_mean.iloc[idx - s_steps]

        trigger_delta = pin_delta if abs(pin_delta) >= abs(ret_mean_delta) else ret_mean_delta
        if abs(trigger_delta) < min_eff_move:
            continue

        direction = np.sign(trigger_delta)
        retail_followers = int(
            ((np.sign(ret_deltas) == direction) & (ret_deltas.abs() >= min_eff_move * 0.6)).sum()
        )
        pin_confirmed = (np.sign(pin_delta) == direction) and (abs(pin_delta) >= min_eff_move * 0.6)

        pin_post = pivot[sharp_book].iloc[idx + h_steps] - pivot[sharp_book].iloc[idx]
        ret_post = retail_mean.iloc[idx + h_steps] - retail_mean.iloc[idx]

        pin_retained = 1.0 + (pin_post / pin_delta) if abs(pin_delta) > 1e-6 else 0.0
        ret_retained = 1.0 + (ret_post / ret_mean_delta) if abs(ret_mean_delta) > 1e-6 else 0.0

        if pin_confirmed and retail_followers >= min_retail_books and pin_retained >= stickiness_ratio:
            signal = "SUSTAINED_SHARP_STEAM"
        elif (
            (pin_confirmed and pin_retained <= (1.0 - snapback_ratio))
            or (
                not pin_confirmed
                and retail_followers >= min_retail_books
                and ret_retained <= (1.0 - snapback_ratio)
            )
        ):
            signal = "HEAD_FAKE_SNAPBACK"
        else:
            continue

        home_team = gdf["home_team"].iloc[-1]
        side_label = f"{home_team} (Home)" if direction < 0 else f"Away vs {home_team}"

        alerted_keys.add(dedup_key)
        new_alerts.append(
            {
                "sport": sport,
                "game_id": game_id,
                "spike_time_utc": t_now.strftime("%H:%M UTC"),
                "signal": signal,
                "side": side_label,
                "pinnacle_move": round(float(pin_delta), 2),
                "retail_mean_move": round(float(ret_mean_delta), 2),
                "retail_books_moved": retail_followers,
                "pinnacle_retained_pct": round(float(pin_retained * 100), 1),
                "retail_retained_pct": round(float(ret_retained * 100), 1),
            }
        )

    return new_alerts


# =====================================================================
# 4. DISCORD WEBHOOK ALERT
# =====================================================================
def send_discord_alert(alert: dict) -> None:
    if not DISCORD_WEBHOOK_URL or "YOUR_DISCORD" in DISCORD_WEBHOOK_URL:
        print(f"[ALERT - No Webhook Set] {alert}")
        return

    is_steam = alert["signal"] == "SUSTAINED_SHARP_STEAM"
    emoji = "🚨" if is_steam else "🪤"
    title = f"{emoji} {alert['signal']} | {alert['game_id']}"

    lag_lines = alert.get("lag_hits", [])
    lag_block = f"\n> **+EV Lagging Books:** " + " | ".join(lag_lines) if lag_lines else ""

    msg = (
        f"**{title}**\n"
        f"> **Sport:** `{alert['sport']}` | **Spike:** `{alert['spike_time_utc']}`\n"
        f"> **Direction:** {alert['side']}\n"
        f"> **Pinnacle Move:** `{alert['pinnacle_move']:+.2f} pts` (Retained: `{alert['pinnacle_retained_pct']}%`)\n"
        f"> **Retail Mean Move:** `{alert['retail_mean_move']:+.2f} pts` across `{alert['retail_books_moved']}` books (Retained: `{alert['retail_retained_pct']}%`)"
        f"{lag_block}"
    )

    resp = requests.post(DISCORD_WEBHOOK_URL, json={"content": msg}, timeout=10)
    print(f"Discord webhook status: {resp.status_code}")


# =====================================================================
# 5. MAIN POLLING LOOP
# =====================================================================
def run_polling_loop(max_iterations: int | None = None) -> None:
    """Runs up to max_iterations (90 × 2 min = 3 hours). Set None to use DURATION_MINUTES."""
    if max_iterations is None:
        duration_mins = int(os.getenv("DURATION_MINUTES", "180"))
        max_iterations = max(1, duration_mins // 2)

    if os.path.exists(SNAPSHOT_CSV):
        history_df = pd.read_csv(SNAPSHOT_CSV)
    else:
        history_df = pd.DataFrame()

    alerted_keys = set()
    iteration = 0

    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        cycle_rows = []
        credits_left = None

        for sport in SPORTS:
            try:
                rows, remaining = fetch_sport_snapshot(sport)
                cycle_rows.extend(rows)
                if remaining is not None:
                    credits_left = remaining
                if rows:
                    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {sport}: {len(rows)} rows fetched.")
            except Exception as e:
                print(f"Error fetching {sport}: {e}")

        if credits_left is not None and credits_left < MIN_CREDITS_BUFFER:
            print(f"Stopping: remaining credits ({credits_left}) dropped below buffer ({MIN_CREDITS_BUFFER}).")
            break

        if cycle_rows:
            new_df = pd.DataFrame(cycle_rows)
            history_df = pd.concat([history_df, new_df], ignore_index=True)

            # Append to CSV incrementally
            write_header = not os.path.exists(SNAPSHOT_CSV)
            new_df.to_csv(SNAPSHOT_CSV, mode="a", header=write_header, index=False)

            # Keep only the last 3 hours in memory for fast detection
            cutoff = pd.Timestamp.now(timezone.utc) - timedelta(hours=3)
            history_df["timestamp"] = pd.to_datetime(history_df["timestamp"], utc=True)
            history_df = history_df[history_df["timestamp"] >= cutoff]

            alerts = detect_alerts(history_df, alerted_keys)
            for alert in alerts:
                alert["lag_hits"] = check_soft_book_lag(new_df, alert["game_id"], sharp_book=SHARP_BOOK)
                send_discord_alert(alert)
        else:
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] No games in pregame window (0 credits used).")

        if credits_left is not None:
            print(f"Credits remaining: {credits_left}")

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_polling_loop()
