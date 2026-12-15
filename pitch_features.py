"""Build corrected feature tables without rewriting the archived notebooks."""
from pathlib import Path

import pandas as pd


KEY = ["pitcher", "game_pk"]
META = ["player_name", "pitcher", "game_date", "game_pk", "ID", "game_precedes_injury"]
MEASURES = ["release_speed", "release_pos_z", "release_spin_rate"]


def summarize(pitches, measures):
    """One observation per pitcher and game, using at least two complete pitches."""
    frame = pitches[META + ["pitch_of_game"] + measures].dropna()
    groups = frame.groupby(KEY, sort=True)
    if (groups[META].nunique() > 1).any().any():
        raise ValueError("Inconsistent metadata or labels within one pitcher/game")

    result = groups[META].first()
    # The slope of the least-squares line with an intercept is sum(dx*y)/sum(dx²).
    dx = frame["pitch_of_game"] - groups["pitch_of_game"].transform("mean")
    keys = [frame[k] for k in KEY]
    denom = dx.pow(2).groupby(keys).sum()
    for col in measures:
        result[col + "_slope"] = (dx * frame[col]).groupby(keys).sum() / denom
        result[col + "_mean"] = groups[col].mean()
        result[col + "_std"] = groups[col].std(ddof=1)
    # Singleton groups and groups without distinct pitch numbers have no slope.
    return result.loc[denom > 0].reset_index(drop=True)


def build_tables(pitches):
    # The full notebook filters incomplete rows after excluding these four fields.
    full = pitches.drop(columns=["at_bat_number", "pitch_name", "sz_top", "sz_bot"],
                        errors="ignore").dropna()
    numerical = summarize(full, MEASURES)
    # The original speed-only experiment does not require valid spin data.
    speed = summarize(pitches, ["release_speed"])[
        ["release_speed_slope", "release_speed_mean", "release_speed_std", "game_precedes_injury"]
    ]
    speed.columns = ["slope", "mean", "std", "game_precedes_injury"]
    return numerical, speed


if __name__ == "__main__":
    data = pd.read_csv("integrated_data.csv", low_memory=False)
    features, speed_only = build_tables(data)
    out = Path("corrected")
    out.mkdir(exist_ok=True)
    features.to_csv(out / "numerical_columns.csv", index=False)
    speed_only.to_csv(out / "release_speed.csv", index=False)
