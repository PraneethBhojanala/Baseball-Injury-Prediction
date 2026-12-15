"""Run with python -m unittest discover -s tests -v. No downloaded data required."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pitch_features import build_tables


def fixture():
    # Non-consecutive indices expose assignment of per-row values to grouped rows.
    return pd.DataFrame({
        "player_name": ["A"] * 3, "pitcher": [1] * 3, "game_date": ["2024-05-01"] * 3,
        "game_pk": [100] * 3, "ID": [4] * 3, "game_precedes_injury": [False] * 3,
        "pitch_of_game": [2, 4, 6], "release_speed": [88, 90, 92],
        "release_pos_z": [5, 6, 7], "release_spin_rate": [2300, 2200, 2100],
    }, index=[11, 45, 62])


class PitchFeaturesTest(unittest.TestCase):
    def test_all_pitches_contribute_to_each_mean(self):
        full, speed = build_tables(fixture())
        self.assertEqual(full.shape, (1, 15))
        row = full.iloc[0]
        for col, mean, std, slope in [
            ("release_speed", 90, 2, 1), ("release_pos_z", 6, 1, .5),
            ("release_spin_rate", 2200, 100, -50),
        ]:
            self.assertAlmostEqual(row[col + "_mean"], mean)
            self.assertAlmostEqual(row[col + "_std"], std)
            self.assertAlmostEqual(row[col + "_slope"], slope)
        self.assertEqual(speed.iloc[0].to_dict(),
                         {"mean": 90, "std": 2, "slope": 1, "game_precedes_injury": False})

    def test_doubleheaders_and_pitchers_are_separate_even_with_shared_date_id(self):
        first = fixture()
        second = first.assign(game_pk=101, release_speed=80)
        # Two pitchers can have the same display name and upstream name/date ID.
        other = first.assign(pitcher=2, release_speed=95)
        combined = pd.concat([first, second, other], ignore_index=True)
        full, speed = build_tables(combined.sample(frac=1, random_state=42))
        self.assertEqual(full.release_speed_mean.tolist(), [90, 80, 95])
        self.assertEqual(speed["mean"].tolist(), [90, 80, 95])

    def test_missing_spin_only_excludes_pitch_from_full_model(self):
        data = fixture()
        data.loc[11, "release_spin_rate"] = None
        full, speed = build_tables(data)
        self.assertEqual(full.release_speed_mean.tolist(), [91])
        self.assertEqual(speed["mean"].tolist(), [90])

    def test_no_defined_slope_for_a_single_pitch_or_a_constant_pitch_number(self):
        for sample in (fixture().iloc[:1], fixture().assign(pitch_of_game=1)):
            full, speed = build_tables(sample)
            self.assertTrue(full.empty and speed.empty)

    def test_conflicting_labels_do_not_silently_merge(self):
        data = fixture()
        data.loc[62, "game_precedes_injury"] = True
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            build_tables(data)

    def test_cli_keeps_original_csv_and_writes_tables_for_both_experiments(self):
        script = Path(__file__).resolve().parents[1] / "pitch_features.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "numerical_columns.csv"
            original.write_text("original analysis\n", encoding="utf-8")
            pitches = pd.concat([fixture(), fixture().assign(game_pk=101, ID=5,
                                game_date="2024-05-02", game_precedes_injury=True)])
            pitches.to_csv(root / "integrated_data.csv", index=False)
            subprocess.run([sys.executable, str(script)], cwd=root, check=True)
            self.assertEqual(original.read_text(encoding="utf-8"), "original analysis\n")
            full = pd.read_csv(root / "corrected" / "numerical_columns.csv")
            speed = pd.read_csv(root / "corrected" / "release_speed.csv")
            self.assertEqual(full["game_precedes_injury"].tolist(), [False, True])
            self.assertEqual(full.filter(regex="_(mean|std)$").shape, (2, 6))
            self.assertEqual(speed.columns.tolist(), ["slope", "mean", "std", "game_precedes_injury"])
            self.assertEqual(speed["mean"].tolist(), [90, 90])
            self.assertEqual(speed["game_precedes_injury"].tolist(), [False, True])
