# MLB pitcher injury analysis

**How can a model score 99.1% accuracy and miss every positive case?** This project joins MLB Statcast pitches with reported injury dates and examines how class imbalance affects four classifiers.

Team project by Luke Baylon, William Bench and Praneeth Bhojanala.

[Corrected feature builder](pitch_features.py) · [Synthetic tests](tests/test_pitch_features.py) · [Model code](baseball_models.Rmd) · [Saved R report](baseball_models.html)

The original analysis revealed a tradeoff between catching rare events and generating false alarms. A follow-up code review also identified a feature calculation that could reduce an entire game to the first pitch. The [new Python implementation](#corrected-feature-extraction) addresses that error and includes regression tests.

## Historical results

These results predate the aggregation fix below. The models have not been retrained on corrected features. The [saved report](baseball_models.html) contains 80,099 observations. Only 749 (0.94%) carry the positive label. On a random 25% holdout, logistic regression produced the following results at two decision thresholds.

| Threshold | Positives detected | False positives | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 0 of 179 | 0 | 99.11% | 50.00% |
| 0.01 | 82 of 179 | 7,120 | 63.96% | 54.97% |

At the lower threshold, recall reached **45.81%**, but precision was only **1.14%**. The additional detections came with roughly 87 false alarms per correct flag. Naive Bayes, a polynomial SVM and a decision tree trained with SMOTE also missed all 179 positives at their reported settings.

These figures come from the archived confusion matrices. The table treats label 1 as the event of interest. The R report uses class 0 as its default positive class, so its printed sensitivity refers to the other class.

## How the dataset was built

1. [Python collection](statcast_raw.py) requests MLB Statcast pitches for 2020–2024 via `pybaseball`. [FanGraphs parsing](fangraphs_raw.py) extracts pitcher injuries from archived HTML tables and skips undisclosed cases.
2. [Label construction](precedes_injury.py) finds the latest game date on or before each recorded injury or surgery date for a matching player name. It marks that player's pitches on that date. This is a retrospective proxy with no fixed prediction horizon.
3. The [Python notebook](make_numerical_columns.ipynb) starts from 2,686,491 integrated pitch rows in the saved run. It groups observations by player name and date and derives features from release speed, vertical release position and spin rate.
4. The [R analysis](baseball_models.Rmd) uses the six columns named as means and standard deviations. The notebook also computes slopes for separate Python experiments.

## Corrected feature extraction

The original [feature notebook](make_numerical_columns.ipynb) and [speed experiment](release_speed.ipynb) used `mean(axis=1)` on single-column frames. This returned one value per pitch. Assigning those values to a one-row summary could preserve the first pitch instead of averaging the whole appearance.

[The corrected builder](pitch_features.py) calculates means, sample standard deviations and least-squares slopes per pitcher ID and game ID. This also separates doubleheaders. It requires two distinct pitch numbers for a slope and keeps the two experiments' separate missing-data filters. For example, pitches at 88, 90 and 92 mph should produce a 90 mph mean regardless of row order.

### Run the tests without downloading pitch data

Use Python 3.11 in a virtual environment. The [GitHub Actions workflow](.github/workflows/features.yml) runs these same commands. The tests use synthetic pitches, including a doubleheader and two pitchers with the same display name.

```sh
python -m pip install pandas==2.2.2
python -m unittest discover -s tests -v
```

### Rebuild the tables

If you have `integrated_data.csv` and pandas installed, run `python pitch_features.py` from the repository root. To start from raw data, use Poetry to install the full project dependencies and run the collection pipeline. The Statcast download requires network access and substantial memory and disk space.

```sh
poetry install --no-root
poetry run python -c "from pathlib import Path; Path('cleaned_csvs').mkdir(exist_ok=True)"
poetry run python main.py
poetry run python pitch_features.py
```

The builder writes `corrected/numerical_columns.csv` and `corrected/release_speed.csv`. Keep generated CSVs out of Git. The original notebooks and report remain unchanged. To evaluate the corrected features, copy `baseball_models.Rmd` into `corrected/` and render that copy with R Markdown. The R script reads `numerical_columns.csv` from its working directory.

## What to validate next

- **Labels.** The upstream injury join still uses player names and calendar dates. Separating appearances in the feature table cannot resolve which game an injury record belongs to. Validate stable identity and define a fixed prediction horizon before treating this as a forecasting task.
- **Evaluation.** Hold out later seasons and evaluate unseen pitchers separately. Apply oversampling within each training fold. Choose thresholds on validation data and report precision-recall curves and false alarms on an untouched test set.
