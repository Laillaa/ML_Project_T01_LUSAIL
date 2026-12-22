# F1 Tyre Strategy Prediction: final model (Team T01_LUSAIL)

This notebook, `F1_Final_submission.ipynb`, produces our final Kaggle submission for the S403011 Machine Learning competition, *Formula 1 Tyre Strategy* (University of Geneva, Fall 2026).

For every car still running at a random cutoff between 30% and 50% of a race, it predicts the probability of each compound at the next pit stop (SOFT, MEDIUM, HARD, WET_OR_INTER) or NONE. Predictions are evaluated with the multiclass log loss.

| Submission | Local OOF log loss (two partitions) | Kaggle |
|---|---|---|
| Stable eight-model ensemble (section 39) | 1.00151 / 1.02151 | 1.0711 |
| **Final: ensemble + strategy adjustments (section 50)** | **0.99095 / 1.01108** | **1.0691** |

## Required files

Place these files in the notebook's folder:

| File | Content |
|---|---|
| `train_laps.parquet`, `test_laps.parquet` | raw competition data |
| `cleaned_train_laps_v2_3.parquet`, `cleaned_test_laps.parquet` | cleaned copies produced by the team's cleaning notebook (see the repository) |
| `sample_submission.csv` | submission template (1,740 rows) |
| `ensemble_checkpoints/` | cached predictions of every experiment |

The notebook writes every trained model's predictions to `ensemble_checkpoints/`. If the folder is present, all experiments are reloaded instead of retrained, and the notebook runs in a few minutes. Without it, sections 7–38 retrain about 100 models.

## Environment

Tested with Python 3.14. Packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `joblib`, `threadpoolctl`.

```bash
pip install numpy pandas scipy scikit-learn xgboost lightgbm catboost joblib threadpoolctl
```

## How to run

1. Put the files above in the same folder as the notebook. If your file names differ (for example `cleaned_test_laps-1.parquet`), adjust the paths in section 1.2.
2. Run the notebook from top to bottom. Sections 1–39 build the stable ensemble and write `submission_stable_ensemble_v1.csv`.
3. Sections 40–50 analyse the stable ensemble and apply the final adjustments. Section 40.1 reloads two files:
   - `ensemble_checkpoints/stable_original_recovered65.npz`, the out-of-fold predictions of the stable ensemble, created in section 65 of the team notebook;
   - `submission_stable_ensemble_v1_replay_20261220_210921_982300.csv`, a copy of the section 39 submission.

   If these files are missing, recreate them right after section 39 from `stable_calibration_bank["temperature"]`, `reference_idx` and the file written in section 39.
4. **Check**: section 40.1 must print a mean CV of 1.01151. If it does, the run reproduces our model.

No output file is ever overwritten: a rerun adds a timestamp to the file name.

## Notebook structure

| Sections | Content |
|---|---|
| **Part I. Data preparation and validation** | |
| 1–3 | Data loading and integrity checks; preprocessing (restores five raw columns, adds missing-value indicators); generation of the 1,186 admissible cutoffs (30–50% of each race) |
| 4 | Modelling datasets: last visible lap of each car at each cutoff (20,081 rows; 8,045 reference rows, five cutoffs per race) |
| 5–6 | Feature engineering (V1, 143 predictors); validation framework (`GroupKFold`, 5 folds of 19 races) |
| **Model development** | |
| 7–10 | Automated training, screening of seven model families, data augmentation (all cutoffs), hyperparameter tuning |
| 11–14 | Preliminary, multi-seed and hybrid ensembles; specialised binary models |
| 15–24 | Strategic features (V2, 169 predictors), neural networks, calibration, fold-safe circuit histories (V3, 182 predictors) |
| 25–31 | Feature selection without identifiers or raw telemetry (V4), boosting, linear and non-linear models |
| 32 | Global ensemble optimisation over 86 candidates |
| 33–37 | Robustness on a second race partition (seed 2027), robust wet-tyre model, weights fitted on both partitions, temperature scaling |
| 38–39 | Final training on all 95 races and submission (Kaggle 1.0711) |
| **Analysis and refinement** | |
| 40 | Generalisation and error analysis of the stable ensemble |
| 41–45 | Tested ideas that were not retained: distance-to-go model, weather adjustment, weight regularisation, calibration changes |
| 46 | Red-flag adjustment: P(NONE) capped at 0.05 when the oracle announces a red flag |
| 47–48 | Two-compound rule: probability of refitting the only dry compound used so far multiplied by 0.5 |
| 49–50 | Final audit; HARD-specific factor 0.25; export of the final submission (Kaggle 1.0691) |

## Outputs

| File | Description |
|---|---|
| `submission_stable_ensemble_v1.csv` | stable eight-model ensemble (Kaggle 1.0711) |
| `T01_LUSAIL_strategy_candidate.csv` | ensemble + red-flag cap + two-compound adjustment (section 49) |
| `T01_LUSAIL_strategy_hard025.csv` | **final submission**, with the HARD factor 0.25 added (section 50, Kaggle 1.0691) |

## Related notebooks

- **Team notebook** (`F1_Ensemble_sousso+iness+maude&maude+iness.ipynb`, in the repository): blends of the three team pipelines (local 0.970 and 0.958, Kaggle 1.1012 and 1.0813). These blends were not retained. Its section 65 creates `stable_original_recovered65.npz`.
- **The two other pipelines**: notebooks 01–09 (random forest + XGBoost) and the hierarchical pipeline (`Iness_2nd_Submission_Advanced_Optimization.ipynb`).
