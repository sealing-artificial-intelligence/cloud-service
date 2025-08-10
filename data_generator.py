import optuna
from sdv.metadata import SingleTableMetadata
from sdv.single_table import TVAESynthesizer
from scipy.stats import ks_2samp
import numpy as np
import pandas as pd

def ks_score_with_pvalue(original, synthetic):
    numeric_cols = original.select_dtypes(include=['float', 'int']).columns
    stats = []
    pvals = []

    for col in numeric_cols:
        orig_col = original[col].dropna()
        synth_col = synthetic[col].dropna()

        if len(orig_col) == 0 or len(synth_col) == 0:
            continue
        if orig_col.nunique() <= 1 or synth_col.nunique() <= 1:
            continue

        stat, p = ks_2samp(orig_col, synth_col)

        if np.isnan(stat) or np.isnan(p):
            continue

        stats.append(stat)
        pvals.append(p)

    if not stats:
        return 1e6

    mean_stat = np.mean(stats)
    mean_pval = np.mean(pvals)

    penalty = 0
    if mean_pval < 0.05:
        penalty = (0.05 - mean_pval) * 10

    score = mean_stat + penalty
    if np.isnan(score) or np.isinf(score):
        return 1e6

    return score

def generate_general_purpose_data(original_df):
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=original_df)

    synthesizer = TVAESynthesizer(metadata)
    synthesizer.fit(original_df)

    def objective(trial):
        try:
            num_rows = trial.suggest_int("num_rows", 1000, 150000, step=1000)
            synthetic_data = synthesizer.sample(num_rows=num_rows)
            synthetic_data = synthetic_data[original_df.columns]

            score = ks_score_with_pvalue(original_df, synthetic_data)
            if np.isnan(score) or np.isinf(score):
                return 1e6
            return score

        except Exception as e:
            print(f"Objective trial error: {e}")
            return 1e6

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=4)

    best_num_rows = study.best_params["num_rows"]
    best_synthetic_data = synthesizer.sample(num_rows=best_num_rows)
    return best_synthetic_data[original_df.columns]
