import pandas as pd
import numpy as np
import pytest

def test_vectorization_parity():
    np.random.seed(42)
    df = pd.DataFrame({
        'feature_a': np.random.normal(0, 1, 1000),
        'feature_b': np.random.normal(5, 2, 1000),
        'threshold_flag': np.random.choice([0, 1], 1000)
    })

    results = []
    for index, row in df.iterrows():
        if row['threshold_flag'] == 1:
            results.append(row['feature_a'] * row['feature_b'])
        else:
            results.append(row['feature_a'] / row['feature_b'])
    
    df['result_loop'] = pd.Series(results)

    df['result_vec'] = np.where(
        df['threshold_flag'] == 1,
        df['feature_a'] * df['feature_b'],
        df['feature_a'] / df['feature_b']
    )

    pd.testing.assert_series_equal(
        df['result_loop'],
        df['result_vec'],
        check_names=False,
        check_exact=False,
        atol=1e-8
    )