import pandas as pd
import numpy as np
from typing import List, Dict

class FeatureEngineer:
    def __init__(self):
        self.feature_columns: List[str] = []

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        required = ['cpu_usage', 'memory_usage', 'network_in', 'network_out', 'request_count', 'response_time']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for feature engineering: {missing}")

        net_sum = df['network_in'] + df['network_out']
        max_net = net_sum.max()
        if pd.isna(max_net) or max_net == 0:
            net_norm = pd.Series(0, index=df.index)
        else:
            net_norm = net_sum / max_net

        df['resource_utilization'] = (
            df['cpu_usage'] * 0.4 +
            df['memory_usage'] * 0.3 +
            net_norm * 0.3
        )

        df['workload_intensity'] = (
            df['request_count'].astype(float) * df['response_time'].astype(float) * df['cpu_usage'].astype(float)
        )

        df['network_pressure'] = net_sum / 1000.0

        df['next_cpu_usage'] = df['cpu_usage'].shift(-1)
        df['next_request_count'] = df['request_count'].shift(-1)
        df['next_response_time'] = df['response_time'].shift(-1)

        df = df.dropna().reset_index(drop=True)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = {'next_cpu_usage', 'next_request_count', 'next_response_time'}
        self.feature_columns = [c for c in numeric_cols if c not in exclude]

        return df

    def get_correlation_features(self, df: pd.DataFrame, target: str, top_n: int = 10) -> List[str]:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in DataFrame")
        numeric_df = df.select_dtypes(include=[np.number])
        if target not in numeric_df.columns:
            raise ValueError(f"Target column '{target}' is not numeric and cannot be correlated")
        correlations = numeric_df.corr()[target].abs().sort_values(ascending=False)
        corrs = correlations.drop(labels=[target], errors='ignore')
        return corrs.head(top_n).index.tolist()
