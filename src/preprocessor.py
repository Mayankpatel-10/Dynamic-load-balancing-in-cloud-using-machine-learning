import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class DataPreprocessor:
    def __init__(self):
        self.scalers: Dict[str, Any] = {}
        self.feature_columns: Optional[List[str]] = None

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        subset: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        df = df.copy()
        if subset is None:
            possible = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in df.columns:
                possible.append('timestamp')
            subset = list(dict.fromkeys(possible))
        df.loc[:, subset] = df.loc[:, subset].ffill(limit=limit).bfill(limit=limit)
        return df

    def detect_anomalies(self, df: pd.DataFrame, column: str, threshold: float = 3.0) -> pd.DataFrame:
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found in DataFrame")
        col = df[column].astype(float)
        std = col.std()
        if std == 0 or np.isnan(std):
            return df.copy()
        z_scores = np.abs((col - col.mean()) / std)
        return df.loc[z_scores < threshold].copy()

    def create_features(self, df: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
        df = df.copy()
        if 'timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='raise')
        required = ['cpu_usage', 'memory_usage', 'request_count']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for feature creation: {missing}")

        for lag in range(1, window_size + 1):
            df[f'cpu_lag_{lag}'] = df['cpu_usage'].shift(lag)
            df[f'memory_lag_{lag}'] = df['memory_usage'].shift(lag)
            df[f'requests_lag_{lag}'] = df['request_count'].shift(lag)

        df['cpu_rolling_mean'] = df['cpu_usage'].rolling(window=window_size, min_periods=1).mean()
        df['cpu_rolling_std'] = df['cpu_usage'].rolling(window=window_size, min_periods=1).std().fillna(0.0)
        df['requests_rolling_mean'] = df['request_count'].rolling(window=window_size, min_periods=1).mean()

        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        else:
            df['hour'] = 0
            df['day_of_week'] = 0
            df['is_weekend'] = 0

        df['cpu_change'] = df['cpu_usage'].diff().fillna(0.0)
        df['requests_change'] = df['request_count'].diff().fillna(0.0)

        df = df.dropna().reset_index(drop=True)
        return df

    def scale_features(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        scaler_type: str = 'standard'
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if scaler_type not in ('standard', 'minmax'):
            raise ValueError("scaler_type must be 'standard' or 'minmax'")
        scaler_cls = StandardScaler if scaler_type == 'standard' else MinMaxScaler
        scaled_data = df.copy()
        self.feature_columns = [c for c in feature_columns if c in df.columns]
        for column in self.feature_columns:
            if column not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[column]):
                continue
            scaler = scaler_cls()
            values = df[[column]].values.reshape(-1, 1)
            try:
                scaled = scaler.fit_transform(values)
                scaled_data[column] = scaled.reshape(-1)
                self.scalers[column] = scaler
            except Exception:
                continue
        return scaled_data, self.scalers

    def prepare_sequences(
        self,
        data: np.ndarray,
        sequence_length: int = 10,
        target_column_index: Optional[int] = None,
        multivariate_target: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_samples, n_features = arr.shape
        if n_samples <= sequence_length:
            raise ValueError("Not enough data to create sequences with the given sequence_length")
        X = []
        y = []
        if multivariate_target:
            for i in range(sequence_length, n_samples):
                X.append(arr[i-sequence_length:i, :])
                y.append(arr[i, :])
        else:
            if target_column_index is None:
                target_column_index = n_features - 1
            for i in range(sequence_length, n_samples):
                X.append(arr[i-sequence_length:i, :])
                y.append(arr[i, target_column_index])
        return np.array(X), np.array(y)
