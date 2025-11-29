import pandas as pd
from typing import Tuple, List

class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_data(self) -> pd.DataFrame:
        try:
            df = pd.read_csv(self.file_path, parse_dates=['timestamp'])
        except FileNotFoundError as e:
            raise FileNotFoundError(f"CSV file not found: {self.file_path}") from e
        except pd.errors.ParserError as e:
            raise ValueError(f"Failed to parse CSV: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error while reading {self.file_path}: {e}") from e

        if 'timestamp' not in df.columns:
            raise ValueError("Required column 'timestamp' not found in CSV")

        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='raise')
            except Exception as e:
                raise ValueError(f"Could not convert 'timestamp' to datetime: {e}") from e

        df = df.sort_values('timestamp').reset_index(drop=True)
        return df

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        required_columns = [
            'timestamp', 'cpu_usage', 'memory_usage',
            'network_in', 'network_out', 'request_count', 'response_time'
        ]
        missing = [c for c in required_columns if c not in df.columns]
        return (len(missing) == 0, missing)
