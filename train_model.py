import os
import yaml
import joblib
import logging
import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.feature_engineer import FeatureEngineer
from src.models import WorkloadPredictor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def main():
    cfg_path = 'config/config.yaml'
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("config/config.yaml not found")
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    os.makedirs('models/saved_models', exist_ok=True)

    loader = DataLoader(cfg['data']['file_path'])
    df = loader.load_data()
    valid, missing = loader.validate_data(df)
    if not valid:
        raise ValueError(f"Invalid data format: missing {missing}")

    pre = DataPreprocessor()
    df_filled = pre.handle_missing_values(df)
    df_time = pre.create_features(df_filled, window_size=cfg['data'].get('window_size', 5))

    fe = FeatureEngineer()
    df_features = fe.engineer_features(df_time)

    target_col = cfg['data'].get('target_column', 'next_response_time')
    if target_col not in df_features.columns:
        raise ValueError(f"target {target_col} not found")

    exclude = {'timestamp', 'next_cpu_usage', 'next_request_count', 'next_response_time'}
    feature_cols = [c for c in df_features.columns if c not in exclude and c != target_col]

    scaled_df, scalers = pre.scale_features(df_features, feature_cols, scaler_type=cfg['data'].get('scaler','standard'))

    X_all = scaled_df[feature_cols].values
    y_all = df_features[target_col].values

    model_type = cfg['model'].get('type','ensemble')
    test_size = cfg['data'].get('test_size', 0.2)

    if model_type == 'lstm':
        seq_len = cfg['model'].get('sequence_length', 10)
        combined_cols = feature_cols + [target_col]
        combined_arr = scaled_df[combined_cols].values
        X_seq, y_seq = pre.prepare_sequences(combined_arr, sequence_length=seq_len, target_column_index=len(feature_cols), multivariate_target=False)
        split = int((1-test_size)*len(X_seq))
        X_train, X_test = X_seq[:split], X_seq[split:]
        y_train, y_test = y_seq[:split], y_seq[split:]
    else:
        X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=test_size, shuffle=False)

    predictor = WorkloadPredictor(model_type=model_type)
    if model_type == 'ensemble':
        predictor.train_ensemble(X_train, y_train)
    else:
        predictor.train_lstm(X_train, y_train, X_val=X_test, y_val=y_test, epochs=cfg['model'].get('epochs',20), batch_size=cfg['model'].get('batch_size',32))

    metrics = predictor.evaluate(X_test, y_test)
    logger.info("Model metrics: %s", metrics)

    basepath = cfg['model'].get('saved_model_basepath','models/saved_models/workload_predictor')
    predictor.save_model(basepath)
    joblib.dump(scalers, 'models/saved_models/scalers.joblib')
    logger.info("Saved models and scalers to models/saved_models/")

if __name__ == "__main__":
    main()
