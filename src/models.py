import numpy as np
from typing import Tuple, Dict, Any
import joblib
import os
import logging

logger = logging.getLogger(__name__)

# For ensemble
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# For LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

class WorkloadPredictor:
    def __init__(self, model_type: str = 'ensemble'):
        self.model_type = model_type
        self.models: Dict[str, Any] = {}

    def build_lstm_model(self, input_shape: Tuple[int, int]):
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer=Adam(0.001), loss='mse', metrics=['mae'])
        return model

    def train_ensemble(self, X_train, y_train):
        models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'xgboost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
            'lightgbm': LGBMRegressor(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        for name, mdl in models.items():
            logger.info(f"Training {name}...")
            mdl.fit(X_train, y_train)
            self.models[name] = mdl

    def train_lstm(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=32):
        if X_train.ndim != 3:
            raise ValueError("X_train must be 3D for LSTM: (samples, timesteps, features)")
        self.models['lstm'] = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))
        val_data = (X_val, y_val) if X_val is not None else None
        history = self.models['lstm'].fit(X_train, y_train, validation_data=val_data, epochs=epochs, batch_size=batch_size, verbose=1, shuffle=False)
        return history

    def predict(self, X):
        if self.model_type == 'ensemble' and self.models:
            preds = []
            for model in self.models.values():
                p = model.predict(X)
                preds.append(np.array(p).reshape(-1))
            stacked = np.vstack(preds)
            return np.mean(stacked, axis=0)
        elif 'lstm' in self.models:
            p = self.models['lstm'].predict(X)
            return np.array(p).reshape(-1)
        else:
            raise ValueError("No trained models available")

    def evaluate(self, X_test, y_test):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        preds = self.predict(X_test)
        return {
            'mae': float(mean_absolute_error(y_test, preds)),
            'mse': float(mean_squared_error(y_test, preds)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, preds))),
            'r2': float(r2_score(y_test, preds))
        }

    def save_model(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if self.model_type == 'ensemble':
            for name, model in self.models.items():
                if name == 'lstm':
                    continue
                joblib.dump(model, f"{filepath}_{name}.joblib")
        elif 'lstm' in self.models:
            self.models['lstm'].save(f"{filepath}_lstm.h5")

    def load_model(self, filepath: str, model_type: str = 'ensemble') -> bool:
        self.model_type = model_type
        loaded_any = False
        if model_type == 'ensemble':
            models_to_load = ['random_forest', 'xgboost', 'lightgbm', 'gradient_boosting']
            for name in models_to_load:
                try:
                    self.models[name] = joblib.load(f"{filepath}_{name}.joblib")
                    loaded_any = True
                except Exception:
                    continue
        elif model_type == 'lstm':
            try:
                from tensorflow.keras.models import load_model
                self.models['lstm'] = load_model(f"{filepath}_lstm.h5")
                loaded_any = True
            except Exception:
                pass
        return loaded_any
