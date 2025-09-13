# src/predictor.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
from src.data_processor import load_and_clean_data

class Predictor:
    def __init__(self, model_path='models/btc_lstm_model.keras', scaler_path='models/scaler.pkl', data_path='data/bitcoin-history-data.csv'):
        self.model = load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        self.data = load_and_clean_data(data_path)
        self.look_back = 60
        self.features = ['Open', 'High', 'Low', 'Price', 'Volume']
        self.predict_features = ['Open', 'High', 'Low', 'Price']

    def predict_future(self, target_date_str):
        target_date = pd.to_datetime(target_date_str)
        last_date = self.data['Date'].iloc[-1]
        
        days_to_predict = (target_date - last_date).days
        if days_to_predict <= 0:
            raise ValueError("Target date must be in the future.")

        print(f"Forecasting {days_to_predict} days into the future...")

        historical_data = self.data[self.features].values
        scaled_historical_data = self.scaler.transform(historical_data)
        
        current_sequence = np.array([scaled_historical_data[-self.look_back:]])
        
        for _ in range(days_to_predict):
            predicted_scaled_prices = self.model.predict(current_sequence, verbose=0)
            
            # Estimate volume for the next step by averaging recent volume
            avg_volume = np.mean(current_sequence[0, :, -1])
            
            full_prediction = np.append(predicted_scaled_prices[0], avg_volume).reshape(1, 1, len(self.features))
            
            current_sequence = np.append(current_sequence[:, 1:, :], full_prediction, axis=1)
        
        # The final prediction is the last element in the sequence
        final_prediction_scaled = current_sequence[0, -1, :len(self.predict_features)]
        
        # We need a dummy array to inverse transform correctly
        dummy_array = np.zeros((1, len(self.features)))
        dummy_array[0, :len(self.predict_features)] = final_prediction_scaled
        
        final_prediction = self.scaler.inverse_transform(dummy_array)
        
        return final_prediction[0, :len(self.predict_features)]