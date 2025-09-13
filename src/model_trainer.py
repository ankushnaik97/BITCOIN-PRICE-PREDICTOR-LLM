# src/model_trainer.py
import numpy as np
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping # Import EarlyStopping
from src.data_processor import load_and_clean_data

class ModelTrainer:
    def __init__(self, data_path, model_save_path='models/btc_lstm_model.keras', scaler_save_path='models/scaler.pkl'):
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.scaler_save_path = scaler_save_path
        self.look_back = 60
        self.features = ['Open', 'High', 'Low', 'Price', 'Volume']

    def prepare_data(self):
        print("Loading and preparing data for training...")
        df = load_and_clean_data(self.data_path)
        data = df[self.features].values
        
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = self.scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(self.look_back, len(scaled_data)):
            X.append(scaled_data[i-self.look_back:i, :])
            y.append(scaled_data[i, :4])
            
        return np.array(X), np.array(y)

    def build_model(self, input_shape):
        print("Building the LSTM neural network architecture...")
        model = Sequential([
            LSTM(units=100, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=100, return_sequences=False),
            Dropout(0.2),
            Dense(units=50, activation='relu'),
            Dense(units=4)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.summary()
        return model

    def train(self):
        X_train, y_train = self.prepare_data()
        
        if len(X_train) < 1:
            print("Error: Not enough data to create a training set.")
            return

        model = self.build_model((X_train.shape[1], X_train.shape[2]))
        
        # --- NEW: Implement Early Stopping ---
        # Stop training when the validation loss hasn't improved for 10 epochs.
        # Restore the weights from the best epoch found.
        early_stopping_callback = EarlyStopping(
            monitor='val_loss', 
            patience=10, 
            restore_best_weights=True
        )

        print("\nStarting model training with Early Stopping...")
        # We can now set a higher number of epochs (e.g., 100) and let early stopping
        # find the optimal point. We also add a validation_split.
        history = model.fit(
            X_train, 
            y_train, 
            epochs=100,  # Increased max epochs
            batch_size=32, 
            verbose=1,
            validation_split=0.2, # Use last 20% of data for validation
            callbacks=[early_stopping_callback]
        )
        
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        
        print(f"Saving best model found to {self.model_save_path}")
        model.save(self.model_save_path)
        
        print(f"Saving data scaler to {self.scaler_save_path}")
        joblib.dump(self.scaler, self.scaler_save_path)
        
        print("\nTraining complete.")

if __name__ == '__main__':
    trainer = ModelTrainer(data_path='data/bitcoin-history-data.csv')
    trainer.train()