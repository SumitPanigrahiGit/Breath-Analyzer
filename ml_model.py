"""
Machine Learning Model for Air Quality Prediction
Trains on real API data to make predictions
"""

import numpy as np  #type:ignore
import pandas as pd  #type:ignore
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor  #type:ignore
from sklearn.model_selection import train_test_split   #type:ignore
from sklearn.preprocessing import StandardScaler  #type:ignore
from sklearn.metrics import mean_absolute_error, r2_score  #type:ignore
import joblib  #type:ignore
import os
from datetime import datetime, timedelta

class AirQualityMLModel:
    """ML Model for predicting PM2.5 values"""
    
    def __init__(self, model_path="models/pollution_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        self.is_trained = False
        
        # Features used for training
        self.features = [
            'hour', 'day_of_week', 'month',
            'temperature', 'humidity', 'wind_speed', 'pressure',
            'latitude', 'longitude'
        ]
        
        # Try loading existing model
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if exists"""
        if os.path.exists(self.model_path):
            try:
                saved = joblib.load(self.model_path)
                self.model = saved['model']
                self.scaler = saved['scaler']
                self.feature_importance = saved.get('feature_importance')
                self.is_trained = True
                print(f"✅ Loaded existing model from {self.model_path}")
            except:
                print("⚠️ Could not load existing model")
    
    def prepare_features(self, data):
        """Prepare features for ML model"""
        
        df = data.copy()
        
        # Ensure all required features exist
        for feature in self.features:
            if feature not in df.columns:
                if feature in ['temperature', 'humidity', 'wind_speed', 'pressure']:
                    df[feature] = 25  # Default values
                else:
                    df[feature] = 0
        
        return df[self.features]
    
    def train(self, historical_data, force_retrain=False):
        """Train ML model on historical data"""
        
        if self.is_trained and not force_retrain:
            print("✅ Model already trained")
            return self.model
        
        print("🧠 Training ML model on historical data...")
        
        # Prepare data
        X = self.prepare_features(historical_data)
        y = historical_data['pm25'].values
        
        # Remove any rows with NaN
        mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        X = X[mask]
        y = y[mask]
        
        if len(X) < 100:
            print("⚠️ Not enough data for training")
            return None
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest model
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"✅ Model trained!")
        print(f"   R² Score: {r2:.3f}")
        print(f"   MAE: {mae:.2f} PM2.5")
        
        self.is_trained = True
        self._save_model()
        
        return self.model
    
    def _save_model(self):
        """Save trained model"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        saved = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_importance': self.feature_importance,
            'features': self.features,
            'training_date': datetime.now()
        }
        
        joblib.dump(saved, self.model_path)
        print(f"💾 Model saved to {self.model_path}")
    
    def predict(self, features_dict):
        """Predict PM2.5 for given features"""
        
        if not self.is_trained or self.model is None:
            return None
        
        # Create feature vector
        feature_vector = []
        for feature in self.features:
            feature_vector.append(features_dict.get(feature, 0))
        
        # Scale and predict
        feature_scaled = self.scaler.transform([feature_vector])
        prediction = self.model.predict(feature_scaled)[0]
        
        return max(0, prediction)
    
    def predict_future(self, current_data, hours=24):
        """Predict future PM2.5 values"""
        
        if not self.is_trained:
            return None
        
        predictions = []
        current_time = datetime.now()
        
        for hour_offset in range(1, hours + 1):
            future_time = current_time + timedelta(hours=hour_offset)
            
            for _, station in current_data.iterrows():
                features = {
                    'hour': future_time.hour,
                    'day_of_week': future_time.weekday(),
                    'month': future_time.month,
                    'temperature': station.get('temperature', 25),
                    'humidity': station.get('humidity', 60),
                    'wind_speed': station.get('wind_speed', 5),
                    'pressure': station.get('pressure', 1013),
                    'latitude': station['latitude'],
                    'longitude': station['longitude']
                }
                
                pred = self.predict(features)
                
                if pred is not None:
                    predictions.append({
                        'station_name': station['station_name'],
                        'timestamp': future_time,
                        'hour': future_time.hour,
                        'pm25_predicted': pred
                    })
        
        if predictions:
            return pd.DataFrame(predictions)
        return None