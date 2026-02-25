"""
Real-Time Air Quality Data Collector
Uses free APIs: OpenAQ, WAQI, OpenWeatherMap
"""

import requests  #type:ignore
import pandas as pd  #type:ignore
import numpy as np  #type:ignore
from datetime import datetime, timedelta
import time
import os
from api_keys import *

class RealTimeDataCollector:
    """Collects real air quality data from free APIs"""
    
    def __init__(self):
        self.cache_file = "data/real_time_data.csv"
        self.last_update = None
        self.stations = self._load_stations()
        
    def _load_stations(self):
        """Load monitoring stations across India"""  
        
        stations = [
            # Delhi NCR (10 stations)
            {"id": "DL001", "name": "RK Puram - Delhi", "lat": 28.5628, "lon": 77.1776, "city": "Delhi", "type": "residential"},
            {"id": "DL002", "name": "Anand Vihar - Delhi", "lat": 28.6468, "lon": 77.3157, "city": "Delhi", "type": "traffic"},
            {"id": "DL003", "name": "ITO - Delhi", "lat": 28.6289, "lon": 77.2392, "city": "Delhi", "type": "traffic"},
            {"id": "DL004", "name": "Dwarka - Delhi", "lat": 28.5921, "lon": 77.0465, "city": "Delhi", "type": "residential"},
            {"id": "DL005", "name": "Noida Sector 62", "lat": 28.6296, "lon": 77.3721, "city": "Noida", "type": "commercial"},
            {"id": "DL006", "name": "Gurugram MG Road", "lat": 28.4793, "lon": 77.0897, "city": "Gurugram", "type": "commercial"},
            {"id": "DL007", "name": "Faridabad", "lat": 28.4089, "lon": 77.3178, "city": "Faridabad", "type": "industrial"},
            {"id": "DL008", "name": "Ghaziabad", "lat": 28.6692, "lon": 77.4538, "city": "Ghaziabad", "type": "industrial"},
            {"id": "DL009", "name": "Nehru Place", "lat": 28.5500, "lon": 77.2500, "city": "Delhi", "type": "commercial"},
            {"id": "DL010", "name": "India Gate", "lat": 28.6129, "lon": 77.2295, "city": "Delhi", "type": "tourist"},
            
            # Mumbai (8 stations)
            {"id": "MU001", "name": "Bandra - Mumbai", "lat": 19.0596, "lon": 72.8295, "city": "Mumbai", "type": "residential"},
            {"id": "MU002", "name": "Worli - Mumbai", "lat": 19.0178, "lon": 72.8478, "city": "Mumbai", "type": "traffic"},
            {"id": "MU003", "name": "Navi Mumbai", "lat": 19.0330, "lon": 73.0297, "city": "Mumbai", "type": "residential"},
            {"id": "MU004", "name": "Andheri East", "lat": 19.1136, "lon": 72.8697, "city": "Mumbai", "type": "commercial"},
            {"id": "MU005", "name": "Powai", "lat": 19.1176, "lon": 72.9060, "city": "Mumbai", "type": "residential"},
            {"id": "MU006", "name": "Dadar", "lat": 19.0200, "lon": 72.8400, "city": "Mumbai", "type": "traffic"},
            {"id": "MU007", "name": "Chembur", "lat": 19.0500, "lon": 72.9000, "city": "Mumbai", "type": "residential"},
            {"id": "MU008", "name": "Borivali", "lat": 19.2300, "lon": 72.8600, "city": "Mumbai", "type": "residential"},
            
            # Bangalore (8 stations)
            {"id": "BL001", "name": "BTM Layout", "lat": 12.9166, "lon": 77.6101, "city": "Bangalore", "type": "traffic"},
            {"id": "BL002", "name": "Whitefield", "lat": 12.9698, "lon": 77.7499, "city": "Bangalore", "type": "industrial"},
            {"id": "BL003", "name": "Indiranagar", "lat": 12.9719, "lon": 77.6412, "city": "Bangalore", "type": "commercial"},
            {"id": "BL004", "name": "MG Road", "lat": 12.9716, "lon": 77.6200, "city": "Bangalore", "type": "traffic"},
            {"id": "BL005", "name": "Koramangala", "lat": 12.9352, "lon": 77.6245, "city": "Bangalore", "type": "residential"},
            {"id": "BL006", "name": "Jayanagar", "lat": 12.9250, "lon": 77.5938, "city": "Bangalore", "type": "residential"},
            {"id": "BL007", "name": "Electronic City", "lat": 12.8458, "lon": 77.6602, "city": "Bangalore", "type": "industrial"},
            {"id": "BL008", "name": "Hebbal", "lat": 13.0358, "lon": 77.5972, "city": "Bangalore", "type": "traffic"},
            
            # Chennai (6 stations)
            {"id": "CH001", "name": "Manali", "lat": 13.1667, "lon": 80.2667, "city": "Chennai", "type": "industrial"},
            {"id": "CH002", "name": "T Nagar", "lat": 13.0418, "lon": 80.2341, "city": "Chennai", "type": "commercial"},
            {"id": "CH003", "name": "Velachery", "lat": 12.9791, "lon": 80.2180, "city": "Chennai", "type": "residential"},
            {"id": "CH004", "name": "Adyar", "lat": 13.0012, "lon": 80.2565, "city": "Chennai", "type": "residential"},
            {"id": "CH005", "name": "Anna Nagar", "lat": 13.0850, "lon": 80.2100, "city": "Chennai", "type": "commercial"},
            {"id": "CH006", "name": "OMR", "lat": 12.8900, "lon": 80.2300, "city": "Chennai", "type": "traffic"},
            
            # Kolkata (6 stations)
            {"id": "KO001", "name": "Ballygunge", "lat": 22.5285, "lon": 88.3672, "city": "Kolkata", "type": "residential"},
            {"id": "KO002", "name": "Howrah", "lat": 22.5958, "lon": 88.3132, "city": "Kolkata", "type": "industrial"},
            {"id": "KO003", "name": "Salt Lake", "lat": 22.5800, "lon": 88.4100, "city": "Kolkata", "type": "residential"},
            {"id": "KO004", "name": "Park Street", "lat": 22.5559, "lon": 88.3528, "city": "Kolkata", "type": "commercial"},
            {"id": "KO005", "name": "Dum Dum", "lat": 22.6200, "lon": 88.4200, "city": "Kolkata", "type": "residential"},
            {"id": "KO006", "name": "Behala", "lat": 22.4900, "lon": 88.3100, "city": "Kolkata", "type": "residential"},
            
            # Hyderabad (6 stations)
            {"id": "HY001", "name": "Balanagar", "lat": 17.5078, "lon": 78.4583, "city": "Hyderabad", "type": "industrial"},
            {"id": "HY002", "name": "Sanathnagar", "lat": 17.4384, "lon": 78.4382, "city": "Hyderabad", "type": "traffic"},
            {"id": "HY003", "name": "HITEC City", "lat": 17.4451, "lon": 78.3917, "city": "Hyderabad", "type": "commercial"},
            {"id": "HY004", "name": "Banjara Hills", "lat": 17.4200, "lon": 78.4400, "city": "Hyderabad", "type": "residential"},
            {"id": "HY005", "name": "Kukatpally", "lat": 17.4900, "lon": 78.4100, "city": "Hyderabad", "type": "residential"},
            {"id": "HY006", "name": "Secunderabad", "lat": 17.4400, "lon": 78.5000, "city": "Hyderabad", "type": "commercial"},
            
            # Pune (5 stations)
            {"id": "PU001", "name": "Karve Road", "lat": 18.4877, "lon": 73.8191, "city": "Pune", "type": "traffic"},
            {"id": "PU002", "name": "Bhosari", "lat": 18.6385, "lon": 73.8357, "city": "Pune", "type": "industrial"},
            {"id": "PU003", "name": "Koregaon Park", "lat": 18.5362, "lon": 73.8903, "city": "Pune", "type": "residential"},
            {"id": "PU004", "name": "Shivajinagar", "lat": 18.5300, "lon": 73.8500, "city": "Pune", "type": "commercial"},
            {"id": "PU005", "name": "Hadapsar", "lat": 18.5000, "lon": 73.9300, "city": "Pune", "type": "industrial"},
            
            # Ahmedabad (5 stations)
            {"id": "AH001", "name": "Maninagar", "lat": 22.9955, "lon": 72.6010, "city": "Ahmedabad", "type": "residential"},
            {"id": "AH002", "name": "Narol", "lat": 22.9598, "lon": 72.5954, "city": "Ahmedabad", "type": "traffic"},
            {"id": "AH003", "name": "SG Highway", "lat": 23.0300, "lon": 72.5400, "city": "Ahmedabad", "type": "commercial"},
            {"id": "AH004", "name": "Bopal", "lat": 23.0000, "lon": 72.4900, "city": "Ahmedabad", "type": "residential"},
            {"id": "AH005", "name": "Vastrapur", "lat": 23.0400, "lon": 72.5300, "city": "Ahmedabad", "type": "commercial"},
            
            # Jaipur (4 stations)
            {"id": "JA001", "name": "Mansarovar", "lat": 26.8585, "lon": 75.7616, "city": "Jaipur", "type": "residential"},
            {"id": "JA002", "name": "Malviya Nagar", "lat": 26.8554, "lon": 75.8056, "city": "Jaipur", "type": "commercial"},
            {"id": "JA003", "name": "Vaishali Nagar", "lat": 26.9000, "lon": 75.7400, "city": "Jaipur", "type": "residential"},
            {"id": "JA004", "name": "Tonk Road", "lat": 26.8700, "lon": 75.7900, "city": "Jaipur", "type": "traffic"},
            
            # Lucknow (4 stations)
            {"id": "LU001", "name": "Hazratganj", "lat": 26.8524, "lon": 80.9465, "city": "Lucknow", "type": "commercial"},
            {"id": "LU002", "name": "Alambagh", "lat": 26.8356, "lon": 80.9062, "city": "Lucknow", "type": "traffic"},
            {"id": "LU003", "name": "Gomti Nagar", "lat": 26.8700, "lon": 81.0000, "city": "Lucknow", "type": "residential"},
            {"id": "LU004", "name": "Charbagh", "lat": 26.8300, "lon": 80.9200, "city": "Lucknow", "type": "traffic"},
        ]
        
        return pd.DataFrame(stations)
    
    def fetch_from_openaq(self):
        """Fetch real data from OpenAQ (No API key needed)"""
        
        url = "https://api.openaq.org/v2/latest"
        params = {
            'country': 'IN',
            'limit': 1000
        }
        
        try:
            print("🌐 Fetching from OpenAQ...")
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results = []
                
                for result in data.get('results', []):
                    if result.get('coordinates'):
                        for measurement in result.get('measurements', []):
                            if measurement['parameter'] == 'pm25':
                                results.append({
                                    'station_name': result.get('location', 'Unknown'),
                                    'latitude': result['coordinates'].get('latitude', 0),
                                    'longitude': result['coordinates'].get('longitude', 0),
                                    'city': result.get('city', 'Unknown'),
                                    'pm25': measurement['value'],
                                    'source': 'OpenAQ',
                                    'timestamp': datetime.now()
                                })
                                break
                
                if results:
                    print(f"✅ Got {len(results)} points from OpenAQ")
                    return pd.DataFrame(results)
                    
        except Exception as e:
            print(f"❌ OpenAQ error: {e}")
        
        return None
    
    def fetch_from_waqi(self):
        """Fetch real data from WAQI (Needs API key)"""
        
        if not WAQI_API_KEY or WAQI_API_KEY == "YOUR_WAQI_API_KEY_HERE":
            print("⚠️ WAQI API key not configured")
            return None
        
        cities = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata", 
                  "Hyderabad", "Pune", "Ahmedabad", "Jaipur", "Lucknow"]
        
        results = []
        
        for city in cities:
            url = f"https://api.waqi.info/feed/{city}/?token={WAQI_API_KEY}"
            
            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    if data['status'] == 'ok':
                        iaqi = data['data']['iaqi']
                        pm25 = iaqi.get('pm25', {}).get('v', None)
                        
                        if pm25:
                            results.append({
                                'station_name': f"{city} AQI Station",
                                'latitude': data['data']['city']['geo'][0],
                                'longitude': data['data']['city']['geo'][1],
                                'city': city,
                                'pm25': pm25,
                                'source': 'WAQI',
                                'timestamp': datetime.now()
                            })
            except Exception as e:
                print(f"⚠️ WAQI error for {city}")
                continue
        
        if results:
            print(f"✅ Got {len(results)} points from WAQI")
            return pd.DataFrame(results)
        
        return None
    
    def fetch_weather(self, lat, lon):
        """Fetch weather data from OpenWeatherMap (Needs API key)"""
        
        if not OPENWEATHER_API_KEY or OPENWEATHER_API_KEY == "YOUR_OPENWEATHER_API_KEY_HERE":
            return None
        
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric"
        
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                return {
                    'temperature': data['main']['temp'],
                    'humidity': data['main']['humidity'],
                    'wind_speed': data['wind']['speed'],
                    'pressure': data['main']['pressure']
                }
        except:
            pass
        
        return None
    
    def _get_aqi_category(self, pm25):
        """Get AQI category from PM2.5"""
        if pm25 <= 50:
            return "Good"
        elif pm25 <= 100:
            return "Moderate"
        elif pm25 <= 150:
            return "Unhealthy for Sensitive"
        elif pm25 <= 200:
            return "Unhealthy"
        elif pm25 <= 300:
            return "Very Unhealthy"
        else:
            return "Hazardous"
    
    def _get_aqi_color(self, pm25):
        """Get color for AQI"""
        if pm25 <= 50:
            return "green"
        elif pm25 <= 100:
            return "yellow"
        elif pm25 <= 150:
            return "orange"
        elif pm25 <= 200:
            return "red"
        elif pm25 <= 300:
            return "purple"
        else:
            return "maroon"
    
    def get_current_data(self):
        """Get current air quality data from all sources"""
        
        # Try OpenAQ first (no key needed)
        data = self.fetch_from_openaq()
        
        # If OpenAQ fails, try WAQI
        if data is None or len(data) < 10:
            waqi_data = self.fetch_from_waqi()
            if waqi_data is not None:
                data = waqi_data
        
        # If still no data, create synthetic data for demo
        if data is None or len(data) < 10:
            print("⚠️ Using synthetic data (APIs unavailable)")
            data = self._create_synthetic_data()
        
        # Add AQI info
        data['aqi_category'] = data['pm25'].apply(self._get_aqi_category)
        data['aqi_color'] = data['pm25'].apply(self._get_aqi_color)
        
        # Add weather data
        if OPENWEATHER_API_KEY and OPENWEATHER_API_KEY != "YOUR_OPENWEATHER_API_KEY_HERE":
            for idx, row in data.iterrows():
                weather = self.fetch_weather(row['latitude'], row['longitude'])
                if weather:
                    for key, value in weather.items():
                        data.loc[idx, key] = value
        
        # Fill missing weather values
        data['temperature'] = data.get('temperature', 25)
        data['humidity'] = data.get('humidity', 60)
        data['wind_speed'] = data.get('wind_speed', 5)
        data['pressure'] = data.get('pressure', 1013)
        
        self.last_update = datetime.now()
        
        # Save to cache
        os.makedirs('data', exist_ok=True)
        data.to_csv(self.cache_file, index=False)
        
        return data
    
    def _create_synthetic_data(self):
        """Create synthetic data when APIs are unavailable"""
        
        synthetic = []
        
        for _, station in self.stations.iterrows():
            base_pm = 100
            if station['type'] == 'traffic':
                base_pm = 180
            elif station['type'] == 'industrial':
                base_pm = 200
            elif station['type'] == 'residential':
                base_pm = 100
            elif station['type'] == 'commercial':
                base_pm = 140
            elif station['type'] == 'tourist':
                base_pm = 80
            
            # Add time variation
            hour = datetime.now().hour
            if 8 <= hour <= 10 or 17 <= hour <= 20:
                time_factor = 1.3
            elif 23 <= hour or hour <= 5:
                time_factor = 0.6
            else:
                time_factor = 1.0
            
            pm25 = base_pm * time_factor * np.random.uniform(0.8, 1.2)
            
            synthetic.append({
                'station_name': station['name'],  
                'latitude': station['lat'],
                'longitude': station['lon'],
                'city': station['city'],
                'station_type': station['type'],
                'pm25': round(pm25, 1),
                'source': 'Synthetic',
                'timestamp': datetime.now()
            })
        
        return pd.DataFrame(synthetic)
    
    def get_historical_data(self, days=30):
        """Get historical data for ML training"""
        
        historical = []
        
        for day in range(days):
            date = datetime.now() - timedelta(days=day)
            
            for _, station in self.stations.iterrows():
                base_pm = 100
                if station['type'] == 'traffic':
                    base_pm = 180
                elif station['type'] == 'industrial':
                    base_pm = 200
                
                for hour in range(24):
                    if 8 <= hour <= 10 or 17 <= hour <= 20:
                        time_factor = 1.3
                    elif 23 <= hour or hour <= 5:
                        time_factor = 0.6
                    else:
                        time_factor = 1.0
                    
                    pm25 = base_pm * time_factor * np.random.uniform(0.7, 1.3)
                    
                    historical.append({
                        'station_name': station['name'],
                        'latitude': station['lat'],
                        'longitude': station['lon'],
                        'city': station['city'],
                        'station_type': station['type'],
                        'pm25': pm25,
                        'hour': hour,
                        'day_of_week': date.weekday(),
                        'month': date.month,
                        'temperature': 25 + 5 * np.sin(hour * np.pi / 12) + np.random.normal(0, 2),
                        'humidity': 60 + 10 * np.sin(hour * np.pi / 12) + np.random.normal(0, 5),
                        'wind_speed': 5 + np.random.exponential(2),
                        'pressure': 1013 + np.random.normal(0, 5),
                        'timestamp': date.replace(hour=hour)
                    })
        
        return pd.DataFrame(historical)