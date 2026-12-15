"""
Real-Time Airport Data Integration
فرودگاه‌های واقعی و داده‌های زمان‌حقیقی

Integrates with:
- OpenWeatherMap API (Weather)
- FAA Data (Flight information)
- Airport databases (Coordinates, Info)
"""

import requests
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Airport database with coordinates and common names
AIRPORT_DATABASE = {
    'ATL': {
        'name': 'Hartsfield-Jackson Atlanta International',
        'city': 'Atlanta, GA',
        'lat': 33.6407,
        'lon': -84.4277,
        'country': 'USA',
        'iata': 'ATL',
        'icao': 'KATL'
    },
    'ORD': {
        'name': 'Chicago O\'Hare International',
        'city': 'Chicago, IL',
        'lat': 41.9742,
        'lon': -87.9073,
        'country': 'USA',
        'iata': 'ORD',
        'icao': 'KORD'
    },
    'DFW': {
        'name': 'Dallas/Fort Worth International',
        'city': 'Dallas, TX',
        'lat': 32.8975,
        'lon': -97.0382,
        'country': 'USA',
        'iata': 'DFW',
        'icao': 'KDFW'
    },
    'DEN': {
        'name': 'Denver International',
        'city': 'Denver, CO',
        'lat': 39.8561,
        'lon': -104.6737,
        'country': 'USA',
        'iata': 'DEN',
        'icao': 'KDEN'
    },
    'LAX': {
        'name': 'Los Angeles International',
        'city': 'Los Angeles, CA',
        'lat': 33.9425,
        'lon': -118.4081,
        'country': 'USA',
        'iata': 'LAX',
        'icao': 'KLAX'
    },
    'CLT': {
        'name': 'Charlotte Douglas International',
        'city': 'Charlotte, NC',
        'lat': 35.2140,
        'lon': -80.9131,
        'country': 'USA',
        'iata': 'CLT',
        'icao': 'KCLT'
    },
    'PHX': {
        'name': 'Phoenix Sky Harbor International',
        'city': 'Phoenix, AZ',
        'lat': 33.4342,
        'lon': -112.0116,
        'country': 'USA',
        'iata': 'PHX',
        'icao': 'KPHX'
    },
    'MCO': {
        'name': 'Orlando International',
        'city': 'Orlando, FL',
        'lat': 28.4294,
        'lon': -81.3089,
        'country': 'USA',
        'iata': 'MCO',
        'icao': 'KMCO'
    },
    'SEA': {
        'name': 'Seattle-Tacoma International',
        'city': 'Seattle, WA',
        'lat': 47.4502,
        'lon': -122.3088,
        'country': 'USA',
        'iata': 'SEA',
        'icao': 'KSEA'
    },
    'IAH': {
        'name': 'George Bush Intercontinental',
        'city': 'Houston, TX',
        'lat': 29.9844,
        'lon': -95.3677,
        'country': 'USA',
        'iata': 'IAH',
        'icao': 'KIAH'
    },
}


class RealTimeAirportData:
    """Access real-time airport weather and flight data"""
    
    def __init__(self, openweather_api_key: Optional[str] = None):
        """
        Initialize airport data fetcher
        
        Args:
            openweather_api_key: OpenWeatherMap API key (optional)
        """
        self.weather_api_key = openweather_api_key or "demo"  # Demo key for testing
        self.weather_api_url = "https://api.openweathermap.org/data/2.5/weather"
        self.airports = AIRPORT_DATABASE
        self.cache = {}
        
    def get_airport_info(self, airport_code: str) -> Optional[Dict]:
        """
        Get airport information
        
        Args:
            airport_code: IATA code (e.g., 'ATL')
            
        Returns:
            Airport information dict or None
        """
        return self.airports.get(airport_code.upper())
    
    def get_weather(self, airport_code: str, use_cache: bool = True) -> Optional[Dict]:
        """
        Fetch current weather for airport
        
        Args:
            airport_code: IATA code
            use_cache: Use cached data if available
            
        Returns:
            Weather data dict with temperature, wind, precipitation, etc.
        """
        airport_code = airport_code.upper()
        
        # Check cache
        if use_cache and airport_code in self.cache:
            cached_data = self.cache[airport_code]
            if (datetime.now() - cached_data['timestamp']).total_seconds() < 600:  # 10 min cache
                logger.info(f"Using cached weather for {airport_code}")
                return cached_data['data']
        
        airport = self.get_airport_info(airport_code)
        if not airport:
            logger.warning(f"Airport {airport_code} not found")
            return None
        
        try:
            params = {
                'lat': airport['lat'],
                'lon': airport['lon'],
                'appid': self.weather_api_key,
                'units': 'metric'
            }
            
            response = requests.get(self.weather_api_url, params=params, timeout=5)
            response.raise_for_status()
            
            data = response.json()
            
            weather = {
                'airport': airport_code,
                'timestamp': datetime.now().isoformat(),
                'temperature': data['main']['temp'],
                'feels_like': data['main']['feels_like'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'] * 1.944,  # Convert m/s to knots
                'wind_direction': data['wind'].get('deg', None),
                'wind_gust': data['wind'].get('gust', 0) * 1.944 if 'gust' in data['wind'] else None,
                'cloudiness': data['clouds']['all'],
                'visibility': data.get('visibility', None),
                'condition': data['weather'][0]['main'] if data['weather'] else 'Unknown',
                'condition_description': data['weather'][0]['description'] if data['weather'] else '',
                'rain': data.get('rain', {}).get('1h', 0),
                'snow': data.get('snow', {}).get('1h', 0),
                'sunrise': data['sys']['sunrise'],
                'sunset': data['sys']['sunset'],
            }
            
            # Cache the data
            self.cache[airport_code] = {
                'data': weather,
                'timestamp': datetime.now()
            }
            
            logger.info(f"Fetched weather for {airport_code}: {weather['condition']}, {weather['wind_speed']:.1f} kt wind")
            return weather
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to fetch weather for {airport_code}: {e}")
            return self._get_fallback_weather(airport_code)
    
    def _get_fallback_weather(self, airport_code: str) -> Dict:
        """
        Fallback weather data when API fails (for demo/testing)
        
        Args:
            airport_code: IATA code
            
        Returns:
            Demo weather data
        """
        logger.warning(f"Using fallback weather data for {airport_code}")
        return {
            'airport': airport_code,
            'timestamp': datetime.now().isoformat(),
            'temperature': 15.0,
            'feels_like': 14.0,
            'humidity': 65,
            'pressure': 1013,
            'wind_speed': 10.0,  # knots
            'wind_direction': 180,
            'wind_gust': 15.0,
            'cloudiness': 50,
            'visibility': 10000,
            'condition': 'Partly Cloudy',
            'condition_description': 'partly cloudy',
            'rain': 0.0,
            'snow': 0.0,
            'source': 'fallback'
        }
    
    def assess_airport_congestion(self, airport_code: str, aircraft_count: int = None) -> Dict:
        """
        Assess current airport congestion based on weather and typical patterns
        
        Args:
            airport_code: IATA code
            aircraft_count: Number of aircraft currently on ground
            
        Returns:
            Congestion assessment dict
        """
        weather = self.get_weather(airport_code)
        if not weather:
            return {'status': 'unknown', 'risk': 0.0}
        
        # Congestion factors (0-1 scale)
        factors = {
            'wind': self._wind_impact(weather['wind_speed']),
            'weather': self._weather_impact(weather['condition']),
            'visibility': self._visibility_impact(weather.get('visibility', 10000)),
            'time_of_day': self._time_of_day_impact(datetime.now().hour),
            'aircraft_count': self._aircraft_impact(aircraft_count) if aircraft_count else 0.0
        }
        
        # Overall risk (weighted average)
        risk = (
            factors['wind'] * 0.25 +
            factors['weather'] * 0.25 +
            factors['visibility'] * 0.15 +
            factors['time_of_day'] * 0.20 +
            factors['aircraft_count'] * 0.15
        )
        
        # Determine status
        if risk < 0.3:
            status = "LOW"
            emoji = "✅"
        elif risk < 0.6:
            status = "MODERATE"
            emoji = "⚠️"
        else:
            status = "HIGH"
            emoji = "🚨"
        
        return {
            'airport': airport_code,
            'timestamp': weather['timestamp'],
            'congestion_risk': risk,
            'status': status,
            'emoji': emoji,
            'factors': factors,
            'weather_condition': weather['condition'],
            'wind_speed_kts': weather['wind_speed'],
        }
    
    @staticmethod
    def _wind_impact(wind_speed: float) -> float:
        """Calculate wind impact on congestion (0-1)"""
        if wind_speed < 5:
            return 0.0
        elif wind_speed < 15:
            return 0.2
        elif wind_speed < 20:
            return 0.5
        elif wind_speed < 25:
            return 0.75
        else:
            return 1.0
    
    @staticmethod
    def _weather_impact(condition: str) -> float:
        """Calculate weather impact on congestion (0-1)"""
        condition = condition.lower()
        
        if any(w in condition for w in ['clear', 'sunny']):
            return 0.0
        elif any(w in condition for w in ['cloudy', 'partly']):
            return 0.1
        elif any(w in condition for w in ['rain', 'drizzle']):
            return 0.5
        elif any(w in condition for w in ['thunderstorm', 'storm']):
            return 1.0
        elif any(w in condition for w in ['snow', 'sleet']):
            return 0.8
        elif any(w in condition for w in ['fog', 'mist']):
            return 0.6
        else:
            return 0.3
    
    @staticmethod
    def _visibility_impact(visibility: float) -> float:
        """Calculate visibility impact on congestion (0-1)"""
        if visibility > 10000:
            return 0.0
        elif visibility > 5000:
            return 0.2
        elif visibility > 1000:
            return 0.5
        elif visibility > 100:
            return 0.8
        else:
            return 1.0
    
    @staticmethod
    def _time_of_day_impact(hour: int) -> float:
        """Calculate time-of-day peak impact (0-1)"""
        # Morning peak: 7-9 AM
        if 7 <= hour < 9:
            return 0.8
        # Evening peak: 5-7 PM
        elif 17 <= hour < 19:
            return 0.9
        # Shoulder peaks
        elif 6 <= hour < 7 or 9 <= hour < 10:
            return 0.5
        elif 16 <= hour < 17 or 19 <= hour < 20:
            return 0.6
        # Quiet hours
        elif 0 <= hour < 6:
            return 0.1
        # Day time
        else:
            return 0.3
    
    @staticmethod
    def _aircraft_impact(aircraft_count: int) -> float:
        """Calculate aircraft count impact on congestion (0-1)"""
        if aircraft_count < 5:
            return 0.0
        elif aircraft_count < 15:
            return 0.2
        elif aircraft_count < 30:
            return 0.5
        elif aircraft_count < 50:
            return 0.75
        else:
            return 1.0
    
    def get_airport_summary(self, airport_code: str, aircraft_count: int = None) -> Dict:
        """
        Get complete airport summary (info + weather + congestion)
        
        Args:
            airport_code: IATA code
            aircraft_count: Optional current aircraft count
            
        Returns:
            Comprehensive airport summary
        """
        info = self.get_airport_info(airport_code)
        weather = self.get_weather(airport_code)
        congestion = self.assess_airport_congestion(airport_code, aircraft_count)
        
        return {
            'airport': {
                'code': airport_code,
                'name': info['name'] if info else 'Unknown',
                'city': info['city'] if info else 'Unknown',
                'country': info['country'] if info else 'Unknown',
            },
            'weather': weather,
            'congestion': congestion,
        }
    
    def compare_airports(self, airport_codes: List[str]) -> List[Dict]:
        """
        Compare multiple airports
        
        Args:
            airport_codes: List of IATA codes
            
        Returns:
            List of airport summaries sorted by congestion risk
        """
        summaries = []
        for code in airport_codes:
            summary = self.get_airport_summary(code)
            summaries.append(summary)
        
        # Sort by congestion risk (highest first)
        summaries.sort(
            key=lambda x: x['congestion']['congestion_risk'],
            reverse=True
        )
        
        return summaries


def demo_realtime_data():
    """Demo function showing real-time airport data"""
    
    print("\n" + "=" * 70)
    print("🌍 REAL-TIME AIRPORT DATA INTEGRATION DEMO")
    print("=" * 70)
    
    # Initialize
    airport_data = RealTimeAirportData()
    
    # Key airports to monitor
    major_airports = ['ATL', 'ORD', 'DFW', 'DEN', 'LAX']
    
    print("\n📍 COMPARING MAJOR US AIRPORTS:")
    print("-" * 70)
    
    summaries = airport_data.compare_airports(major_airports)
    
    for summary in summaries:
        airport = summary['airport']
        weather = summary['weather']
        congestion = summary['congestion']
        
        print(f"\n{congestion['emoji']} {airport['code']} - {airport['name']}")
        print(f"   Location: {airport['city']}, {airport['country']}")
        print(f"   Weather: {weather['condition']} | {weather['temperature']:.1f}°C")
        print(f"   Wind: {weather['wind_speed']:.1f} kts | Visibility: {weather.get('visibility', 'N/A')}")
        print(f"   Congestion Risk: {congestion['status']} ({congestion['congestion_risk']:.1%})")
        print(f"   Factors: Wind={congestion['factors']['wind']:.2f}, Weather={congestion['factors']['weather']:.2f}, Time={congestion['factors']['time_of_day']:.2f}")
    
    print("\n" + "=" * 70)
    
    # Detailed example for single airport
    print("\n📊 DETAILED WEATHER FOR ATL:")
    print("-" * 70)
    
    weather = airport_data.get_weather('ATL')
    if weather:
        for key, value in weather.items():
            if key != 'source':
                print(f"   {key.replace('_', ' ').title()}: {value}")
    
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    demo_realtime_data()
