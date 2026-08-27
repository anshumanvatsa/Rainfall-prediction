import os
import time
import requests
import pandas as pd
import logging
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Configuration
DATA_DIR = r'd:\Global_Warming\data\raw'
START_DATE = '2000-01-01'
END_DATE = '2023-12-31'

STATIONS = {
    'Chennai': {'lat': 13.08, 'lon': 80.27},
    'Thiruvananthapuram': {'lat': 8.52, 'lon': 76.94},
    'Kochi': {'lat': 9.97, 'lon': 76.27},
    'Madurai': {'lat': 9.92, 'lon': 78.12},
    'Kozhikode': {'lat': 11.25, 'lon': 75.77},
    'Coimbatore': {'lat': 11.0, 'lon': 76.96}
}

VARIABLES = 'precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean,dewpoint_2m_mean,surface_pressure_mean,windspeed_10m_max,soil_moisture_0_to_7cm_mean'

def get_session_with_retries():
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[ 429, 500, 502, 503, 504 ])
    session.mount('http://', HTTPAdapter(max_retries=retries))
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session

def download_era5_data():
    logging.info("Starting ERA5 data download...")
    session = get_session_with_retries()
    url = 'https://archive-api.open-meteo.com/v1/archive'
    all_data = []

    for name, coords in STATIONS.items():
        logging.info(f"Downloading data for station: {name}")
        params = {
            'latitude': coords['lat'],
            'longitude': coords['lon'],
            'start_date': START_DATE,
            'end_date': END_DATE,
            'daily': VARIABLES,
            'timezone': 'Asia/Kolkata'
        }
        
        try:
            response = session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if 'daily' in data:
                daily = data['daily']
                
                # Convert windspeed from km/h to m/s
                wind_ms = [v / 3.6 if v is not None else None for v in daily.get('windspeed_10m_max', [])]
                
                df = pd.DataFrame({
                    'date': daily.get('time', []),
                    'station': name,
                    'latitude': coords['lat'],
                    'longitude': coords['lon'],
                    'rainfall_mm': daily.get('precipitation_sum', []),
                    'temperature': daily.get('temperature_2m_mean', []),
                    'relative_humidity': daily.get('relative_humidity_2m_mean', []),
                    'dewpoint_temp': daily.get('dewpoint_2m_mean', []),
                    'surface_pressure': daily.get('surface_pressure_mean', []),
                    'wind_speed': wind_ms,
                    'soil_moisture': daily.get('soil_moisture_0_to_7cm_mean', [])
                })
                all_data.append(df)
            else:
                logging.warning(f"No daily data found for {name}")
        except Exception as e:
            logging.error(f"Failed to download data for {name}: {e}")
            
        time.sleep(2) # Delay to avoid rate limits
        
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        output_path = os.path.join(DATA_DIR, 'era5_south_india.csv')
        combined_df.to_csv(output_path, index=False)
        logging.info(f"Saved ERA5 data to {output_path}")
        return combined_df
    else:
        logging.warning("No ERA5 data collected.")
        return pd.DataFrame()

def download_oni_data():
    logging.info("Starting NOAA ONI data download...")
    url = 'https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt'
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Parse the ASCII data
        lines = response.text.split('\n')
        parsed_data = []
        month_map = {'DJF': 1, 'JFM': 2, 'FMA': 3, 'MAM': 4, 'AMJ': 5, 'MJJ': 6, 
                     'JJA': 7, 'JAS': 8, 'ASO': 9, 'SON': 10, 'OND': 11, 'NDJ': 12}
        
        for line in lines[1:]: # Skip header
            parts = line.split()
            if len(parts) >= 4:
                seas = parts[0]
                year = int(parts[1])
                try:
                    oni_val = float(parts[3])
                except ValueError:
                    continue
                    
                if seas in month_map:
                    month = month_map[seas]
                    parsed_data.append({'year': year, 'month': month, 'oni_value': oni_val})
        
        df = pd.DataFrame(parsed_data)
        os.makedirs(DATA_DIR, exist_ok=True)
        output_path = os.path.join(DATA_DIR, 'noaa_oni.csv')
        df.to_csv(output_path, index=False)
        logging.info(f"Saved ONI data to {output_path}")
        return df
    except Exception as e:
        logging.error(f"Failed to download ONI data: {e}")
        return pd.DataFrame()

def create_combined_dataset(era5_df, oni_df):
    logging.info("Creating combined dataset...")
    if era5_df.empty or oni_df.empty:
        logging.warning("Cannot create combined dataset because one or both dataframes are empty.")
        return

    # Convert date to datetime
    era5_df['date'] = pd.to_datetime(era5_df['date'])
    era5_df['year'] = era5_df['date'].dt.year
    era5_df['month'] = era5_df['date'].dt.month
    
    # Merge on year and month
    combined_df = pd.merge(era5_df, oni_df, on=['year', 'month'], how='left')
    combined_df.rename(columns={'oni_value': 'enso_oni'}, inplace=True)
    
    # Drop temporary columns
    combined_df.drop(columns=['year', 'month'], inplace=True)
    
    output_path = os.path.join(DATA_DIR, 'combined_dataset.csv')
    combined_df.to_csv(output_path, index=False)
    logging.info(f"Saved combined dataset to {output_path}")

if __name__ == '__main__':
    era5_df = download_era5_data()
    oni_df = download_oni_data()
    create_combined_dataset(era5_df, oni_df)
    logging.info("Data download complete.")
