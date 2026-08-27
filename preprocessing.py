import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import os
import config

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler()

    def load_data(self):
        data_path = os.path.join(config.RAW_DATA_DIR, 'combined_dataset.csv')
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'], format='mixed')
        print("Dataset Info:")
        print(df.info())
        return df

    def engineer_features(self, df):
        df = df.sort_values(by=['station', 'date']).reset_index(drop=True)
        
        # 3-day and 7-day rolling sums
        df['rain_3day'] = df.groupby('station')['rainfall_mm'].transform(lambda x: x.rolling(3).sum())
        df['rain_7day'] = df.groupby('station')['rainfall_mm'].transform(lambda x: x.rolling(7).sum())
        
        # Pressure change
        df['pressure_change'] = df.groupby('station')['surface_pressure'].transform(lambda x: x.diff())
        
        # Moisture flux
        df['moisture_flux'] = df['relative_humidity'] * df['wind_speed'] / 100
        
        # SST anomaly proxy
        df['sst_anomaly'] = df['enso_oni']
        
        # Drop NaN rows
        df = df.dropna().reset_index(drop=True)
        return df

    def create_labels(self, df):
        threshold = df['rainfall_mm'].quantile(0.95)
        df['extreme_event'] = (df['rainfall_mm'] > threshold).astype(int)
        print("Class Distribution:")
        print(df['extreme_event'].value_counts(normalize=True))
        return df

    def create_sequences(self, features_array, target_array, lookback=30):
        X_seq, y_seq = [], []
        for i in range(lookback, len(features_array)):
            X_seq.append(features_array[i-lookback:i])
            y_seq.append(target_array[i])
        return np.array(X_seq), np.array(y_seq)

    def prepare_data(self, lookback=30):
        df = self.load_data()
        df = self.engineer_features(df)
        df = self.create_labels(df)
        
        feature_names = ['rainfall_mm', 'rain_3day', 'rain_7day', 'relative_humidity', 
                         'sst_anomaly', 'enso_oni', 'surface_pressure', 'wind_speed', 
                         'dewpoint_temp', 'soil_moisture']
        
        # Sort chronologically
        df = df.sort_values('date').reset_index(drop=True)
        
        stations = df['station'].unique()
        
        train_dfs, val_dfs, test_dfs = [], [], []
        
        for station in stations:
            station_df = df[df['station'] == station].copy()
            n = len(station_df)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            
            train_dfs.append(station_df.iloc[:train_end])
            val_dfs.append(station_df.iloc[train_end:val_end])
            test_dfs.append(station_df.iloc[val_end:])
            
        train_df = pd.concat(train_dfs)
        val_df = pd.concat(val_dfs)
        test_df = pd.concat(test_dfs)
        
        self.scaler.fit(train_df[feature_names])
        
        def process_split(split_df):
            X_seq_list, y_seq_list = [], []
            X_tab_list = []
            
            for station in split_df['station'].unique():
                sdf = split_df[split_df['station'] == station]
                if len(sdf) <= lookback:
                    continue
                features_scaled = self.scaler.transform(sdf[feature_names])
                targets = sdf['extreme_event'].values
                
                X_seq, y_seq = self.create_sequences(features_scaled, targets, lookback)
                
                X_seq_list.append(X_seq)
                y_seq_list.append(y_seq)
                
                # For tabular, use the previous timestep to prevent data leakage of the target variable
                X_tab_list.append(features_scaled[lookback-1:-1])
                
            if len(X_seq_list) == 0:
                return np.array([]), np.array([]), np.array([])
                
            return np.vstack(X_seq_list), np.vstack(X_tab_list), np.concatenate(y_seq_list)

        X_seq_train, X_tab_train, y_train = process_split(train_df)
        X_seq_val, X_tab_val, y_val = process_split(val_df)
        X_seq_test, X_tab_test, y_test = process_split(test_df)
        
        # Test dates and labels for reporting
        dates_test = []
        extreme_labels_test = []
        for station in test_df['station'].unique():
            sdf = test_df[test_df['station'] == station]
            if len(sdf) > lookback:
                dates_test.extend(sdf['date'].values[lookback:])
                extreme_labels_test.extend(sdf['extreme_event'].values[lookback:])
                
        processed_data = {
            'X_seq_train': X_seq_train, 'X_seq_val': X_seq_val, 'X_seq_test': X_seq_test,
            'X_tab_train': X_tab_train, 'X_tab_val': X_tab_val, 'X_tab_test': X_tab_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'feature_names': feature_names, 'scaler': self.scaler,
            'dates_test': np.array(dates_test), 'extreme_labels_test': np.array(extreme_labels_test)
        }
        
        os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
        # Note: In a real scenario you might save these to disk here.
        
        return processed_data
