# src/data_processor.py
import pandas as pd
import numpy as np

def clean_value(value):
    """Converts a string value to a float, handling commas, '%', and 'K'/'M' suffixes."""
    if isinstance(value, str):
        value = value.strip().replace('"', '').replace(',', '')
        if value.endswith('%'):
            return float(value[:-1])
        if value.endswith('K'):
            return float(value[:-1]) * 1_000
        if value.endswith('M'):
            return float(value[:-1]) * 1_000_000
        if value.endswith('B'):
            return float(value[:-1]) * 1_000_000_000
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan

def parse_date(date_str):
    """
    Parses multiple date formats into a consistent datetime object.
    --- KEY CHANGE HERE ---
    We now force day-first parsing to correctly interpret dates like '12/9/2025' as Sep 12, 2025.
    """
    if isinstance(date_str, str):
        date_str = date_str.strip().replace('"', '')
        # The dayfirst=True parameter is the crucial fix.
        return pd.to_datetime(date_str, dayfirst=True, errors='coerce')
    return pd.NaT

def load_and_clean_data(filepath):
    """Loads the CSV, cleans it, and prepares it for modeling."""
    df = pd.read_csv(filepath)
    
    df.columns = ['Date', 'Price', 'Open', 'High', 'Low', 'Volume', 'Change']
    
    df['Date'] = df['Date'].apply(parse_date)
    df.dropna(subset=['Date'], inplace=True)
    
    # Sort by date to ensure correct time series order
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)

    for col in ['Price', 'Open', 'High', 'Low', 'Volume', 'Change']:
        df[col] = df[col].apply(clean_value)

    df.fillna(0, inplace=True)
    return df