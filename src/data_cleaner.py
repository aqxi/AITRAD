import pandas as pd


def read_data(file_path):
    """Reads a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path)

def clean_data(df):
    print(f"Initial data shape: {len(df)} rows")
    
    # Convert timestamp to datetime
    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='s')
        print("Timestamp converted to datetime format")
    
    # Remove data before 2023
    if 'Timestamp' in df.columns:
        df = df[df['Timestamp'] >= '2023-01-01']
        print(f"After filtering data from 2023 onwards: {len(df)} rows")
    
    print(f"Final data shape: {len(df)} rows")
    return df

if __name__ == "__main__":
    input_file = "btcusd_1-min_data.csv"
    output_file = "cleaned_btcusd_1-min_data.csv"

    data = read_data(input_file)
    cleaned_data = clean_data(data)
    cleaned_data.to_csv(output_file, index=False)
    print(f"Cleaned data saved to {output_file}")