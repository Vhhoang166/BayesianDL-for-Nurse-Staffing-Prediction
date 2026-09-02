import requests
import json
import pandas as pd
import os

# Project root: code/week 1/ -> up twice to repo root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")

# API endpoint
base_url = "https://data.cms.gov/data-api/v1/dataset/7e0d53ba-8f02-4c66-98a5-14a1c997c50d/data"

# States to download
states = {
    "Connecticut": "CT",
    "Florida": "FL",
    "Indiana": "IN"
}

def download_state_data(state_name, state_code):
    print(f"\n{'='*60}")
    print(f"Downloading data for {state_name} ({state_code})")
    print(f"{'='*60}")
    
    # Step 1: Get total number of rows for this state
    # First, get a sample to check the structure
    test_params = {"size": 1, "offset": 0, "keywords": state_name}
    test_response = requests.get(base_url, params=test_params)
    
    if test_response.status_code != 200:
        print(f"Error: API returned status {test_response.status_code}")
        return
    
    # Get stats to see total rows
    stats = requests.get(base_url + "/stats").json()
    total_rows = stats["total_rows"]
    print(f"Total rows in dataset: {total_rows}")
    
    # Step 2: Download all data and filter by state
    all_data = []
    batch_size = 5000
    
    print(f"Downloading and filtering data for {state_name}...")
    for offset in range(0, total_rows, batch_size):
        url = f"{base_url}?size={batch_size}&offset={offset}"
        print(f"Fetching rows {offset} to {offset + batch_size}...", end=" ")
        
        response = requests.get(url)
        if response.status_code != 200:
            print(f"Error: {response.status_code}")
            continue
            
        data = response.json()
        
        # Filter by state code
        state_data = [row for row in data if row.get("STATE") == state_code]
        all_data.extend(state_data)
        
        print(f"Found {len(state_data)} rows for {state_name} in this batch")
    
    print(f"\nTotal rows for {state_name}: {len(all_data)}")
    
    # Step 3: Save to CSV
    if all_data:
        df = pd.DataFrame(all_data)
        csv_file = os.path.join(DATA_DIR, f"pbj_data_{state_name.lower().replace(' ', '_')}_q2_2025.csv")
        df.to_csv(csv_file, index=False)
        print(f"Saved CSV to: {csv_file}")
    else:
        print(f"No data found for {state_name}")
    
    return len(all_data)

# Download data for each state
for state_name, state_code in states.items():
    download_state_data(state_name, state_code)

print(f"\n{'='*60}")
print("All downloads completed!")
print(f"{'='*60}")

