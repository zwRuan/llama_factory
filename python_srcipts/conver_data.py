import os
import json
import pandas as pd
from tqdm import tqdm

# Function to load the parquet files
def load_parquet_files(data_dir):
    all_data = []
    for file_name in os.listdir(data_dir):
        if file_name.endswith(".parquet"):
            file_path = os.path.join(data_dir, file_name)
            df = pd.read_parquet(file_path)
            all_data.append(df)
    
    # Concatenate all the data into one dataframe
    data = pd.concat(all_data, ignore_index=True)
    return data

# Function to convert the dataset to LLaMA-Factory format
def convert_to_llama_factory_format(data):
    formatted_data = []
    
    for _, entry in tqdm(data.iterrows(), total=data.shape[0]):
        formatted_entry = {
            "instruction": entry['problem'],
            "output": entry['solution'],
        }
        formatted_data.append(formatted_entry)
    
    return formatted_data

# Function to save the formatted dataset into a JSON file
def save_to_json(formatted_data, output_path):
    with open(output_path, 'w') as f:
        json.dump(formatted_data, f, indent=4)
    
# Define file paths
data_dir = '/volume/pt-train/users/wzhang/ghchen/rzw/DATA/NuminaMath-1.5/data'  # Path to data directory
output_file_path = '/volume/pt-train/users/wzhang/ghchen/rzw/CODE/LLaMA-Factory/data/numinamath_1_5.json'  # Output path for the formatted dataset

# Load the dataset from Parquet files
data = load_parquet_files(data_dir)

# Convert the dataset to LLaMA-Factory format
formatted_dataset = convert_to_llama_factory_format(data)

# Save the converted dataset
save_to_json(formatted_dataset, output_file_path)

print(f"Converted dataset saved to {output_file_path}")
