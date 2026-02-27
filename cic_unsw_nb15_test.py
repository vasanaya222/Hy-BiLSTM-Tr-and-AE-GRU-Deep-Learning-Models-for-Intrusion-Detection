import numpy as np
import pandas as pd
import joblib
import time
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


"========================= Data read =========================================="

# File path
data_path = 'Dataset1/Data.csv'

# Load the dataset
df = pd.read_csv(data_path, delimiter=',')
print("Length of CSV file: 0 -", len(df) - 1)

# Get row index from user
row_index = int(input("Enter the row index to select: "))
print("\n")

# Validate index range
if 0 <= row_index < len(df):
    # Select the specific row
    selected_row = df.iloc[[row_index]]

    # Handle null values (in-place)
    selected_row.fillna(selected_row.mean(), inplace=True)

    # Load the fitted MinMaxScaler from the .pkl file
    scaler_path = 'Features1/Scaler.pkl'
    try:
        # Check if the scaler file exists
        scaler = joblib.load(scaler_path)

        # Normalize the selected row using the fitted scaler
        normalized_row = scaler.transform(selected_row)

        # Convert to DataFrame (optional, for clarity)
        normalized_row_df = pd.DataFrame(normalized_row, columns=selected_row.columns)

    except FileNotFoundError:
        print(f"Scaler file not found at {scaler_path}. Please ensure the scaler is saved correctly.")

else:
    print("Invalid row index! Please enter a valid index within range.")


"======================== Feature Selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection
print('Feature_selection...')

label = np.load('Features1/y_balanced.npy', mmap_mode='r')

selected_features, best_fitness, convergence = ba_abc_feature_selection(normalized_row_df, label)
Data_selected = feature_selection(normalized_row_df, selected_features)


"======================== Feature Extraction ==================================="

from Feature_Extraction import  nmf_feature_extraction
print('Feature_Extraction...')

label = np.load('Features1/y_balanced.npy', mmap_mode='r')

features, labels, loss_curve = nmf_feature_extraction(Data_selected, label)


"================== Data Testing =============================================="

from Model import test_model1, test_model2, test5, test6, test7
print("Testing...\n")

predicted_label1 = test_model1(features, Model_path ='Model/cic_unsw_nb15_model1.h5', axis=0)
predicted_label2 = test_model2(features, Model_path ='Model/cic_unsw_nb15_model2.h5', axis=0)

label_mapping1 = {
    'Benign': 0,
    'Analysis': 1,
    'Backdoor': 2,
    'DoS': 3,
    'Exploits': 4,
    'Fuzzers': 5,
    'Generic': 6,
    'Reconnaissance': 7,
    'Shellcode': 8,
    'Worms': 9
}

if isinstance(predicted_label1, np.ndarray):
    Predicted = predicted_label1.item() 

label_names = {v: k for k, v in label_mapping1.items()}
predicted_name1 = label_names.get(Predicted, "Unknown")

print("Predicted Classification Label:", predicted_label1)
print("Predicted Classification name:", predicted_name1)


if isinstance(predicted_label2, np.ndarray):
    Predicted = predicted_label2.item() 

label_names = {v: k for k, v in label_mapping1.items()}
predicted_name2 = label_names.get(Predicted, "Unknown")




