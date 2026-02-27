# -*- coding: utf-8 -*-
"""
Created on Fri Feb 27 18:23:22 2026

@author: ss10268
"""

import numpy as np
import pandas as pd
import joblib
import time
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import sys
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


"========================= Data read =========================================="

try:
    Data = np.load('Features4/Data.npy', allow_pickle=True)
except FileNotFoundError:
    print("Error: 'Features4/Data.npy' not found.")
    sys.exit()

print("Available index range: 0 to", len(Data) - 1)

try:
    row_index = int(input("Enter the row index to select: "))
except ValueError:
    print("Invalid input! Please enter an integer.")
    sys.exit()

if not (0 <= row_index < len(Data)):
    print("Invalid index! Must be within range.")
    sys.exit()

data_df = pd.DataFrame(Data.tolist())  

if data_df.empty:
    print("Loaded DataFrame is empty. Check your .npy file structure.")
    sys.exit()

non_numeric_cols = data_df.select_dtypes(exclude=[np.number]).columns
label_encoders = {}

for col in non_numeric_cols:
    le = LabelEncoder()
    data_df[col] = le.fit_transform(data_df[col].astype(str))
    label_encoders[col] = le  

data_df.replace([np.inf, -np.inf], np.nan, inplace=True)
data_df.fillna(data_df.mean(), inplace=True)
data_df = data_df.astype(float)

scaler_path = 'Features4/Scaler.pkl'

try:
    scaler = joblib.load(scaler_path)
except FileNotFoundError:
    print(f"Error: Scaler file not found at '{scaler_path}'")
    sys.exit()

data_scaled = scaler.transform(data_df)

selected_row = data_scaled[row_index].reshape(1, -1)


"======================== Feature Selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection1
print('Feature_selection....')

label = np.load('Features4/y_resampled.npy', mmap_mode='r')

selected_features, best_fitness, convergence = ba_abc_feature_selection(selected_row, label)
Data_selected = feature_selection1(selected_row, selected_features)


"======================== Feature Extraction ==================================="

from Feature_Extraction import  nmf_feature_extraction
print('Feature_Extraction....')

label = np.load('Features4/y_resampled.npy', mmap_mode='r')

features, labels, loss_curve = nmf_feature_extraction(Data_selected, label)


"================== Data Testing =============================================="

from Model import test_model1, test_model2
print("Testing...\n")

predicted_label1 = test_model1(features, Model_path ='Model/Bot_iot_model1.h5', axis=1)
predicted_label2 = test_model2(features, Model_path ='Model/Bot_iot_model2.h5', axis=1)

label_mapping1 = {
    "DDos": 0,
    "DoS": 1,
    "Server Scanning  ": 2,
    "Keylogging ": 3,
    "Data Theft": 4,
    "Normal  ": 5,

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

print("Predicted Classification Label:", predicted_label2)
print("Predicted Classification Label:", predicted_name2)
