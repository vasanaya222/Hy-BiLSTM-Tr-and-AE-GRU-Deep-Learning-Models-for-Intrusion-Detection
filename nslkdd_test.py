
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import time
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


"========================= Data read =========================================="

file_path = 'archive (1)/KDDTrain+.txt'

column_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "attack_type", "label"
]

df = pd.read_csv(file_path, delimiter=',', names=column_names, header=None)

# Drop unused columns
df.drop(columns=["attack_type", "label"], inplace=True)

df.fillna(df.mean(numeric_only=True), inplace=True)

df = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])

scaler_path = "Features3/scaler.pkl"  
scaler = joblib.load(scaler_path)

print("Length of CSV file: 0 -", len(df) - 1)
row_index = int(input("Enter the row index to select: "))

df_scaled = pd.DataFrame(scaler.transform(df), columns=scaler.feature_names_in_)

if 0 <= row_index < len(df_scaled):
    selected_row = df_scaled.iloc[[row_index]]
    # print(selected_row.to_string(index=False))
else:
    print("Invalid row index! Please enter a valid index within range.")


"======================== Feature Selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection
print('Feature_selection....')

label = np.load('Features3/y_balanced.npy', mmap_mode='r')

selected_features, best_fitness, convergence = ba_abc_feature_selection(selected_row, label)
Data_selected = feature_selection(selected_row, selected_features)


"======================== Feature Extraction ==================================="

from Feature_Extraction import  nmf_feature_extraction
print('Feature_Extraction....')

label = np.load('Features3/y_balanced.npy', mmap_mode='r')

features, labels, loss_curve = nmf_feature_extraction(Data_selected, label)


"================== Data Testing =============================================="

from Model import test_model1, test_model2, test5, test6, test7
print("Testing...\n")

predicted_label1 = test_model1(features, Model_path ='Model/nslkdd_model1.h5', axis=2)
predicted_label2 = test_model2(features, Model_path ='Model/nslkdd_model2.h5', axis=2)

label_mapping1 = {
    'back': 0, 'buffer_overflow': 1, 'ftp_write': 2, 'guess_passwd': 3, 'imap': 4,
    'ipsweep': 5, 'land': 6, 'loadmodule': 7, 'multihop': 8, 'neptune': 9,
    'nmap': 10, 'normal': 11, 'perl': 12, 'phf': 13, 'pod': 14, 'portsweep': 15,
    'rootkit': 16, 'satan': 17, 'smurf': 18, 'spy': 19, 'teardrop': 20,
    'warezclient': 21, 'warezmaster': 22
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


