
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors
from collections import Counter
from sklearn.model_selection import train_test_split

"======================== Data Read ==========================================="
# icids-2019-dataset

# Read the CSV file
file_path = 'archive/DrDoS_DNS_data_1_per.csv'
df = pd.read_csv(file_path)

print(df.columns)

df.columns = df.columns.str.strip()  
label = df.pop('Label')

# Print unique values of the 'label' column
print(label.unique())

# Filter rows where the label is 'DrDoS_DNS'
drdos_dns_data = df[label == 'DrDoS_DNS']

# Select 25,000 rows
drdos_dns = drdos_dns_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_dns.npy', drdos_dns)

# Assuming the column name for the class labels is 'Label'
benign = df[label == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=2500, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN1.npy', benign)


# Read the CSV file
file_path2 = 'archive/DrDoS_LDAP_data_2_0_per.csv'
df2 = pd.read_csv(file_path2)

# Print column names to check for spaces or typos
print("Column names before stripping:", df2.columns.tolist())

# Strip spaces from column names
df2.columns = df2.columns.str.strip()

# Pop the 'Label' column safely
label2 = df2.pop('Label')

# Print unique values of the label column
print("Unique labels:", label2.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_ldap_data = df2[label2 == 'DrDoS_LDAP']

# Select 25,000 rows (if available)
drdos_ldap = drdos_ldap_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_ldap.npy', drdos_ldap)

# Assuming the column name for the class labels is 'Label'
benign = df2[label2 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=1600, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN2.npy', benign)


# Read the CSV file
file_path3 = 'archive/DrDoS_MSSQL_data_1_3_per.csv'
df3 = pd.read_csv(file_path3)

# Print column names to check for spaces or typos
print("Column names before stripping:", df3.columns.tolist())

# Strip spaces from column names
df3.columns = df3.columns.str.strip()

# Pop the 'Label' column safely
label3 = df3.pop('Label')

# Print unique values of the label column
print("Unique labels:", label3.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_mssql_data = df3[label3 == 'DrDoS_MSSQL']

# Select 25,000 rows (if available)
drdos_mssql = drdos_mssql_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_mssql.npy', drdos_mssql)

# Assuming the column name for the class labels is 'Label'
benign = df3[label3 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=2000, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN3.npy', benign)


# Read the CSV file
file_path4 = 'archive/DrDoS_NetBIOS_data_1_3_per.csv'
df4 = pd.read_csv(file_path4)

# Print column names to check for spaces or typos
print("Column names before stripping:", df4.columns.tolist())

# Strip spaces from column names
df4.columns = df4.columns.str.strip()

# Pop the 'Label' column safely
label4 = df4.pop('Label')

# Print unique values of the label column
print("Unique labels:", label4.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_netbios_data = df4[label4 == 'DrDoS_NetBIOS']

# Select 25,000 rows (if available)
drdos_netbios = drdos_netbios_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_netbios.npy', drdos_netbios)

# Assuming the column name for the class labels is 'Label'
benign = df4[label4 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=1700, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN4.npy', benign)


# Read the CSV file
file_path5 = 'archive/DrDoS_NTP_data_data_5_per.csv'
df5 = pd.read_csv(file_path5)

# Print column names to check for spaces or typos
print("Column names before stripping:", df5.columns.tolist())

# Strip spaces from column names
df5.columns = df5.columns.str.strip()

# Pop the 'Label' column safely
label5 = df5.pop('Label')

# Print unique values of the label column
print("Unique labels:", label5.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_ntp_data = df5[label5 == 'DrDoS_NTP']

# Select 25,000 rows (if available)
drdos_ntp = drdos_ntp_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_ntp.npy', drdos_ntp)

# Assuming the column name for the class labels is 'Label'
benign = df5[label5 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=8200, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN5.npy', benign)


# Read the CSV file
file_path6 = 'archive/DrDoS_SNMP_data_1_3_per.csv'
df6 = pd.read_csv(file_path6)

# Print column names to check for spaces or typos
print("Column names before stripping:", df6.columns.tolist())

# Strip spaces from column names
df6.columns = df6.columns.str.strip()

# Pop the 'Label' column safely
label6 = df6.pop('Label')

# Print unique values of the label column
print("Unique labels:", label6.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_snmp_data = df6[label6 == 'DrDoS_SNMP']

# Select 25,000 rows (if available)
drdos_snmp = drdos_snmp_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_snmp.npy', drdos_snmp)

# Assuming the column name for the class labels is 'Label'
benign = df6[label6 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=1500, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN6.npy', benign)


# Read the CSV file
file_path7 = 'archive/DrDoS_SSDP_data_2_per.csv'
df7 = pd.read_csv(file_path7)

# Print column names to check for spaces or typos
print("Column names before stripping:", df7.columns.tolist())

# Strip spaces from column names
df7.columns = df7.columns.str.strip()

# Pop the 'Label' column safely
label7 = df7.pop('Label')

# Print unique values of the label column
print("Unique labels:", label7.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_ssdp_data = df7[label7 == 'DrDoS_SSDP']

# Select 25,000 rows (if available)
drdos_ssdp = drdos_ssdp_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_ssdp.npy', drdos_ssdp)

# Assuming the column name for the class labels is 'Label'
benign = df7[label7 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=700, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN7.npy', benign)


# Read the CSV file
file_path8 = 'archive/DrDoS_UDP_data_2_per.csv'
df8 = pd.read_csv(file_path8)

# Print column names to check for spaces or typos
print("Column names before stripping:", df8.columns.tolist())

# Strip spaces from column names
df8.columns = df8.columns.str.strip()

# Pop the 'Label' column safely
label8 = df8.pop('Label')

# Print unique values of the label column
print("Unique labels:", label8.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_udp_data = df8[label8 == 'DrDoS_UDP']

# Select 25,000 rows (if available)
drdos_udp = drdos_udp_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_udp.npy', drdos_udp)

# Assuming the column name for the class labels is 'Label'
benign = df8[label8 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=2000, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN8.npy', benign)


# Read the CSV file
file_path9 = 'archive/syn_data.csv'
df9 = pd.read_csv(file_path9)

# Print column names to check for spaces or typos
print("Column names before stripping:", df9.columns.tolist())

# Strip spaces from column names
df9.columns = df9.columns.str.strip()

# Pop the 'Label' column safely
label9 = df9.pop('Label')

# Print unique values of the label column
print("Unique labels:", label9.unique())

# Filter rows where the label is 'DrDoS_LDAP'
drdos_syn_data = df9[label9 == 'Syn']

# Select 25,000 rows (if available)
drdos_syn = drdos_syn_data.sample(n=25000, random_state=42)  
# np.save('Features2/drdos_syn.npy', drdos_syn)

# Assuming the column name for the class labels is 'Label'
benign = df9[label9 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=300, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN9.npy', benign)


# Read the CSV file
file_path10 = 'archive/UDPLag_data_2_0_per.csv'
df10 = pd.read_csv(file_path10)

# Print column names to check for spaces or typos
print("Column names before stripping:", df10.columns.tolist())

# Strip spaces from column names
df10.columns = df10.columns.str.strip()

# Pop the 'Label' column safely
label10 = df10.pop('Label')

# Print unique values of the label column
print("Unique labels:", label10.unique())

# Filter rows where the label is 'DrDoS_LDAP'
udp_lag_data = df10[label10 == 'UDP-lag']

# Select 25,000 rows (if available)
udp_lag = udp_lag_data.sample(n=25000, random_state=42)  
# np.save('Features2/udp_lag.npy', udp_lag)

# Assuming the column name for the class labels is 'Label'
benign = df10[label10 == 'BENIGN']

# Randomly sample 2,500 rows from the 'BENIGN' class
benign = benign.sample(n=3500, random_state=42)
np.asarray(benign)

# np.save('Features2/BENIGN10.npy', benign)


a1 = np.load('Features2/BENIGN1.npy', allow_pickle=True)
a2 = np.load('Features2/BENIGN2.npy', allow_pickle=True)
a3 = np.load('Features2/BENIGN3.npy', allow_pickle=True)
a4 = np.load('Features2/BENIGN4.npy', allow_pickle=True)
a5 = np.load('Features2/BENIGN5.npy', allow_pickle=True)
a6 = np.load('Features2/BENIGN6.npy', allow_pickle=True)
a7 = np.load('Features2/BENIGN7.npy', allow_pickle=True)
a8 = np.load('Features2/BENIGN8.npy', allow_pickle=True)
a9 = np.load('Features2/BENIGN9.npy', allow_pickle=True)
a10 = np.load('Features2/BENIGN10.npy', allow_pickle=True)


df = np.concatenate((a1, a2, a3, a4, a5, a6, a7, a8, a9, a10), axis = 0) 
# np.save("Features2/Concate_benign.npy", df)


b1 = np.load('Features2/Concate_benign.npy', allow_pickle=True)
b2 = np.load('Features2/drdos_ldap.npy', allow_pickle=True)
b3 = np.load('Features2/drdos_mssql.npy', allow_pickle=True)
b4 = np.load('Features2/drdos_netbios.npy', allow_pickle=True)
b5 = np.load('Features2/drdos_ntp.npy', allow_pickle=True)
b6 = np.load('Features2/drdos_snmp.npy', allow_pickle=True)
b7 = np.load('Features2/drdos_ssdp.npy', allow_pickle=True)
b8 = np.load('Features2/drdos_udp.npy', allow_pickle=True)
b9 = np.load('Features2/drdos_syn.npy', allow_pickle=True)
b10 = np.load('Features2/udp_lag.npy', allow_pickle=True)
b11 = np.load('Features2/drdos_dns.npy', allow_pickle=True)


df = np.concatenate((b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11), axis = 0) 
# np.save("Features2/df.npy", df)


# Create label mapping
label_mapping = {
    "Benign": 0,
    "drdos_ldap": 1,
    "drdos_mssql": 2,
    "drdos_netbios": 3,
    "drdos_ntp": 4,
    "drdos_snmp": 5,
    "drdos_ssdp": 6,
    "drdos_udp": 7,
    "drdos_syn": 8,
    "udp_lag": 9,
    "drdos_dns": 10
}

# Assign labels to each of the feature arrays
label = np.concatenate([
    np.full(b1.shape[0], label_mapping["Benign"]),
    np.full(b2.shape[0], label_mapping["drdos_ldap"]),
    np.full(b3.shape[0], label_mapping["drdos_mssql"]),
    np.full(b4.shape[0], label_mapping["drdos_netbios"]),
    np.full(b5.shape[0], label_mapping["drdos_ntp"]),
    np.full(b6.shape[0], label_mapping["drdos_snmp"]),
    np.full(b7.shape[0], label_mapping["drdos_ssdp"]),
    np.full(b8.shape[0], label_mapping["drdos_udp"]),
    np.full(b9.shape[0], label_mapping["drdos_syn"]),
    np.full(b10.shape[0], label_mapping["udp_lag"]),
    np.full(b11.shape[0], label_mapping["drdos_dns"]),
])

# np.save('Features2/label.npy', label)

"======================== Load Data and label =================================="

# Load data
data = np.load("Features2/df.npy", allow_pickle=True)
label = np.load("Features2/label.npy", allow_pickle=True)

# Convert to DataFrame if the data is not already a DataFrame
if not isinstance(data, pd.DataFrame):
    data = pd.DataFrame(data)

# Identify non-numeric columns
non_numeric_cols = data.select_dtypes(exclude=[np.number]).columns

encoder = LabelEncoder()

# Ensure all data in the non-numeric columns is converted to strings
for col in non_numeric_cols:
    data[col] = data[col].astype(str)  
    data[col] = encoder.fit_transform(data[col])

# Save the encoder for later use
# with open("Features2/encoder.pkl", "wb") as f:
#     pickle.dump(encoder, f)

# Handle null values by filling with column mean
data.fillna(data.mean(), inplace=True)

# Apply Min-Max scaling
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Save the scaler for later use
# with open("Features2/scaler.pkl", "wb") as f:
#     pickle.dump(scaler, f)

# Optionally, save the scaled data if needed
# np.save("Features2/data_scaled.npy", data_scaled)


Data = np.load('Features2/data_scaled.npy', allow_pickle=True)
label = np.load("Features2/label.npy", mmap_mode='r')

"======================== Resampling ==========================================="

# Improved Synthetic Minority Oversampling Technique (ISmoT)

class ISmoT:
    def __init__(self, k_neighbors=5, threshold=0.5, target_samples=50000):
        self.k_neighbors = k_neighbors
        self.threshold = threshold
        self.target_samples = target_samples

    def fit_resample(self, X, y):
        # Convert X to NumPy if it's a DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()

        y = np.array(y, dtype=np.int64).flatten()
        original_counts = Counter(y)
        min_class_count = min(original_counts.values())

        # Ensure k_neighbors is at least 1 and does not exceed min_class_count - 1
        k_neighbors = max(
            1, min(self.k_neighbors, max(min_class_count - 1, 1)))

        smote = SMOTE(k_neighbors=k_neighbors)
        X_res, y_res = smote.fit_resample(X, y)

        # Identify synthetic samples
        synthetic_mask = np.ones(len(X_res), dtype=bool)
        synthetic_mask[:len(X)] = False
        synthetic_samples, synthetic_labels = X_res[synthetic_mask], y_res[synthetic_mask]

        # Compute distances for thresholding
        nn = NearestNeighbors(n_neighbors=min(self.k_neighbors, len(X)))
        nn.fit(X)
        distances, _ = nn.kneighbors(synthetic_samples)

        mean_distances = np.mean(distances, axis=1)
        threshold_value = np.percentile(mean_distances, self.threshold * 100)
        keep_indices = mean_distances < threshold_value

        filtered_synthetic_samples = synthetic_samples[keep_indices]
        filtered_synthetic_labels = synthetic_labels[keep_indices]

        synthetic_counts = Counter(filtered_synthetic_labels)

        # Create a final dataset with exactly target_samples per class
        final_X, final_y = [], []
        for class_label in np.unique(y):
            # Get original and synthetic samples for the class
            class_original_indices = np.where(y == class_label)[0]
            class_original_samples = X[class_original_indices]  

            class_synthetic_indices = np.where(
                filtered_synthetic_labels == class_label)[0]
            class_synthetic_samples = filtered_synthetic_samples[class_synthetic_indices]

            # Determine how many synthetic samples are needed
            current_count = len(class_original_samples)
            needed_count = max(0, self.target_samples - current_count)

            # Select the required number of synthetic samples
            if needed_count > 0 and len(class_synthetic_samples) > 0:
                num_selected = min(needed_count, len(class_synthetic_samples))
                selected_synthetic_samples = class_synthetic_samples[:num_selected]
                selected_synthetic_labels = np.full(num_selected, class_label)
            else:
                selected_synthetic_samples = np.empty((0, X.shape[1]))
                selected_synthetic_labels = np.empty(0, dtype=np.int64)

            # Stack original and synthetic samples
            class_final_X = np.vstack(
                (class_original_samples, selected_synthetic_samples))
            class_final_y = np.hstack(
                (np.full(len(class_original_samples), class_label), selected_synthetic_labels))

            # Ensure exactly target_samples per class
            while len(class_final_X) < self.target_samples:
                extra_samples = class_final_X[: self.target_samples -
                                              len(class_final_X)]
                extra_labels = class_final_y[: self.target_samples -
                                             len(class_final_y)]
                class_final_X = np.vstack((class_final_X, extra_samples))
                class_final_y = np.hstack((class_final_y, extra_labels))

            final_X.append(class_final_X)
            final_y.append(class_final_y)

        # Combine all classes
        X_res = np.vstack(final_X)
        y_res = np.hstack(final_y)

        return X_res, y_res, original_counts, synthetic_counts


# Load Data
X = Data
y = np.load("Features2/label.npy", mmap_mode='r')

# Apply ISmoT
ismot = ISmoT(k_neighbors=5, threshold=0.5, target_samples=50000)
X_resampled, y_resampled, original_counts, synthetic_counts = ismot.fit_resample(X, y)


# np.save('Features2/X_resampled.npy', X_resampled)
# np.save('Features2/y_resampled.npy', y_resampled)

Data = np.load('Features2/X_resampled.npy', mmap_mode='r')
label = np.load('Features2/y_resampled.npy', mmap_mode='r')


"======================== Feature selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection

selected_features, best_fitness, convergence = ba_abc_feature_selection(Data, label)
Data_selected2 = feature_selection(Data, selected_features)
# np.save('Features2/Features2.npy', Data_selected2)
# np.save('Features2/selected_features.npy', selected_features)

Data = np.load('Features2/Features2.npy', mmap_mode='r')
label = np.load('Features2/y_resampled.npy', mmap_mode='r')


"======================== Feature Extraction ==================================="



from Feature_Extraction import  nmf_feature_extraction

features, labels, loss_curve = nmf_feature_extraction(Data, label)
# np.save('Features2/Feature_Extraction.npy', features)


Feature_Extraction = np.load('Features2/Feature_Extraction.npy', mmap_mode='r')
label = np.load('Features2/y_resampled.npy', mmap_mode='r')

"======================== Train Test split ====================================="

X_train, X_test, y_train, y_test = train_test_split(Feature_Extraction, label, test_size=0.2, random_state=42)

# Save the train and test datasets as .npy files
# np.save('Features2/X_train.npy', X_train)
# np.save('Features2/X_test.npy', X_test)
# np.save('Features2/y_train.npy', y_train)
# np.save('Features2/y_test.npy', y_test)

X_train = np.load('Features2/X_train.npy', mmap_mode='r')
X_test = np.load('Features2/X_test.npy', mmap_mode='r')
y_train = np.load('Features2/y_train.npy', mmap_mode='r')
y_test = np.load('Features2/y_test.npy', mmap_mode='r')


"======================== Model ==============================================="

from Model import train_Hyb_DCBi_Tr, train_AE_GRU

num_classes = 11
input_shape = (128,1)

train_model =  train_Hyb_DCBi_Tr(X_train, y_train, X_test, y_test, input_shape, num_classes)
# train_model.save('Model/icids_2019_model_1.h5')

train_model1 = train_AE_GRU(X_train, y_train, X_test, y_test, input_shape, num_classes)
train_model1.save('Model/icids_2019_model_2.h5')

