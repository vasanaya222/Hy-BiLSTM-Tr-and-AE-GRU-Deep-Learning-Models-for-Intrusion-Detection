
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors
from collections import Counter
from sklearn.model_selection import train_test_split

"======================== Data read ==========================================="
# nslkdd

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

# Read the file
df = pd.read_csv(file_path, delimiter=',', names=column_names, header=None)

# Handle missing values (fill with mean for numerical columns)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Encode categorical features (One-hot encoding for 'protocol_type', 'service', 'flag')
df = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])

# Encode the 'label' column
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["label"])

# Save label encoder classes for later decoding
# np.save("Features3/label_classes.npy", label_encoder.classes_)

# Separate labels (attack_type)
attack_labels = df.pop("attack_type")

# Encode attack types
attack_label_encoder = LabelEncoder()
df["attack_type_encoded"] = attack_label_encoder.fit_transform(attack_labels)

# Save attack label encoder classes
# np.save("Features3/attack_label_classes.npy", attack_label_encoder.classes_)

# Apply Min-Max normalization to numerical features (excluding 'label' and 'attack_type_encoded')
scaler = MinMaxScaler()
features = df.drop(columns=["label", "attack_type_encoded"])  
features_scaled = scaler.fit_transform(features)

# with open("Features3/scaler.pkl", "wb") as f:
#     pickle.dump(scaler, f)

# Convert back to DataFrame (optional)
df_scaled = pd.DataFrame(features_scaled, columns=features.columns)

# Save preprocessed features and labels
# np.save('Features3/labels.npy', df["label"].to_numpy())


# Your label mapping dictionary
label_mapping = {
    'back': 0, 'buffer_overflow': 1, 'ftp_write': 2, 'guess_passwd': 3, 'imap': 4,
    'ipsweep': 5, 'land': 6, 'loadmodule': 7, 'multihop': 8, 'neptune': 9,
    'nmap': 10, 'normal': 11, 'perl': 12, 'phf': 13, 'pod': 14, 'portsweep': 15,
    'rootkit': 16, 'satan': 17, 'smurf': 18, 'spy': 19, 'teardrop': 20,
    'warezclient': 21, 'warezmaster': 22
}

labels = attack_labels.map(label_mapping)
# np.save('Features3/labels.npy', labels)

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
            class_original_samples = X[class_original_indices]  # Now safe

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
X = df_scaled
y = np.load("Features3/labels.npy", mmap_mode='r')

# Apply ISmoT
ismot = ISmoT(k_neighbors=5, threshold=0.5, target_samples=50000)
X_resampled, y_resampled, original_counts, synthetic_counts = ismot.fit_resample(X, y)

# np.save('Features3/X_resampled.npy', X_resampled)
# np.save('Features3/y_resampled.npy', y_resampled)

X_resampled = np.load('Features3/X_resampled.npy', mmap_mode='r')
y_resampled = np.load('Features3/y_resampled.npy', mmap_mode='r')

# Find indices where y_resampled is 0 (class 0)
class_11_indices = np.where(y_resampled == 11)[0]

# If there are more than 50,000 samples for class 0, slice the array to have exactly 50,000
if len(class_11_indices) > 50000:
    class_11_indices = class_11_indices[:50000]

# Find indices for all other classes
other_class_indices = np.where(y_resampled != 11)[0]

# Combine the filtered indices
final_indices = np.concatenate((class_11_indices, other_class_indices))

# Create the balanced dataset
X_balanced = X_resampled[final_indices]
y_balanced = y_resampled[final_indices]

# np.save('Features3/X_balanced.npy', X_balanced)
# np.save('Features3/y_balanced.npy', y_balanced)

Data = np.load('Features3/X_balanced.npy', mmap_mode='r')
label = np.load('Features3/y_balanced.npy', mmap_mode='r')


"======================== Feature Selection ====================================="

from Feature_selection import  ba_abc_feature_selection, feature_selection

selected_features, best_fitness, convergence = ba_abc_feature_selection(Data, label)
Data_selected2 = feature_selection(Data, selected_features)
# np.save('Features3/Features2.npy', Data_selected2)
# np.save('Features3/selected_features.npy', selected_features)

Data = np.load('Features3/Features2.npy', mmap_mode='r')
label = np.load('Features3/y_balanced.npy', mmap_mode='r')


"======================== Feature selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection

selected_features, best_fitness, convergence = ba_abc_feature_selection(Data, label)
Data_selected2 = feature_selection(Data, selected_features)
# np.save('Features3/Features2.npy', Data_selected2)
# np.save('Features3/selected_features.npy', selected_features)

Data = np.load('Features3/Features2.npy', mmap_mode='r')
label = np.load('Features3/y_balanced.npy', mmap_mode='r')


"======================== Feature Extraction ==================================="

from Feature_Extraction import  nmf_feature_extraction

features, labels, loss_curve = nmf_feature_extraction(Data, label)
# np.save('Features3/Feature_Extraction.npy', features)


Feature_Extraction = np.load('Features3/Feature_Extraction.npy', mmap_mode='r')
label = np.load('Features3/y_balanced.npy', mmap_mode='r')

"======================== Train Test split ====================================="

X_train, X_test, y_train, y_test = train_test_split(Feature_Extraction, label, test_size=0.2, random_state=42)

# Save the train and test datasets as .npy files
# np.save('Features3/X_train.npy', X_train)
# np.save('Features3/X_test.npy', X_test)
# np.save('Features3/y_train.npy', y_train)
# np.save('Features3/y_test.npy', y_test)

X_train = np.load('Features3/X_train.npy', mmap_mode='r')
X_test = np.load('Features3/X_test.npy', mmap_mode='r')
y_train = np.load('Features3/y_train.npy', mmap_mode='r')
y_test = np.load('Features3/y_test.npy', mmap_mode='r')


"======================== Model ==============================================="

from Model import train_Hyb_DCBi_Tr, train_AE_GRU

num_classes = 23
input_shape = (128,1)

train_model =  train_Hyb_DCBi_Tr(X_train, y_train, X_test, y_test, input_shape, num_classes)
# train_model.save('Model/nslkdd_model1.h5')

train_model1 = train_AE_GRU(X_train, y_train, X_test, y_test, input_shape, num_classes)
# train_model1.save('Model/nslkdd_model.h5')


