# -*- coding: utf-8 -*-

import pandas as pd 
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.neighbors import NearestNeighbors




df1 = pd.read_csv('BOT-IOT/data_1.csv')
df2 = pd.read_csv("BOT-IOT/data_3.csv")
df3 = pd.read_csv("BOT-IOT/data_4.csv")


df = pd.concat([df1,df2])
del df1,df2
df = pd.concat([df,df3])
del df3


nRow, nCol = df.shape

# df.head()
# list(df.columns)

from sklearn.model_selection import train_test_split
# data = df.iloc[:200000, :]
train, test =train_test_split(df,test_size=0.3, random_state=10)
train.replace([np.inf, -np.inf], np.nan, inplace=True)
  
# Dropping all the rows with nan values
train.dropna(inplace=True)

train_label = train['subcategory'].value_counts()

Y = train['subcategory']
y=train.copy()


y.loc[y['subcategory'] == 'UDP', 'subcategory'] = 'DDos'
y.loc[y['subcategory'] == 'TCP', 'subcategory'] = 'Dos'
y.loc[y['subcategory'] == 'HTTP', 'subcategory'] = 'Dos'
y.loc[y['subcategory'] == 'Service_Scan', 'subcategory'] = 'Server Scanning'
y.loc[y['subcategory'] == 'OS_Fingerprint', 'subcategory'] = 'OS Fingerprinting'
y.loc[y['subcategory'] == 'Data_Exfiltration', 'subcategory'] = 'Data Theft'

train_label=y['subcategory']
train_label=np.asarray(train_label)


Attack=[]
for x in range(len(train_label)):
    if train_label[x]=="DDos" :
        Attack.append(0)
    elif train_label[x]=="DoS":
        Attack.append(1)
    elif train_label[x]=="Server Scanning":
        Attack.append(2)
    elif train_label[x]=="OS Fingerprinting":
        Attack.append(3)
    elif train_label[x]=="Keylogging":
        Attack.append(4)
    elif train_label[x]=="Data Theft":
        Attack.append(5)
    elif train_label[x]=="Normal":
        Attack.append(6)
    else:
        Attack.append(6)
        
  

    
  
    
        
Att_Normal_cls = np.asarray(Attack)
y = np.asarray(Attack)

Fs_label = train.drop(['flgs','sport','saddr','dport','daddr','proto','state','category','subcategory'], axis=1) 


"""  ------------ PreProcessing ------------ """

# ------ handling of missing data -------- #
df_records_dropped = Fs_label.dropna(axis=0) 

# ------ Data normalization ------- #

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
Data = scaler.fit_transform(df_records_dropped)

from sklearn import preprocessing
lb = preprocessing.LabelBinarizer()
y = lb.fit_transform(y)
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
y = np.load("Features4/label.npy", mmap_mode='r')

# Apply ISmoT
ismot = ISmoT(k_neighbors=5, threshold=0.5, target_samples=50000)
X_resampled, y_resampled, original_counts, synthetic_counts = ismot.fit_resample(X, y)


# np.save('Features2/X_resampled.npy', X_resampled)
# np.save('Features2/y_resampled.npy', y_resampled)

Data = np.load('Features4/X_resampled.npy', mmap_mode='r')
label = np.load('Features4/y_resampled.npy', mmap_mode='r')


"======================== Feature selection ==================================="

from Feature_selection import ba_abc_feature_selection, feature_selection

selected_features, best_fitness, convergence = ba_abc_feature_selection(Data, label)
Data_selected2 = feature_selection(Data, selected_features)
# np.save('Features2/Features4.npy', Data_selected2)
# np.save('Features2/selected_features.npy', selected_features)

Data = np.load('Features4/Features2.npy', mmap_mode='r')
label = np.load('Features4/y_resampled.npy', mmap_mode='r')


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

X_train = np.load('Features4/X_train.npy', mmap_mode='r')
X_test = np.load('Features4/X_test.npy', mmap_mode='r')
y_train = np.load('Features4/y_train.npy', mmap_mode='r')
y_test = np.load('Features4/y_test.npy', mmap_mode='r')


"======================== Model ==============================================="

from Model import train_Hyb_DCBi_Tr, train_AE_GRU

num_classes = len(np.unique(y_train))
input_shape = X_train.shape[1:]

train_model =  train_Hyb_DCBi_Tr(X_train, y_train, X_test, y_test, input_shape, num_classes)
# train_model.save('Model/Bot_iot_model1.h5')

train_model1 = train_AE_GRU(X_train, y_train, X_test, y_test, input_shape, num_classes)
train_model1.save('Model/Bot_iot_model2.h5')













