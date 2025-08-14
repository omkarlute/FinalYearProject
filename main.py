import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense
from keras import backend as K
import xgboost as xgb
import numpy as np
from sklearn.linear_model import LogisticRegression
import time

# Load dataset
train_data = pd.read_csv('D:/Final Year Project/dataset/KDDTrain+.txt', header=None)

# Define column names
column_names = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
    'logged_in', 'num_compromised', 'root_shell', 'su_attempted',
    'num_root', 'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'extra'
]

train_data.columns = column_names

# Check for missing values
print("Final Missing values in Training Data:")
print(train_data.isnull().sum())

# One-hot encoding for non-numeric columns
non_numeric_cols = train_data.select_dtypes(include=['object']).columns
train_data_encoded = pd.get_dummies(train_data, columns=non_numeric_cols, drop_first=True)

# Separate features and labels
label_columns = [col for col in train_data_encoded.columns if col.startswith('label_')]
X = train_data_encoded.drop(columns=label_columns)
y = train_data_encoded[label_columns]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Random Forest Classifier
# -----------------------------
rf_model = MultiOutputClassifier(RandomForestClassifier(random_state=42, class_weight='balanced'))
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
print("\nRandom Forest Overall Accuracy:", accuracy_rf)
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf, zero_division=0))

# -----------------------------
# Deep Neural Network
# -----------------------------
def build_dnn_model(input_shape, output_shape):
    model = Sequential()
    model.add(Dense(32, activation='relu', input_shape=(input_shape,)))  # Reduce size
    model.add(Dense(16, activation='relu'))
    model.add(Dense(output_shape, activation='sigmoid'))  # Multi-label classification
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


dnn_model = build_dnn_model(X.shape[1], y.shape[1])
dnn_model.fit(X_train_scaled, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=1)

y_pred_dnn = (dnn_model.predict(X_test_scaled) > 0.5).astype(int)
accuracy_dnn = accuracy_score(y_test, y_pred_dnn)
print("\nDNN Overall Accuracy:", accuracy_dnn)
print("\nDNN Classification Report:")
print(classification_report(y_test, y_pred_dnn, zero_division=0))

# -----------------------------
# Logistic Regression
# -----------------------------
start_time = time.time()

lr_model = MultiOutputClassifier(
    LogisticRegression(random_state=42, max_iter=5, solver='lbfgs')
)
lr_model.fit(X_train_scaled, y_train)

# Timing the process
print(f"\nLogistic Regression Training Time: {time.time() - start_time:.2f} seconds")

# Predictions and Evaluation
y_pred_lr = lr_model.predict(X_test_scaled)

# Accuracy
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print("\nLogistic Regression Overall Accuracy (with scaling):", accuracy_lr)

# Classification Report
print("\nLogistic Regression Classification Report (with scaling):")
print(classification_report(y_test, y_pred_lr, zero_division=0))


# Initialize the XGBoost model
xgb_model = xgb.XGBClassifier(objective='binary:logistic', use_label_encoder=False, eval_metric='logloss', random_state=42)

# Train the model
xgb_model.fit(X_train, y_train)

# Make predictions
y_pred_xgb = xgb_model.predict(X_test)

# Calculate accuracy
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
print("\nXGBoost Overall Accuracy:", accuracy_xgb)

# Classification report
print("\nXGBoost Classification Report:")
print(classification_report(y_test, y_pred_xgb, zero_division=0))

# Feature importances
feature_importances = xgb_model.feature_importances_
print("\n--- XGBoost Feature Importances ---")
for feature, importance in zip(X.columns[:10], feature_importances[:10]):
    print(f"Feature: {feature}, Importance: {importance:.4f}")
    
    
# -----------------------------
# Model Performance Comparisonr
# -----------------------------
print("\nComparison of Model Accuracies:")
print(f"Random Forest Accuracy: {accuracy_rf}")
print(f"DNN Accuracy: {accuracy_dnn}")
print(f"Logistic Regression Accuracy: {accuracy_lr}")
print(f"XGBoost Accuracy: {accuracy_xgb}")

