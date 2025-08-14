import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from keras.models import Sequential
from keras.layers import Dense
from keras import backend as K
import numpy as np

train_data = pd.read_csv('D:/Final Year Project/dataset/KDDTrain+.txt', header=None)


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


print("Final Missing values in Training Data:")
print(train_data.isnull().sum())


non_numeric_cols = train_data.select_dtypes(include=['object']).columns


train_data_encoded = pd.get_dummies(train_data, columns=non_numeric_cols, drop_first=True)


label_columns = [col for col in train_data_encoded.columns if col.startswith('label_')]
X = train_data_encoded.drop(columns=label_columns)
y = train_data_encoded[label_columns]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


X_train = X_train.values.astype(np.float32)
X_test = X_test.values.astype(np.float32)
y_train = y_train.values.astype(np.float32)
y_test = y_test.values.astype(np.float32)


rf_model = MultiOutputClassifier(RandomForestClassifier(random_state=42, class_weight='balanced'))


rf_model.fit(X_train, y_train)


y_pred_rf = rf_model.predict(X_test)


accuracy_rf = accuracy_score(y_test, y_pred_rf)
print("\nRandom Forest Overall Accuracy:", accuracy_rf)


print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf, zero_division=0))


print("\n--- Random Forest Classification Process ---")
for i, est in enumerate(rf_model.estimators_[:3]): 
    print(f"Tree {i+1}: {est}")

correct_predictions_rf = (y_test == y_pred_rf).all(axis=1).sum()
total_predictions_rf = y_test.shape[0]
calculated_accuracy_rf = correct_predictions_rf / total_predictions_rf
print(f"\nManual Calculation of RF Accuracy: {calculated_accuracy_rf:.4f}")


feature_importances = rf_model.estimators_[0].feature_importances_
print("\n--- Random Forest Feature Importances ---")
for feature, importance in zip(X.columns[:10], feature_importances[:10]):  
    print(f"Feature: {feature}, Importance: {importance:.4f}")


def build_dnn_model(input_shape, output_shape):
    model = Sequential()
    model.add(Dense(64, activation='relu', input_shape=(input_shape,)))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(output_shape, activation='sigmoid'))  # Multi-label classification
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


dnn_model = build_dnn_model(X.shape[1], y.shape[1])


dnn_model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=1)


y_pred_dnn = (dnn_model.predict(X_test) > 0.5).astype(int)  # Thresholding for multi-label


accuracy_dnn = accuracy_score(y_test, y_pred_dnn)
print("\nDNN Overall Accuracy:", accuracy_dnn)


print("\nDNN Classification Report:")
print(classification_report(y_test, y_pred_dnn, zero_division=0))


print("\n--- Deep Neural Network Model Summary ---")
dnn_model.summary()


example_input = X_test[:1] 
for layer in dnn_model.layers:
    func = K.function([dnn_model.input], [layer.output])
    layer_output = func([example_input])[0]
    print(f"\n--- Output of Layer {layer.name} ---\n{layer_output}")


correct_predictions_dnn = (y_test == y_pred_dnn).all(axis=1).sum()
total_predictions_dnn = y_test.shape[0]
calculated_accuracy_dnn = correct_predictions_dnn / total_predictions_dnn
print(f"\nManual Calculation of DNN Accuracy: {calculated_accuracy_dnn:.4f}")

# Train Logistic Regression model
lr_model = MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=10))
lr_model.fit(X_train, y_train)




# Predict with Logistic Regression model
y_pred_lr = lr_model.predict(X_test)

# Evaluate Logistic Regression model
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print("\nLogistic Regression Overall Accuracy:", accuracy_lr)

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))




print("\nComparison of Model Accuracies:")
print(f"Random Forest Accuracy: {accuracy_rf}")
print(f"DNN Accuracy: {accuracy_dnn}")




# Compare model performances
print("\nComparison of Model Accuracies:")
print(f"Random Forest Accuracy: {accuracy_rf}")
print(f"DNN Accuracy: {accuracy_dnn}")
print(f"Logistic Regression Accuracy: {accuracy_lr}")