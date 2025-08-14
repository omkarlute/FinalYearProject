
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
import streamlit as st
import plotly.express as px
import os
import logging
import tensorflow as tf
import time

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.get_logger().setLevel(logging.ERROR)

# Streamlit page configuration
st.set_page_config(page_title="Intrusion Detection Dashboard", layout="wide")

# Load dataset
@st.cache_data
def load_data():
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
    return train_data

train_data = load_data()

# Preprocessing
non_numeric_cols = train_data.select_dtypes(include=['object']).columns
train_data_encoded = pd.get_dummies(train_data, columns=non_numeric_cols, drop_first=True)
label_columns = [col for col in train_data_encoded.columns if col.startswith('label_')]
X = train_data_encoded.drop(columns=label_columns)
y = train_data_encoded[label_columns]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Sidebar for navigation
st.sidebar.title("Intrusion Detection Dashboard")
page = st.sidebar.radio("Select Model", ["Overview", "Random Forest", "DNN", "Logistic Regression", "XGBoost"])

# Function to display classification report as table
def display_classification_report(y_true, y_pred, model_name):
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.subheader(f"{model_name} Classification Report")
    st.table(report_df)

# Cache model training and predictions
@st.cache_resource
def train_rf_model():
    start_time = time.time()
    rf_model = MultiOutputClassifier(RandomForestClassifier(random_state=42, class_weight='balanced'))
    rf_model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    y_pred = rf_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred) * 100
    return rf_model, pd.DataFrame(y_pred, columns=y_test.columns), accuracy, training_time

@st.cache_resource
def train_dnn_model():
    def build_dnn_model(input_shape, output_shape):
        model = Sequential()
        model.add(Dense(32, activation='relu', input_shape=(input_shape,)))
        model.add(Dense(16, activation='relu'))
        model.add(Dense(output_shape, activation='sigmoid'))
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    start_time = time.time()
    model = build_dnn_model(X.shape[1], y.shape[1])
    model.fit(X_train_scaled, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=0)
    training_time = time.time() - start_time
    y_pred = (model.predict(X_test_scaled) > 0.5).astype(int)
    accuracy = accuracy_score(y_test, y_pred) * 100
    return model, pd.DataFrame(y_pred, columns=y_test.columns), accuracy, training_time

@st.cache_resource
def train_lr_model():
    start_time = time.time()
    lr_model = MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=500, solver='lbfgs'))
    lr_model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    y_pred = lr_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred) * 100
    return lr_model, pd.DataFrame(y_pred, columns=y_test.columns), accuracy, training_time

@st.cache_resource
def train_xgb_model():
    start_time = time.time()
    xgb_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', random_state=42)
    xgb_model.fit(X_train, y_train)
    training_time = time.time() - start_time
    y_pred = xgb_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    return xgb_model, pd.DataFrame(y_pred, columns=y_test.columns), accuracy, training_time

# Overview Page
if page == "Overview":
    st.title("Intrusion Detection System: Model Performance Overview")
    st.write("This dashboard compares the accuracy (%) and training time (seconds) of four machine learning models for intrusion detection using the NSL-KDD dataset.")
    
    # Train models and collect metrics
    models = {
        'Random Forest': train_rf_model(),
        'DNN': train_dnn_model(),
        'Logistic Regression': train_lr_model(),
        'XGBoost': train_xgb_model()
    }
    
    # Create metrics DataFrame
    metrics = []
    for model_name, (model, y_pred, accuracy, training_time) in models.items():
        metrics.append({'Model': model_name, 'Metric': 'Accuracy (%)', 'Value': accuracy})
        metrics.append({'Model': model_name, 'Metric': 'Training Time (s)', 'Value': training_time})
    metrics_df = pd.DataFrame(metrics)
    
    # Bar Plot for Accuracy and Training Time
    st.subheader("Model Comparison: Accuracy and Training Time")
    fig = px.bar(metrics_df, x='Model', y='Value', color='Metric', barmode='group',
                 title='Model Comparison: Accuracy (%) and Training Time (s)',
                 text='Value')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(yaxis_title="Value", xaxis_title="Model", height=500)
    st.plotly_chart(fig, use_container_width=True)

# Random Forest Page
elif page == "Random Forest":
    st.title("Random Forest Model Performance")
    rf_model, y_pred_rf, accuracy_rf, training_time_rf = train_rf_model()
    st.subheader("Model Metrics")
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy (%)', 'Training Time (s)'],
        'Value': [accuracy_rf, training_time_rf]
    })
    fig = px.bar(metrics_df, x='Metric', y='Value', title='Random Forest: Accuracy (%) and Training Time (s)',
                 text='Value', color='Metric')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(yaxis_title="Value", height=400)
    st.plotly_chart(fig, use_container_width=True)
    display_classification_report(y_test, y_pred_rf, "Random Forest")

# DNN Page
elif page == "DNN":
    st.title("Deep Neural Network Performance")
    dnn_model, y_pred_dnn, accuracy_dnn, training_time_dnn = train_dnn_model()
    st.subheader("Model Metrics")
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy (%)', 'Training Time (s)'],
        'Value': [accuracy_dnn, training_time_dnn]
    })
    fig = px.bar(metrics_df, x='Metric', y='Value', title='DNN: Accuracy (%) and Training Time (s)',
                 text='Value', color='Metric')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(yaxis_title="Value", height=400)
    st.plotly_chart(fig, use_container_width=True)
    display_classification_report(y_test, y_pred_dnn, "DNN")

# Logistic Regression Page
elif page == "Logistic Regression":
    st.title("Logistic Regression Performance")
    lr_model, y_pred_lr, accuracy_lr, training_time_lr = train_lr_model()
    st.subheader("Model Metrics")
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy (%)', 'Training Time (s)'],
        'Value': [accuracy_lr, training_time_lr]
    })
    fig = px.bar(metrics_df, x='Metric', y='Value', title='Logistic Regression: Accuracy (%) and Training Time (s)',
                 text='Value', color='Metric')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(yaxis_title="Value", height=400)
    st.plotly_chart(fig, use_container_width=True)
    display_classification_report(y_test, y_pred_lr, "Logistic Regression")

# XGBoost Page
elif page == "XGBoost":
    st.title("XGBoost Model Performance")
    xgb_model, y_pred_xgb, accuracy_xgb, training_time_xgb = train_xgb_model()
    st.subheader("Model Metrics")
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy (%)', 'Training Time (s)'],
        'Value': [accuracy_xgb, training_time_xgb]
    })
    fig = px.bar(metrics_df, x='Metric', y='Value', title='XGBoost: Accuracy (%) and Training Time (s)',
                 text='Value', color='Metric')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(yaxis_title="Value", height=400)
    st.plotly_chart(fig, use_container_width=True)
    display_classification_report(y_test, y_pred_xgb, "XGBoost")
    
    # Feature Importance Plot
    st.subheader("XGBoost Feature Importance")
    feature_importances = xgb_model.feature_importances_
    importance_df = pd.DataFrame({'Feature': X.columns[:10], 'Importance': feature_importances[:10]})
    fig = px.bar(importance_df, x='Importance', y='Feature', title='Top 10 Feature Importances (XGBoost)',
                 orientation='h', color='Importance')
    st.plotly_chart(fig, use_container_width=True)
