import streamlit as st
import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from prophet import Prophet
from sklearn.cluster import KMeans
from sklearn.model_selection import GridSearchCV
from sklearn.svm import OneClassSVM
import plotly.express as px

warnings.filterwarnings('ignore')

st.title("Logistics Resilience Analytics")
st.write("Analyzing and predicting logistics performance and resilience.")

# --- Data Loading and Preprocessing ---
@st.cache_data # Cache the data loading and preprocessing
def load_data():
    data = pd.read_csv("logistics_shipments_dataset.csv")

    # Impute missing values in 'Delivery_Date' and create flag column
    data['Delivery_Date_Missing'] = data['Delivery_Date'].isnull().astype(int)
    data['Delivery_Date'] = data['Delivery_Date'].fillna('Missing')

    # Impute missing values in 'Cost' and create flag column
    data['Cost_Missing'] = data['Cost'].isnull().astype(int)
    median_cost = data['Cost'].median()
    data['Cost'] = data['Cost'].fillna(median_cost)

    # Create binary flag columns for identified outliers. For Weight_kg, using a simple threshold based on observation from describe()
    weight_threshold = 1000
    data['Weight_kg_Outlier'] = (data['Weight_kg'] > weight_threshold).astype(int)

    # Convert date columns
    data['Shipment_Date'] = pd.to_datetime(data['Shipment_Date'])
    data['Delivery_Date'] = pd.to_datetime(data['Delivery_Date'], errors='coerce')

    # Feature Engineering
    data['Shipment_Month'] = data['Shipment_Date'].dt.month
    data['Shipment_Day_of_Week'] = data['Shipment_Date'].dt.dayofweek
    data['Shipment_Route'] = data['Origin_Warehouse'] + ' to ' + data['Destination']
    data['Cost_per_kg'] = data['Cost'] / data['Weight_kg']
    data['Cost_per_kg'] = data['Cost_per_kg'].replace([np.inf, -np.inf], np.nan)
    mean_cost_per_kg = data['Cost_per_kg'].mean()
    data['Cost_per_kg'] = data['Cost_per_kg'].fillna(mean_cost_per_kg)

    # Define Resilience KPIs
    def define_delivery_performance(row):
        if row['Delivery_Date_Missing'] == 1:
            return 'Undelivered'
        elif row['Transit_Days'] <= 5:
            return 'On_Time'
        else:
            return 'Delayed'

    data['Delivery_Performance_KPI'] = data.apply(define_delivery_performance, axis=1)

    cost_percentiles = data['Cost_per_kg'].quantile([0.33, 0.66]).to_list()
    low_cost_threshold = cost_percentiles[0]
    high_cost_threshold = cost_percentiles[1]

    def define_cost_efficiency(row):
        if row['Cost_Missing'] == 1:
            return 'Cost_Unknown'
        elif row['Cost_per_kg'] <= low_cost_threshold:
            return 'Cost_Efficient'
        elif row['Cost_per_kg'] <= high_cost_threshold:
            return 'Average_Cost'
        else:
            return 'High_Cost'

    data['Cost_Efficiency_KPI'] = data.apply(define_cost_efficiency, axis=1)
    data['Weight_Outlier_KPI'] = data['Weight_kg_Outlier'].apply(lambda x: 'Outlier' if x == 1 else 'Normal')

    # Encode categorical KPIs to numeric for aggregation
    data['Delivery_Performance_Numeric'] = data['Delivery_Performance_KPI'].apply(lambda x: 1 if x == 'On_Time' else 0)
    data['Cost_Efficiency_Numeric'] = data['Cost_Efficiency_KPI'].apply(lambda x: 1 if x == 'Cost_Efficient' else 0)
    data['Weight_Outlier_Numeric'] = data['Weight_Outlier_KPI'].apply(lambda x: 1 if x == 'Normal' else 0)


    return data

data = load_data()

st.write("Data loaded and preprocessed successfully.")
st.dataframe(data.head())

# --- Data Filtering (Sidebar) ---
st.sidebar.header("Filter Data for Performance Analysis")

all_origin_warehouses = ['All'] + sorted(data['Origin_Warehouse'].unique().tolist())
selected_origin_warehouses = st.sidebar.multiselect(
    "Select Origin Warehouse(s)",
    all_origin_warehouses,
    default=['All']
)

all_carriers = ['All'] + sorted(data['Carrier'].unique().tolist())
selected_carriers = st.sidebar.multiselect(
    "Select Carrier(s)",
    all_carriers,
    default=['All']
)

# Filter the data based on sidebar selections
filtered_data = data.copy()
if 'All' not in selected_origin_warehouses:
    filtered_data = filtered_data[filtered_data['Origin_Warehouse'].isin(selected_origin_warehouses)]
if 'All' not in selected_carriers:
    filtered_data = filtered_data[filtered_data['Carrier'].isin(selected_carriers)]


# --- Regional and Carrier Performance Visualization ---
st.header("Regional and Carrier Performance")
st.write("Displaying performance metrics for the selected filters.")

# Group by 'Origin_Warehouse' and calculate the mean of the numeric KPI columns using filtered data
regional_kpis = filtered_data.groupby('Origin_Warehouse')[['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric']].mean().reset_index()

# Group by 'Carrier' and calculate the mean of the numeric KPI columns using filtered data
carrier_kpis = filtered_data.groupby('Carrier')[['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric']].mean().reset_index()

# Display a message if no data is available after filtering
if filtered_data.empty:
    st.warning("No data available for the selected filters.")
else:
    # Visualize the aggregated results using interactive plotly bar plots
    st.subheader("Regional KPI Performance")
    if not regional_kpis.empty:
        fig_regional_kpis = px.bar(regional_kpis, x='Origin_Warehouse', y=['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric'],
                                   title='Regional KPI Performance', labels={'Origin_Warehouse': 'Origin Warehouse', 'value': 'Mean KPI Score'})
        st.plotly_chart(fig_regional_kpis)
    else:
        st.info("No regional KPI data available for the selected filters.")


    st.subheader("Carrier KPI Performance")
    if not carrier_kpis.empty:
        fig_carrier_kpis = px.bar(carrier_kpis, x='Carrier', y=['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric'],
                                  title='Carrier KPI Performance', labels={'Carrier': 'Carrier', 'value': 'Mean KPI Score'})
        st.plotly_chart(fig_carrier_kpis)
    else:
        st.info("No carrier KPI data available for the selected filters.")

# --- Notes on other sections using full dataset ---
st.sidebar.markdown("---")
st.sidebar.markdown("**Note:** The following sections (Delay Prediction, Carrier Optimization, Anomaly Detection, Forecasting, Clustering) use the **full dataset** for model training and analysis, regardless of the filters applied above.")


# --- Layout Enhancements ---

# Use containers to group related sections
st.container()
st.header("Data Overview")
st.write("First few rows of the preprocessed data:")
st.dataframe(data.head())

st.container()
st.header("Logistics Performance and Resilience Analysis")

# Use columns for side-by-side elements
col1, col2 = st.columns(2)

with col1:
    st.subheader("Regional KPI Performance")
    # The plotly chart for regional KPIs is already defined and will be displayed here
    if not regional_kpis.empty:
        fig_regional_kpis = px.bar(regional_kpis, x='Origin_Warehouse', y=['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric'],
                                   title='Regional KPI Performance', labels={'Origin_Warehouse': 'Origin Warehouse', 'value': 'Mean KPI Score'})
        st.plotly_chart(fig_regional_kpis)
    else:
        st.info("No regional KPI data available for the selected filters.")

with col2:
    st.subheader("Carrier KPI Performance")
    # The plotly chart for carrier KPIs is already defined and will be displayed here
    if not carrier_kpis.empty:
        fig_carrier_kpis = px.bar(carrier_kpis, x='Carrier', y=['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric'],
                                  title='Carrier KPI Performance', labels={'Carrier': 'Carrier', 'value': 'Mean KPI Score'})
        st.plotly_chart(fig_carrier_kpis)
    else:
        st.info("No carrier KPI data available for the selected filters.")


st.container()
st.header("Predictive Analytics")

# Use expanders to hide less frequently used sections
with st.expander("Delay Prediction"):
    st.write("Predict if a shipment will be delayed based on its characteristics.")
    # Model Performance Comparison (Delay Prediction)
    st.subheader("Model Performance Comparison")
    st.dataframe(model_performance_results)

    # Input widgets for delay prediction (already defined)
    st.subheader("Predict Shipment Delay")
    origin_warehouse = st.selectbox("Origin Warehouse", data['Origin_Warehouse'].unique())
    destination = st.selectbox("Destination", data['Destination'].unique())
    carrier = st.selectbox("Carrier", data['Carrier'].unique())
    weight = st.number_input("Weight (kg)", min_value=0.1, value=10.0)
    shipment_date = st.date_input("Shipment Date")

    if st.button("Predict Delay"):
        # Prepare input features for prediction
        input_data = {
            'Weight_kg': weight,
            'Distance_miles': data[(data['Origin_Warehouse'] == origin_warehouse) & (data['Destination'] == destination)]['Distance_miles'].mean(),
            'Shipment_Month': shipment_date.month,
            'Shipment_Day_of_Week': shipment_date.weekday(),
        }

        # Add dummy variables for Origin_Warehouse and Carrier
        for col in delay_model_cols:
            if col.startswith('Origin_Warehouse_') and col.endswith(origin_warehouse):
                input_data[col] = 1
            elif col.startswith('Carrier_') and col.endswith(carrier):
                input_data[col] = 1
            elif col not in input_data:
                 input_data[col] = 0 # Initialize other dummy columns to 0


        input_df = pd.DataFrame([input_data])
        input_df = input_df.reindex(columns=delay_model_cols, fill_value=0) # Ensure all columns are present and in the same order

        # Make prediction
        prediction = delay_model.predict(input_df)
        prediction_proba = delay_model.predict_proba(input_df)[:, 1]

        if prediction[0] == 1:
            st.success(f"Predicted Status: On Time (Probability: {prediction_proba[0]:.2f})")
        else:
            st.error(f"Predicted Status: Delayed (Probability: {1 - prediction_proba[0]:.2f})")


with st.expander("Carrier Optimization"):
    st.write("Find the optimal carrier for a given shipment based on predicted cost and transit time.")
    # Input widgets for carrier optimization (already defined)
    st.subheader("Find Optimal Carrier")
    opt_origin_warehouse = st.selectbox("Origin Warehouse (Optimization)", data['Origin_Warehouse'].unique())
    opt_destination = st.selectbox("Destination (Optimization)", data['Destination'].unique())
    opt_weight = st.number_input("Weight (kg) (Optimization)", min_value=0.1, value=10.0, key='opt_weight')
    opt_shipment_date = st.date_input("Shipment Date (Optimization)", key='opt_date')

    # Get carrier shipment counts
    carrier_shipment_counts = data['Carrier'].value_counts().to_dict()

    # Define the predict_optimal_carrier function - Updated to include carrier dummy
    def predict_optimal_carrier_with_carrier(origin, destination, weight, shipment_month, shipment_day_of_week, carrier_shipment_counts, cost_model, transit_model, data, optimization_model_cols):
        carriers = data['Carrier'].unique()
        optimal_carrier = None
        min_score = float('inf')

        for carrier in carriers:
            feature_dict = dict.fromkeys(optimization_model_cols, 0)

            feature_dict['Weight_kg'] = weight
            mean_distance = data[(data['Origin_Warehouse'] == origin) & (data['Destination'] == destination)]['Distance_miles'].mean()
            if pd.isna(mean_distance):
                continue
            feature_dict['Distance_miles'] = mean_distance
            feature_dict['Shipment_Month'] = shipment_month
            feature_dict['Shipment_Day_of_Week'] = shipment_day_of_week

            origin_col = f'Origin_Warehouse_{origin}'
            if origin_col in feature_dict:
                feature_dict[origin_col] = 1

            destination_col = f'Destination_{destination}'
            if destination_col in feature_dict:
                feature_dict[destination_col] = 1

            # Include the carrier dummy variable for the current carrier
            carrier_col = f'Carrier_{carrier}'
            if carrier_col in feature_dict:
                 feature_dict[carrier_col] = 1


            input_features = pd.DataFrame([feature_dict])
            input_features = input_features.reindex(columns=optimization_model_cols, fill_value=0)

            predicted_cost = cost_model.predict(input_features)[0]
            predicted_transit = transit_model.predict(input_features)[0]

            carrier_count = carrier_shipment_counts.get(carrier, 0)
            count_penalty = 0
            if carrier_count < 50:
                 count_penalty = 100

            score = predicted_cost + predicted_transit + count_penalty

            if score < min_score:
                min_score = score
                optimal_carrier = carrier

        return optimal_carrier

    if st.button("Find Optimal Carrier"):
        optimal_carrier_result = predict_optimal_carrier_with_carrier(
            opt_origin_warehouse,
            opt_destination,
            opt_weight,
            opt_shipment_date.month,
            opt_shipment_date.weekday(),
            carrier_shipment_counts,
            cost_model,
            transit_model,
            data,
            optimization_model_cols
        )
        st.success(f"Optimal carrier for this shipment: {optimal_carrier_result}")

with st.expander("Anomaly Detection"):
    st.write("Check for unusual or anomalous shipments.")
    # Input widgets for anomaly detection (already defined)
    st.subheader("Check for Anomalies")
    anomaly_weight = st.number_input("Weight (kg) (Anomaly Check)", min_value=0.1, value=10.0, key='anomaly_weight')
    anomaly_cost = st.number_input("Cost (Anomaly Check)", min_value=0.1, value=100.0, key='anomaly_cost')
    anomaly_distance = st.number_input("Distance (miles) (Anomaly Check)", min_value=0.1, value=500.0, key='anomaly_distance')
    anomaly_transit_days = st.number_input("Transit Days (Anomaly Check)", min_value=1, value=3, key='anomaly_transit_days')

    if st.button("Check for Anomaly"):
        # Prepare input features for anomaly detection (Keep existing preparation)
        input_anomaly_data = {
            'Weight_kg': anomaly_weight,
            'Cost': anomaly_cost,
            'Distance_miles': anomaly_distance,
            'Transit_Days': anomaly_transit_days
        }
        input_anomaly_df = pd.DataFrame([input_anomaly_data])

        # Autoencoder prediction (Keep existing prediction)
        reconstruction_error = np.mean(np.power(input_anomaly_df - autoencoder_model.predict(input_anomaly_df), 2), axis=1)[0]
        training_reconstructions = autoencoder_model.predict(data[anomaly_features])
        training_mse = np.mean(np.power(data[anomaly_features] - training_reconstructions, 2), axis=1)
        threshold_autoencoder = np.percentile(training_mse, 95)

        # Isolation Forest prediction (Keep existing prediction)
        anomaly_score_iso = -iso_forest_model.decision_function(input_anomaly_df)[0]
        training_anomaly_scores_iso = -iso_forest_model.decision_function(data[anomaly_features])
        threshold_iso_forest = np.percentile(training_anomaly_scores_iso, 95)

        # One-Class SVM prediction
        anomaly_score_oc_svm = -oc_svm_model.decision_function(input_anomaly_df)[0]
        # Determine threshold for One-Class SVM
        training_anomaly_scores_oc_svm = -oc_svm_model.decision_function(data[anomaly_features])
        threshold_oc_svm = np.percentile(training_anomaly_scores_oc_svm, 95) # Using 95th percentile as threshold

        st.subheader("Anomaly Check Results:")
        st.write(f"Autoencoder Reconstruction Error: {reconstruction_error:.4f} (Threshold: {threshold_autoencoder:.4f})")
        if reconstruction_error > threshold_autoencoder:
            st.warning("Autoencoder suggests this is an anomaly.")
        else:
            st.info("Autoencoder suggests this is normal.")

        st.write(f"Isolation Forest Anomaly Score: {anomaly_score_iso:.4f} (Threshold: {threshold_iso_forest:.4f})")
        if anomaly_score_iso > threshold_iso_forest:
            st.warning("Isolation Forest suggests this is an anomaly.")
        else:
            st.info("Isolation Forest suggests this is normal.")

        # Display One-Class SVM results
        st.write(f"One-Class SVM Anomaly Score: {anomaly_score_oc_svm:.4f} (Threshold: {threshold_oc_svm:.4f})")
        if anomaly_score_oc_svm > threshold_oc_svm:
            st.warning("One-Class SVM suggests this is an anomaly.")
        else:
            st.info("One-Class SVM suggests this is normal.")

    # Brief explanation of One-Class SVM
    st.markdown("""
    **One-Class SVM Explanation:**
    One-Class SVM is an unsupervised algorithm that learns a decision boundary around the 'normal' data points.
    It classifies new data points as either belonging to the normal region or as outliers.
    A higher anomaly score indicates a higher likelihood of being an outlier.
    """)

with st.expander("Shipping Cost Forecasting"):
    st.write("Forecast future shipping costs.")
    # Forecast plots (already defined)
    st.subheader("Overall Daily Cost Forecast")
    fig_overall = prophet_model.plot(cost_forecast)
    st.pyplot(fig_overall)

    st.subheader("Forecast Components")
    fig_components = prophet_model.plot_components(cost_forecast)
    st.pyplot(fig_components)


with st.expander("Clustering"):
    st.write("Cluster routes based on resilience KPIs.")
    # Cluster analysis results (already defined)
    st.subheader("Cluster Analysis (Mean KPI Values)")
    st.dataframe(cluster_analysis)

    # Clustering visualization (already defined)
    st.subheader("Clustering Results Visualization")
    fig_cluster = px.scatter(data_with_clusters, x='Delivery_Performance_Numeric', y='Cost_Efficiency_Numeric',
                             color='Resilience_Cluster', title='Clustering Results - Delivery Performance vs Cost Efficiency',
                             labels={'Delivery_Performance_Numeric': 'Delivery Performance (On-Time Rate)', 'Cost_Efficiency_Numeric': 'Cost Efficiency (Cost Efficient Rate)'},
                             hover_data=['Origin_Warehouse', 'Destination'])
    st.plotly_chart(fig_cluster)
