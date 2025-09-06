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

warnings.filterwarnings('ignore')
# Set page configuration and theme
st.set_page_config(
    page_title="Logistics Resilience Analytics",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #0066cc;
        color: white;
        border-radius: 5px;
        padding: 0.5rem;
        margin: 1rem 0;
    }
    .stSelectbox {
        margin: 1rem 0;
    }
    .section-divider {
        margin: 2rem 0;
        border-bottom: 2px solid #f0f2f6;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background-color: #f8f9fa;
        border-radius: 5px;
        margin-bottom: 2rem;
    }
    h2 {
        color: #2c3e50;
        padding: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 2rem 0 1rem 0;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .success {
        background-color: #d4edda;
        color: #155724;
    }
    .warning {
        background-color: #fff3cd;
        color: #856404;
    }
    .error {
        background-color: #f8d7da;
        color: #721c24;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    /* Make Streamlit's .stMarkdown h1, h2, h3 titles black inside white containers */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #000 !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- Data Loading and Preprocessing ---
@st.cache_data
def load_data():
    try:
        data = pd.read_csv("logistics_shipments_dataset.csv")
    except FileNotFoundError:
        st.error("Data file 'logistics_shipments_dataset.csv' not found. Please make sure it exists in the app directory.")
        st.stop()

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

# --- Model Training (global, not UI) ---
@st.cache_resource
def train_delay_model(data):
    data_filtered = data[data['Delivery_Performance_KPI'].isin(['On_Time', 'Delayed'])].copy()
    data_filtered['Delivery_Performance_KPI'] = data_filtered['Delivery_Performance_KPI'].apply(lambda x: 1 if x == 'On_Time' else 0)
    y = data_filtered['Delivery_Performance_KPI']
    features = ['Weight_kg', 'Distance_miles', 'Shipment_Month', 'Shipment_Day_of_Week', 'Origin_Warehouse', 'Carrier']
    X = pd.get_dummies(data_filtered[features], columns=['Origin_Warehouse', 'Carrier'], drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model, X_train.columns # Return model and training columns for consistent input

delay_model, delay_model_cols = train_delay_model(data.copy())

@st.cache_resource
def train_optimization_models(data):
    data_filtered_pred = data[(data['Cost_Missing'] == 0) & (data['Delivery_Performance_KPI'] == 'On_Time')].copy()
    y_cost = data_filtered_pred['Cost']
    y_transit = data_filtered_pred['Transit_Days']
    features_pred = ['Weight_kg', 'Distance_miles', 'Shipment_Month', 'Shipment_Day_of_Week', 'Origin_Warehouse', 'Destination']
    X_pred = data_filtered_pred[features_pred]
    X_pred = pd.get_dummies(X_pred, columns=['Origin_Warehouse', 'Destination'], drop_first=True)
    X_train_pred, _, y_cost_train, _ = train_test_split(X_pred, y_cost, test_size=0.2, random_state=42)
    _, _, y_transit_train, _ = train_test_split(X_pred, y_transit, test_size=0.2, random_state=42) # Use same X splits

    cost_model = LinearRegression()
    cost_model.fit(X_train_pred, y_cost_train)

    transit_model = LinearRegression()
    transit_model.fit(X_train_pred, y_transit_train)

    return cost_model, transit_model, X_train_pred.columns # Return models and training columns

cost_model, transit_model, optimization_model_cols = train_optimization_models(data.copy())

@st.cache_resource
def train_anomaly_models(data):
    features_anomaly = ['Weight_kg', 'Cost', 'Distance_miles', 'Transit_Days']
    X_anomaly = data[features_anomaly]

    # Autoencoder
    input_dim = X_anomaly.shape[1]
    encoding_dim = int(input_dim / 2)
    input_layer = Input(shape=(input_dim,))
    encoder = Dense(encoding_dim, activation="relu")(input_layer)
    decoder = Dense(input_dim, activation='linear')(encoder)
    autoencoder = Model(inputs=input_layer, outputs=decoder)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(X_anomaly, X_anomaly, epochs=50, batch_size=32, shuffle=True, verbose=0)

    # Isolation Forest
    iso_forest = IsolationForest(n_estimators=100, contamination='auto', random_state=42)
    iso_forest.fit(X_anomaly)

    return autoencoder, iso_forest, features_anomaly

autoencoder_model, iso_forest_model, anomaly_features = train_anomaly_models(data.copy())

@st.cache_resource
def train_and_forecast_cost(data):
    daily_cost_overall = data.groupby('Shipment_Date')['Cost'].mean().reset_index()
    prophet_data_overall = daily_cost_overall.rename(columns={'Shipment_Date': 'ds', 'Cost': 'y'})
    model_overall = Prophet()
    model_overall.fit(prophet_data_overall)
    future_overall = model_overall.make_future_dataframe(periods=30) # Forecast 30 days
    forecast_overall = model_overall.predict(future_overall)
    return model_overall, forecast_overall

prophet_model, cost_forecast = train_and_forecast_cost(data.copy())

@st.cache_resource
def perform_clustering(data):
    kpi_columns = ['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric']
    X_kpis = data[kpi_columns]

    # Use the optimal k found in the notebook (k=3)
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    kmeans.fit(X_kpis)

    data_with_clusters = data.copy()
    data_with_clusters['Resilience_Cluster'] = kmeans.labels_

    # Analyze the characteristics of each cluster
    cluster_analysis = data_with_clusters.groupby('Resilience_Cluster')[kpi_columns].mean()

    return data_with_clusters, cluster_analysis, optimal_k

data_with_clusters, cluster_analysis, optimal_k = perform_clustering(data.copy())

# --- UI: Tabs for Navigation ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview", 
    "Delay Prediction", 
    "Carrier Optimization",
    "Anomaly Detection",
    "Cost Forecasting",
    "Clustering Analysis"
])

# --- Overview Page ---
with tab1:
    # Visually enhanced header section for the page
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #e3f0ff 0%, #f8f9fa 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/delivery.png" style="width:48px;height:48px;flex-shrink:0;" alt="Logistics Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Supply Chain Overview</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Explore regional and carrier performance, and visualize key logistics KPIs across the US.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Regional KPI Performance")
        regional_kpis = data.groupby('Origin_Warehouse')[['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric']].mean()
        fig_regional_kpis, ax_regional_kpis = plt.subplots(figsize=(10, 6))
        regional_kpis.plot(kind='bar', ax=ax_regional_kpis)
        plt.xticks(rotation=45)
        st.pyplot(fig_regional_kpis)
    with col2:
        st.subheader("Carrier KPI Performance")
        carrier_kpis = data.groupby('Carrier')[['Delivery_Performance_Numeric', 'Cost_Efficiency_Numeric', 'Weight_Outlier_Numeric']].mean()
        fig_carrier_kpis, ax_carrier_kpis = plt.subplots(figsize=(10, 6))
        carrier_kpis.plot(kind='bar', ax=ax_carrier_kpis)
        plt.xticks(rotation=45)
        st.pyplot(fig_carrier_kpis)

    # --- Warehouse Geo Visualization ---
    st.subheader("Warehouse Regional KPI Map")

    warehouse_coordinates = {
        'Warehouse_MIA': (25.7617, -80.1918),
        'Warehouse_LA': (34.0522, -118.2437),
        'Warehouse_BOS': (42.3601, -71.0589),
        'Warehouse_SF': (37.7749, -122.4194),
        'Warehouse_ATL': (33.7490, -84.3880),
        'Warehouse_HOU': (29.7604, -95.3698),
        'Warehouse_SEA': (47.6062, -122.3321),
        'Warehouse_CHI': (41.8781, -87.6298),
        'Warehouse_DEN': (39.7392, -104.9903),
        'Warehouse_NYC': (40.7128, -74.0060)
    }

    warehouse_coords_df = pd.DataFrame.from_dict(warehouse_coordinates, orient='index').reset_index()
    warehouse_coords_df.columns = ['Origin_Warehouse', 'Latitude', 'Longitude']
    regional_kpis_reset = regional_kpis.reset_index()
    regional_kpis_geo = pd.merge(regional_kpis_reset, warehouse_coords_df, on='Origin_Warehouse')

    center_coords = [39.8283, -98.5795]
    m_viz = folium.Map(location=center_coords, zoom_start=4)

    def get_color(performance):
        if performance >= 0.8:
            return 'green'
        elif performance >= 0.7:
            return 'orange'
        else:
            return 'red'

    for index, row in regional_kpis_geo.iterrows():
        popup_text = f"<b>{row['Origin_Warehouse']}</b><br>" \
                     f"Delivery Performance: {row['Delivery_Performance_Numeric']:.2f}<br>" \
                     f"Cost Efficiency: {row['Cost_Efficiency_Numeric']:.2f}<br>" \
                     f"Weight Outlier Handling: {row['Weight_Outlier_Numeric']:.2f}"
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=8,
            color=get_color(row['Delivery_Performance_Numeric']),
            fill=True,
            fill_color=get_color(row['Delivery_Performance_Numeric']),
            fill_opacity=0.7,
            popup=folium.Popup(popup_text, max_width=300)
        ).add_to(m_viz)

    # Display the map as HTML in Streamlit
    map_html = m_viz._repr_html_()
    st.components.v1.html(map_html, height=500)

# --- Delay Prediction Page ---
with tab2:
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #f8fafc 0%, #e3f0ff 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/stopwatch.png" style="width:48px;height:48px;flex-shrink:0;" alt="Delay Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Delay Prediction</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Predict the likelihood of shipment delays based on your input parameters.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Use a form with a horizontal container for perfect alignment
    with st.form("delay_prediction_form", clear_on_submit=False):
        # Use CSS grid for perfect alignment
        st.markdown("""
            <style>
            .custom-grid {
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 1rem;
                margin-bottom: 0.5rem;
            }
            .custom-grid > div {
                display: flex;
                flex-direction: column;
                justify-content: flex-end;
            }
            </style>
            <div class="custom-grid">
                <div id="delay_origin"></div>
                <div id="delay_destination"></div>
                <div id="delay_carrier"></div>
                <div id="delay_weight"></div>
                <div id="delay_shipment_date"></div>
            </div>
        """, unsafe_allow_html=True)
        # Render widgets in the right order using empty() and move them into the grid by id
        widgets = [
            st.selectbox("Origin Warehouse", data['Origin_Warehouse'].unique(), key="delay_origin"),
            st.selectbox("Destination", data['Destination'].unique(), key="delay_destination"),
            st.selectbox("Carrier", data['Carrier'].unique(), key="delay_carrier"),
            st.number_input("Weight (kg)", min_value=0.1, value=10.0, key="delay_weight"),
            st.date_input("Shipment Date", key="delay_shipment_date"),
        ]
        # Move widgets into the grid using JS (Streamlit limitation workaround)
        st.markdown("""
            <script>
            const ids = [
                "delay_origin",
                "delay_destination",
                "delay_carrier",
                "delay_weight",
                "delay_shipment_date"
            ];
            setTimeout(() => {
                ids.forEach(id => {
                    const label = document.querySelector('label[for="' + id + '"]');
                    const parent = label ? label.parentElement : null;
                    const gridCell = document.getElementById(id);
                    if (parent && gridCell) {
                        gridCell.appendChild(parent);
                    }
                });
            }, 100);
            </script>
        """, unsafe_allow_html=True)
        submitted = st.form_submit_button("Predict Delay")
        if submitted:
            input_data = {
                'Weight_kg': widgets[3],
                'Distance_miles': data[(data['Origin_Warehouse'] == widgets[0]) & (data['Destination'] == widgets[1])]['Distance_miles'].mean(),
                'Shipment_Month': widgets[4].month,
                'Shipment_Day_of_Week': widgets[4].weekday(),
            }
            for col in delay_model_cols:
                if col.startswith('Origin_Warehouse_') and col.endswith(widgets[0]):
                    input_data[col] = 1
                elif col.startswith('Carrier_') and col.endswith(widgets[2]):
                    input_data[col] = 1
                elif col not in input_data:
                    input_data[col] = 0
            input_df = pd.DataFrame([input_data])
            input_df = input_df.reindex(columns=delay_model_cols, fill_value=0)
            prediction = delay_model.predict(input_df)
            prediction_proba = delay_model.predict_proba(input_df)[:, 1]
            if prediction[0] == 1:
                st.success(f"Predicted Status: On Time (Probability: {prediction_proba[0]:.2f})")
            else:
                st.error(f"Predicted Status: Delayed (Probability: {1 - prediction_proba[0]:.2f})")

# --- Carrier Optimization Page ---
with tab3:
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #e3f0ff 0%, #f8fafc 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/shipped.png" style="width:48px;height:48px;flex-shrink:0;" alt="Optimization Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Carrier Optimization</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Find the optimal carrier for your shipment based on cost and transit time.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.form("carrier_optimization_form", clear_on_submit=False):
        st.markdown("""
            <style>
            .custom-grid {
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 1rem;
                margin-bottom: 0.5rem;
            }
            .custom-grid > div {
                display: flex;
                flex-direction: column;
                justify-content: flex-end;
            }
            </style>
            <div class="custom-grid">
                <div id="opt_origin"></div>
                <div id="opt_dest"></div>
                <div id="opt_weight"></div>
                <div id="opt_date"></div>
                <div></div>
            </div>
        """, unsafe_allow_html=True)
        widgets = [
            st.selectbox("Origin Warehouse", data['Origin_Warehouse'].unique(), key='opt_origin'),
            st.selectbox("Destination", data['Destination'].unique(), key='opt_dest'),
            st.number_input("Weight (kg)", min_value=0.1, value=10.0, key='opt_weight'),
            st.date_input("Shipment Date", key='opt_date'),
        ]
        st.markdown("""
            <script>
            const ids = [
                "opt_origin",
                "opt_dest",
                "opt_weight",
                "opt_date"
            ];
            setTimeout(() => {
                ids.forEach(id => {
                    const label = document.querySelector('label[for="' + id + '"]');
                    const parent = label ? label.parentElement : null;
                    const gridCell = document.getElementById(id);
                    if (parent && gridCell) {
                        gridCell.appendChild(parent);
                    }
                });
            }, 100);
            </script>
        """, unsafe_allow_html=True)
        submitted = st.form_submit_button("Find Optimal Carrier")
        carrier_shipment_counts = data['Carrier'].value_counts().to_dict()
        def predict_optimal_carrier(origin, destination, weight, shipment_month, shipment_day_of_week, carrier_shipment_counts, cost_model, transit_model, data, optimization_model_cols):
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
                input_features = pd.DataFrame([feature_dict])
                input_features = input_features.reindex(columns=optimization_model_cols, fill_value=0)
                predicted_cost = cost_model.predict(input_features)[0]
                predicted_transit = transit_model.predict(input_features)[0]
                carrier_count = carrier_shipment_counts.get(carrier, 0)
                count_penalty = 100 if carrier_count < 50 else 0
                score = predicted_cost + predicted_transit + count_penalty
                if score < min_score:
                    min_score = score
                    optimal_carrier = carrier
            return optimal_carrier
        if submitted:
            optimal_carrier_result = predict_optimal_carrier(
                widgets[0],
                widgets[1],
                widgets[2],
                widgets[3].month,
                widgets[3].weekday(),
                carrier_shipment_counts,
                cost_model,
                transit_model,
                data,
                optimization_model_cols
            )
            st.success(f"Optimal carrier for this shipment: {optimal_carrier_result}")

# --- Anomaly Detection Page ---
with tab4:
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #f8fafc 0%, #e3f0ff 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/error.png" style="width:48px;height:48px;flex-shrink:0;" alt="Anomaly Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Anomaly Detection</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Check for unusual or outlier shipments using advanced anomaly detection.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        anomaly_weight = st.number_input("Weight (kg)", min_value=0.1, value=10.0, key='anomaly_weight')
        anomaly_cost = st.number_input("Cost", min_value=0.1, value=100.0, key='anomaly_cost')
    with col2:
        anomaly_distance = st.number_input("Distance (miles)", min_value=0.1, value=500.0, key='anomaly_distance')
        anomaly_transit_days = st.number_input("Transit Days", min_value=1, value=3, key='anomaly_transit_days')
    if st.button("Check for Anomaly"):
        input_anomaly_data = {
            'Weight_kg': anomaly_weight,
            'Cost': anomaly_cost,
            'Distance_miles': anomaly_distance,
            'Transit_Days': anomaly_transit_days
        }
        input_anomaly_df = pd.DataFrame([input_anomaly_data])
        reconstruction_error = np.mean(np.power(input_anomaly_df - autoencoder_model.predict(input_anomaly_df), 2), axis=1)[0]
        training_reconstructions = autoencoder_model.predict(data[anomaly_features])
        training_mse = np.mean(np.power(data[anomaly_features] - training_reconstructions, 2), axis=1)
        threshold_autoencoder = np.percentile(training_mse, 95)
        anomaly_score_iso = -iso_forest_model.decision_function(input_anomaly_df)[0]
        training_anomaly_scores_iso = -iso_forest_model.decision_function(data[anomaly_features])
        threshold_iso_forest = np.percentile(training_anomaly_scores_iso, 95)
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

# --- Cost Forecasting Page ---
with tab5:
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #e3f0ff 0%, #f8fafc 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/graph.png" style="width:48px;height:48px;flex-shrink:0;" alt="Forecast Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Cost Forecasting</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Visualize and forecast shipping costs using advanced time series models.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Overall Daily Cost Forecast")
        fig_overall = prophet_model.plot(cost_forecast)
        st.pyplot(fig_overall)
    with col2:
        st.subheader("Forecast Components")
        fig_components = prophet_model.plot_components(cost_forecast)
        st.pyplot(fig_components)
    st.subheader("Forecast Metrics")
    forecast_df = pd.DataFrame({
        'Date': cost_forecast['ds'].dt.date,
        'Predicted Cost': cost_forecast['yhat'].round(2),
        'Lower Bound': cost_forecast['yhat_lower'].round(2),
        'Upper Bound': cost_forecast['yhat_upper'].round(2)
    }).tail(30)
    st.dataframe(forecast_df)

# --- Clustering Analysis Page ---
with tab6:
    st.markdown("""
        <div style='
            background: linear-gradient(90deg, #f8fafc 0%, #e3f0ff 100%);
            border-radius: 10px;
            padding: 1.2rem 1rem 1rem 1rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(44,62,80,0.07);
            display: flex;
            align-items: center;
            gap: 1rem;
        '>
            <img src="https://img.icons8.com/color/64/000000/graph-report.png" style="width:48px;height:48px;flex-shrink:0;" alt="Cluster Icon"/>
            <div>
                <h1 style='color: #111; margin-bottom: 0.3rem; font-size: 1.4rem;'>Clustering Analysis</h1>
                <p style='color: #333; font-size: 1rem; margin: 0;'>
                    Analyze and visualize clusters of shipments based on resilience KPIs.
                </p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cluster Analysis")
        st.dataframe(cluster_analysis)
    with col2:
        st.subheader("Clustering Visualization")
        fig_cluster, ax_cluster = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x='Delivery_Performance_Numeric', y='Cost_Efficiency_Numeric', 
                        hue='Resilience_Cluster', data=data_with_clusters, 
                        palette='viridis', alpha=0.7, ax=ax_cluster)
        plt.title('Clustering Results')
        st.pyplot(fig_cluster)

# Add a custom sidebar theme
st.markdown("""
    <style>
    [data-testid="stSidebar"][aria-expanded="true"] > div:first-child {
        background-color: #2c3e50;
    }
    [data-testid="stSidebar"][aria-expanded="false"] > div:first-child {
        background-color: #2c3e50;
        margin-left: -400px;
    }
    </style>
""", unsafe_allow_html=True)

# Create a more visually appealing header
st.markdown("""
    <div style='text-align: center; padding: 2rem;'>
        <h1 style='color: #2c3e50; font-size: 3rem; margin-bottom: 1rem;'>🚛 Supply Chain Analytics</h1>
        <p style='color: #7f8c8d; font-size: 1.2rem;'>Comprehensive analytics and insights for your supply chain operations</p>
    </div>
""", unsafe_allow_html=True)