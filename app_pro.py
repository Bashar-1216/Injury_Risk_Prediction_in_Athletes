

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys

def create_engineered_features(X):
    """
    Feature engineering function used during model training.
    Must match the exact definition used when the model was saved.
    """
    X = X.copy()
    
    # 1. Training Load = Duration × Intensity
    X['Training_Load'] = X['training_duration'] * X['workload_intensity']
    
    # 2. Fatigue/Recovery Ratio
    X['Fatigue_Recovery_Ratio'] = X['fatigue_index'] / (X['rest_period'] + 1)
    
    # 3. Cardiovascular Stress
    X['Cardiovascular_Stress'] = X['heart_rate'] * X['workload_intensity'] / (X['spo2'] + 1)
    
    # 4. Physical Fitness Index
    X['Physical_Fitness_Index'] = X['spo2'] / (X['heart_rate'] + 1)
    
    # 5. Injury History Risk (weighted)
    X['Injury_History_Risk'] = X['previous_injury_history'] * 1.5
    
    # 6. Total Stress Score
    X['Total_Stress_Score'] = X['Training_Load'] + X['Fatigue_Recovery_Ratio'] + X['Cardiovascular_Stress']
    
    return X

# Page configuration
st.set_page_config(
    page_title="Player 360° View - Sports Injury Prediction",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: #f5f7fa;
    }
    
    /* Player Header */
    .player-header {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        padding: 30px;
        border-radius: 10px;
        color: white;
        margin-bottom: 30px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .player-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    
    .player-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 5px;
    }
    
    /* Navigation Tabs */
    .nav-tabs {
        display: flex;
        gap: 20px;
        margin-top: 20px;
        border-bottom: 2px solid rgba(255,255,255,0.2);
        padding-bottom: 10px;
    }
    
    .nav-tab {
        color: rgba(255,255,255,0.7);
        padding: 10px 20px;
        cursor: pointer;
        border-bottom: 3px solid transparent;
    }
    
    .nav-tab.active {
        color: white;
        border-bottom: 3px solid #3498db;
        font-weight: 600;
    }
    
    /* Cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 25px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 15px 0;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    }
    
    .card-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 15px;
    }
    
    /* Risk Status Cards */
    .risk-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    .risk-low { background: #d4edda; color: #155724; }
    .risk-medium { background: #fff3cd; color: #856404; }
    .risk-high { background: #f8d7da; color: #721c24; }
    
    /* Recommendations */
    .recommendation-item {
        background: #e8f4f8;
        border-left: 4px solid #3498db;
        padding: 12px 16px;
        margin: 8px 0;
        border-radius: 4px;
    }
    
    /* Sidebar styling - Clean and Simple */
    [data-testid="stSidebar"] {
        background: #2c3e50;
    }
    
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stSlider div[data-testid="stMarkdownContainer"] p {
        color: white !important;
    }

    /* Fix slider value color */
    [data-testid="stSidebar"] [data-testid="stThumbValue"],
    [data-testid="stSidebar"] .stSlider div {
         color: white !important;
    }
</style>
""", unsafe_allow_html=True)


class InjuryPredictor:
    def __init__(self, model_path='models/best_injury_risk_model.pkl'):
        
        try:
            self.model = joblib.load(model_path)
        except FileNotFoundError:
            st.error(f"Model file not found at {model_path}. Please check path.")
            self.model = None

    def predict_injury_risk(self, data):
        if self.model is None:
            return {'probability': 0, 'risk_level': "Error", 'recommendations': []}

        
        df_in = pd.DataFrame([data])
        
        # Predict Probability (Class 1: Injury)
        prob = self.model.predict_proba(df_in)[0][1] * 100
        
        # Determine Risk Level
        if prob < 40:
            risk_level = "Low"
        elif prob < 75:
            risk_level = "Medium"
        else:
            risk_level = "High"
            
        # Generate Recommendations
        recommendations = self._generate_recommendations(data, prob)
        
        return {
            'probability': round(prob, 2),
            'risk_level': risk_level,
            'recommendations': recommendations
        }
    
    def _generate_recommendations(self, data, prob):
        recs = []
        if prob > 40:
            if data.get('previous_injury_history', 0) > 0:
                recs.append("Consult physiotherapy due to recurrence risk.")
            if data.get('workload_intensity', 0) > 7:
                recs.append("Reduce training load immediately. High intensity detected.")
            if data.get('fatigue_index', 0) > 70:
                recs.append("Prioritize sleep and recovery sessions.")
            if data.get('impact_force', 0) > 1000:
                recs.append("Check footwear or surface. High impact force detected.")
        
        if not recs:
            recs.append("Maintain current training regime. Risk is acceptable.")
            
        return recs
    
    def get_feature_importance(self, top_n=5):
        """
        Extract feature importance from the trained Random Forest model.
        Returns top N features with their importance scores.
        """
        if self.model is None:
            return None
        
        try:
            # Get the classifier from the pipeline (last step)
            classifier = self.model.named_steps.get('classifier') or self.model.steps[-1][1]
            
            # Get feature names from the preprocessor
            preprocessor = self.model.named_steps.get('preprocessing')
            
            # Try to get feature names
            if hasattr(preprocessor, 'get_feature_names_out'):
                feature_names = list(preprocessor.get_feature_names_out())
            else:
                feature_names = [
                    'Injury_History_Risk', 'previous_injury_history', 
                    'Fatigue_Recovery_Ratio', 'Training_Load', 'jump_height',
                    'heart_rate', 'bp_systolic', 'bp_diastolic', 'spo2',
                    'respiratory_rate', 'fatigue_index', 'training_duration',
                    'workload_intensity', 'rest_period', 'speed', 'step_count',
                    'cadence', 'impact_force', 'ambient_temp', 'humidity',
                    'emg_amplitude', 'skin_temp', 'gsr', 'acceleration',
                    'angular_velocity', 'body_orientation', 'ground_reaction_force',
                    'range_of_motion', 'gait_symmetry', 'altitude', 'heat_index',
                    'repetition_count', 'acc_rms', 'Cardiovascular_Stress',
                    'Physical_Fitness_Index', 'Total_Stress_Score'
                ]
            
            if hasattr(classifier, 'feature_importances_'):
                # Random Forest / Gradient Boosting
                importances = classifier.feature_importances_
            elif hasattr(classifier, 'coef_'):
                # Logistic Regression - use absolute coefficients
                importances = np.abs(classifier.coef_[0])
            else:
                return None
            
            # Match lengths
            n_features = min(len(feature_names), len(importances))
            feature_names = feature_names[:n_features]
            importances = importances[:n_features]
            
            # Create DataFrame and sort
            import_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return import_df.head(top_n)
        except Exception as e:
            st.warning(f"Could not extract feature importance: {e}")
            return None

@st.cache_resource(ttl=3600)  
def load_predictor():
    st.cache_resource.clear()  
    return InjuryPredictor()


st.markdown("""
<div class="player-header">
    <h1 class="player-title">⚽ Player 360° View</h1>
    <p class="player-subtitle">AI-Powered Injury Risk Assessment & Prevention System</p>
    <div class="nav-tabs">
        <div class="nav-tab active">Players</div>
    </div>
</div>
""", unsafe_allow_html=True)


st.sidebar.markdown("## ⚙️ Athlete Information")
st.sidebar.markdown("---")

# Physiological Metrics
st.sidebar.markdown("### 💓 Physiological")
heart_rate = st.sidebar.slider("Heart Rate (bpm)", 40, 150, 75)
bp_systolic = st.sidebar.slider("Systolic BP", 80, 180, 120)
bp_diastolic = st.sidebar.slider("Diastolic BP", 50, 120, 80)
spo2 = st.sidebar.slider("SpO2 (%)", 85, 100, 98)
respiratory_rate = st.sidebar.slider("Respiratory Rate", 8, 25, 15)
fatigue_index = st.sidebar.slider("Fatigue Index (0-100)", 0, 100, 45)

# Training & Workload
st.sidebar.markdown("### 🏋️ Training")
training_duration = st.sidebar.slider("Duration (min)", 10, 200, 90)
workload_intensity = st.sidebar.slider("Intensity (0-10)", 0.0, 10.0, 5.0, 0.1)
rest_period = st.sidebar.slider("Rest Period (days)", 0, 14, 2)
previous_injury_history = st.sidebar.number_input("Previous Injuries", 0, 10, 0)

# Biomechanical
st.sidebar.markdown("### 🏃 Biomechanical")
speed = st.sidebar.slider("Speed (m/s)", 0.0, 15.0, 5.0, 0.1)
step_count = st.sidebar.slider("Step Count", 50, 200, 100)
cadence = st.sidebar.slider("Cadence (steps/min)", 50, 120, 80)
impact_force = st.sidebar.slider("Impact Force (N)", 0, 2000, 300)

# Environmental
st.sidebar.markdown("### 🌡️ Environment")
ambient_temp = st.sidebar.slider("Temperature (°C)", 0, 45, 20)
humidity = st.sidebar.slider("Humidity (%)", 10, 100, 50)

default_features = {
    'emg_amplitude': 0.5, 'skin_temp': 33.0, 'gsr': 0.3,
    'acceleration': 0.5, 'angular_velocity': 0.2, 'body_orientation': 45,
    'ground_reaction_force': 500, 'jump_height': 0.5, 'range_of_motion': 90,
    'gait_symmetry': 0.9, 'altitude': 500,
    'heat_index': 25, 'repetition_count': 30, 'acc_rms': 1.0
}

# Compile athlete data
athlete_data = {
    'heart_rate': heart_rate, 'bp_systolic': bp_systolic,
    'bp_diastolic': bp_diastolic, 'spo2': spo2,
    'respiratory_rate': respiratory_rate, 'fatigue_index': fatigue_index,
    'training_duration': training_duration, 'workload_intensity': workload_intensity,
    'rest_period': rest_period, 'previous_injury_history': previous_injury_history,
    'speed': speed, 'step_count': step_count, 'cadence': cadence,
    'impact_force': impact_force, 
    'ambient_temp': ambient_temp, 'humidity': humidity,
    **default_features
}

# 1. Training Load
athlete_data['Training_Load'] = athlete_data['training_duration'] * athlete_data['workload_intensity']

# 2. Fatigue Recovery Ratio
athlete_data['Fatigue_Recovery_Ratio'] = athlete_data['fatigue_index'] / (athlete_data['rest_period'] + 1)

# 3. Cardiovascular Stress
avg_bp = (athlete_data['bp_systolic'] + athlete_data['bp_diastolic']) / 2
athlete_data['Cardiovascular_Stress'] = avg_bp * (athlete_data['heart_rate'] / 100)

# 4. Physical Fitness Index
athlete_data['Physical_Fitness_Index'] = (athlete_data['spo2'] + (200 - athlete_data['heart_rate'])) / 2

# 5. Injury History Risk
has_injury_flag = 1 if athlete_data['previous_injury_history'] > 0 else 0
athlete_data['Injury_History_Risk'] = (athlete_data['previous_injury_history'] * 2) + has_injury_flag

# 6. Total Stress Score
athlete_data['Total_Stress_Score'] = athlete_data['workload_intensity'] + (athlete_data['fatigue_index'] / 10)

# Predict Button
st.sidebar.markdown("---")
predict_button = st.sidebar.button("🔮 Analyze Injury Risk", type="primary", use_container_width=True)


if predict_button:
    with st.spinner("⚙️ Analyzing athlete data..."):
        predictor = load_predictor()
        result = predictor.predict_injury_risk(athlete_data)
    
 
    col1, col2, col3 = st.columns([1, 1.5, 1.2])
    
    # --- RISK GAUGE ---
    with col1:
        st.markdown('<div class="metric-card"><div class="card-title">🎯 Risk Gauge</div>', unsafe_allow_html=True)
        
      
        color_map = {
            'Low': '#4CAF50',      # Green
            'Medium': '#FFC107',   # Yellow
            'High': '#F44336'      # Red
        }
        gauge_color = color_map.get(result['risk_level'], '#F44336')
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result['probability'],
            title={'text': "Injury Probability", 'font': {'size': 16}},
            number={'suffix': "%", 'font': {'size': 40, 'color': '#2c3e50'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': "#2c3e50"},
                'bar': {'color': "darkgray", 'thickness': 0.3},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#ecf0f1",
                'steps': [
                    {'range': [0, 40], 'color': '#4CAF50'},  # Green
                    {'range': [40, 60], 'color': '#8BC34A'},  # Light green
                    {'range': [60, 70], 'color': '#FFC107'},  # Yellow
                    {'range': [70, 100], 'color': '#F44336'}   # Red
                ],
                'threshold': {
                    'line': {'color': gauge_color, 'width': 4},
                    'thickness': 0.8,
                    'value': result['probability']
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=60, b=20),
            paper_bgcolor='white',
            font={'family': 'Inter'}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Risk Level Badge
        risk_class = "risk-low" if result['risk_level'] == "Low" else ("risk-medium" if result['risk_level'] == "Medium" else "risk-high")
        risk_text = f'{result["risk_level"]} Risk ({result["probability"]:.1f}%)'
        st.markdown(f'<div style="text-align:center"><span class="risk-badge {risk_class}">{risk_text}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --- FEATURE IMPORTANCE ---
    with col2:
        st.markdown('<div class="metric-card"><div class="card-title"> Top Risk Factors (From Model)</div>', unsafe_allow_html=True)
        
        importance_df = predictor.get_feature_importance(top_n=5)
        
        if importance_df is not None and len(importance_df) > 0:
            categories = importance_df['feature'].tolist()
            importance_scores = (importance_df['importance'] * 100).tolist()  
            
            fig_bar = go.Figure()
            
            fig_bar.add_trace(go.Bar(
                y=categories,
                x=importance_scores,
                orientation='h',
                marker=dict(
                    color=['#e74c3c', '#e67e22', '#f39c12', '#27ae60', '#3498db'][:len(categories)],
                    line=dict(color='rgba(0,0,0,0.1)', width=1)
                ),
                text=[f'{v:.1f}%' for v in importance_scores],
                textposition='outside',
                hovertemplate='%{y}: %{x:.2f}%<extra></extra>'
            ))
            
            fig_bar.update_layout(
                xaxis=dict(range=[0, max(importance_scores) * 1.2], showgrid=True, gridcolor='#ecf0f1', title="Importance (%)"),
                yaxis=dict(showgrid=False, autorange='reversed'),
                showlegend=False,
                height=280,
                margin=dict(l=10, r=60, t=20, b=30),
                paper_bgcolor='white',
                plot_bgcolor='white',
                font={'family': 'Inter', 'size': 11}
            )
            
            st.plotly_chart(fig_bar, use_container_width=True)
            st.caption("These are the features the AI model uses most to predict injury risk.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # --- RECOMMENDATIONS ---
    with col3:
        st.markdown('<div class="metric-card"><div class="card-title">💡 Recommendations</div>', unsafe_allow_html=True)
        
        for i, rec in enumerate(result['recommendations'][:5], 1):
            st.markdown(f'<div class="recommendation-item">• {rec}</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
 
    pass

else:
  
    st.markdown("### 👋 Welcome to Player 360° View")
    st.info("**👈 Enter athlete information in the sidebar and click 'Analyze Injury Risk' to start**")
    
    # Feature Cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 99% Accuracy</h3>
            <p>Advanced Random Forest model trained on 5,400+ athletes achieving industry-leading accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>💡 AI-Powered Insights</h3>
            <p>Personalized recommendations based on rigorous risk factor analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Real-time Analysis</h3>
            <p>Instant risk assessment with professional visualizations and performance metrics</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🚀 Key Features")
    st.markdown("""
    - **Risk Gauge**: Visual circular indicator showing injury probability
    - **Feature Importance**: Radar chart comparing current vs ideal athlete profile
    - **Smart Recommendations**: Actionable injury prevention strategies
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center; font-size: 0.85rem; padding: 15px;'>
    <p><strong>Player 360° View</strong></p>
    <p>Sports Injury Prediction System</p>
    <p>© 2026 Bashar </p>
</div>
""", unsafe_allow_html=True)
