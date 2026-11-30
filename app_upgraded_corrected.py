import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
from reportlab.pdfgen import canvas

st.set_page_config(page_title="AI Predictive Maintenance Platform", page_icon="⚙️", layout="wide")

if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "lightgbm_model.pkl"))
preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessor.pkl"))
df = pd.read_csv(os.path.join(BASE_DIR, "equipment_telemetry_15min.csv"))
feature_importance = pd.read_csv(os.path.join(BASE_DIR, "lightgbm_feature_importance.csv"))
events = pd.read_csv(os.path.join(BASE_DIR, "maintenance_events.csv"))

@st.cache_resource
def load_rag():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "maintenance_db"))
    collection = client.get_collection("maintenance_knowledge")
    return embed_model, collection

embed_model, collection = load_rag()

def search_rag(question):

    emb = embed_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[emb],
        n_results=3
    )

    return "\\n\\n".join(
        results["documents"][0]
    )

def create_pdf(asset, probability, risk):
    pdf_path = os.path.join(BASE_DIR, "report.pdf")
    pdf = canvas.Canvas(pdf_path)
    pdf.drawString(50, 800, "AI Predictive Maintenance Report")
    pdf.drawString(50, 760, f"Asset: {asset}")
    pdf.drawString(50, 740, f"Failure Probability: {probability:.2%}")
    pdf.drawString(50, 720, f"Risk Level: {risk}")
    pdf.save()
    return pdf_path

running_df = df[df["production_state"] == "RUNNING"]

st.sidebar.title("⚙️ Navigation")
page = st.sidebar.radio("Pages", ["🏠 Dashboard","🔮 Prediction","📊 Analytics","📈 Feature Importance","🔧 Maintenance Analytics","📜 Prediction History","🤖 Maintenance Assistant"])

if page == "🏠 Dashboard":
    st.title("AI Predictive Maintenance Platform")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Assets", running_df['asset_id'].nunique())
    c2.metric("Records", f"{len(running_df):,}")
    c3.metric("Accuracy", "98.66%")
    c4.metric("Recall", "95.69%")
    col1,col2 = st.columns(2)
    with col1:
        counts = running_df['failure_in_next_24h'].value_counts()
        fig = px.pie(values=counts.values, names=['Normal','Failure'])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        asset_fail = running_df.groupby('asset_id')['failure_in_next_24h'].sum().reset_index()
        fig = px.bar(asset_fail, x='asset_id', y='failure_in_next_24h')
        st.plotly_chart(fig, use_container_width=True)

elif page == "🔮 Prediction":
    st.title("Failure Prediction")
    asset_id = st.selectbox("Asset", ["ZNG-01","ZNG-02","ZNG-03","ZNG-04","ZNG-05","ZNG-06","ZNG-07"])
    shift = st.selectbox("Shift", ["A","B"])
    operating_hours = st.number_input("Operating Hours", 0, 50000, 12000)
    production_load = st.slider("Production Load %", 0, 100, 80)
    motor_current = st.number_input("Motor Current", value=25.0)
    vibration = st.number_input("Vibration", value=5.0)
    motor_temp = st.number_input("Motor Temperature", value=65.0)
    conveyor_speed = st.number_input("Conveyor Speed", value=10.0)
    drum_speed = st.number_input("Drum Speed", value=0.0)
    pump_pressure = st.number_input("Pump Pressure", value=1.5)
    oil_temp = st.number_input("Oil Temperature", value=170.0)
    oil_flow = st.number_input("Oil Flow", value=250.0)

    if st.button("Predict"):
        sample = pd.DataFrame({
            'asset_id':[asset_id],'stage':['Production'],'shift':[shift],'production_state':['RUNNING'],
            'operating_hours_estimate':[operating_hours],'production_load_pct':[production_load],
            'motor_current_a':[motor_current],'vibration_rms_mm_s':[vibration],'motor_temp_c':[motor_temp],
            'conveyor_speed_m_min':[conveyor_speed],'drum_speed_rpm':[drum_speed],'pump_pressure_bar':[pump_pressure],
            'batter_temp_c':[0],'oil_temp_c':[oil_temp],'oil_flow_l_min':[oil_flow],'heater_duty_pct':[50],
            'freezer_air_temp_c':[0],'fan_vibration_mm_s':[0],'packaging_rate_pcs_min':[0]
        })
        processed = preprocessor.transform(sample)
        probability = model.predict_proba(processed)[0][1]
        risk = 'LOW' if probability < 0.30 else 'MEDIUM' if probability < 0.70 else 'HIGH'
        fig = go.Figure(go.Indicator(mode='gauge+number', value=probability*100, title={'text':'Failure Probability %'}))
        st.plotly_chart(fig, use_container_width=True)
        st.write(f'Risk Level: **{risk}**')

        history_file = os.path.join(BASE_DIR,'prediction_history.csv')
        rec = pd.DataFrame({'timestamp':[datetime.now()],'asset':[asset_id],'probability':[probability],'risk':[risk]})
        if os.path.exists(history_file):
            rec.to_csv(history_file, mode='a', header=False, index=False)
        else:
            rec.to_csv(history_file, index=False)

        pdf_path = create_pdf(asset_id, probability, risk)
        with open(pdf_path,'rb') as f:
            st.download_button('Download PDF', f, file_name='maintenance_report.pdf')

elif page == "📊 Analytics":
    st.title('Analytics')
    st.plotly_chart(px.imshow(running_df.select_dtypes(include=np.number).corr(), aspect='auto'), use_container_width=True)

elif page == "📈 Feature Importance":
    st.title('Feature Importance')
    top = feature_importance.head(15).sort_values('Importance')
    st.plotly_chart(px.bar(top, x='Importance', y='Feature', orientation='h'), use_container_width=True)
    st.dataframe(feature_importance.head(20))

elif page == "🔧 Maintenance Analytics":
    st.title('Maintenance Analytics')
    c1,c2,c3 = st.columns(3)
    c1.metric('Total Events', len(events))
    c2.metric('Avg Repair Duration', round(events['repair_duration_min'].mean(),2))
    c3.metric('Avg Response Delay', round(events['response_delay_min'].mean(),2))
    st.plotly_chart(px.histogram(events,x='maintenance_type',color='maintenance_type'),use_container_width=True)
    st.plotly_chart(px.histogram(events,x='failure_mode'),use_container_width=True)
    st.plotly_chart(px.box(events,y='repair_duration_min'),use_container_width=True)
    st.plotly_chart(px.box(events,y='response_delay_min'),use_container_width=True)

elif page == "📜 Prediction History":
    fp = os.path.join(BASE_DIR,'prediction_history.csv')
    st.title('Prediction History')
    if os.path.exists(fp):
        hist = pd.read_csv(fp)
        st.dataframe(hist,use_container_width=True)
        st.download_button('Download CSV', hist.to_csv(index=False), 'prediction_history.csv')
    else:
        st.warning('No prediction history available')

elif page == "🤖 Maintenance Assistant":
    st.title('AI Maintenance Assistant')
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m['role']):
            st.write(m['content'])
    prompt = st.chat_input('Ask a maintenance question...')
    if prompt:
        st.session_state.messages.append({'role':'user','content':prompt})
        answer = search_rag(prompt)
        st.session_state.messages.append({'role':'assistant','content':answer})
        st.rerun()
