import streamlit as st
import requests
from PIL import Image
import io
import json
import logging
import pandas as pd

# --- Configuration ---
ORCHESTRATOR_URL = "http://127.0.0.1:5000"

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Page Setup ---
st.set_page_config(page_title="Retail Product Recognition", layout="wide")

st.title("🏪 Retail Product Recognition")
st.markdown("An AI-powered system to detect and group products on retail shelves.")

# --- Sidebar ---
st.sidebar.header("🔧 System Status")
if st.sidebar.button("Check Service Health"):
    try:
        health_response = requests.get(f"{ORCHESTRATOR_URL}/health", timeout=10)
        health_response.raise_for_status()
        health_data = health_response.json()

        st.sidebar.success(f"✅ **Orchestrator:** {health_data.get('orchestrator_status', 'unknown')}")
        
        services = health_data.get('services', {})
        for name, status_data in services.items():
            if "unreachable" not in status_data.get('status', ''):
                st.sidebar.success(f"✅ **{name.replace('_', ' ').title()}:** Healthy")
            else:
                st.sidebar.error(f"❌ **{name.replace('_', ' ').title()}:** Unreachable")

    except requests.RequestException:
        st.sidebar.error("❌ **System:** Connection Failed")

# --- Main Application ---
uploaded_file = st.file_uploader("Choose a retail shelf image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📷 Original Image")
        st.image(uploaded_file, caption="Image to be analyzed.", use_container_width=True)

    with st.spinner('⚙️ Analyzing image... This may take a moment...'):
        try:
            img_bytes = uploaded_file.getvalue()
            files = {'file': (uploaded_file.name, img_bytes, uploaded_file.type)}
            
            response = requests.post(f"{ORCHESTRATOR_URL}/predict", files=files, timeout=120)
            response.raise_for_status()
            data = response.json()

            # --- Display Results ---
            if data.get("image_url"):
                result_image_url = f"{ORCHESTRATOR_URL}{data['image_url']}"
                with col2:
                    st.subheader("🎯 Analysis Results")
                    st.image(result_image_url, caption="Annotated image with brand groups.", use_container_width=True)

                detections = data.get('detections', [])
                summary = data.get('summary', {})
                performance = data.get('performance', {}) # Get performance data
                
                st.success(f"**Analysis complete!** Found **{summary.get('total_detections', 0)}** products across **{summary.get('brand_groups_found', 0)}** unique groups.")
                
                # --- Metrics Section ---
                st.subheader("📈 Key Metrics")
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                metric_col1.metric("Total Products", summary.get('total_detections', 0))
                metric_col2.metric("Unique Groups", summary.get('brand_groups_found', 0))
                # NEW: Display service timings
                metric_col3.metric("Detection Time", f"{performance.get('detection_service_ms', 0):.0f} ms")
                metric_col4.metric("Grouping Time", f"{performance.get('grouping_service_ms', 0):.0f} ms")

                st.download_button(
                   label="📥 Download Detections (JSON)",
                   data=json.dumps(detections, indent=2),
                   file_name=f"results_{uploaded_file.name.split('.')[0]}.json",
                   mime="application/json",
                )

                # --- Group Breakdown Section ---
                st.subheader("📦 Group Breakdown")
                group_dist = summary.get('group_distribution')
                if group_dist:
                    # Create a DataFrame for a clean table view
                    df_groups = pd.DataFrame(
                        group_dist.items(),
                        columns=['Brand Group', 'Number of Items']
                    ).sort_values(by='Number of Items', ascending=False).reset_index(drop=True)
                    
                    st.dataframe(df_groups, use_container_width=True)
                else:
                    st.info("No group distribution data available.")
                
                # --- Detailed Detections Expander ---
                with st.expander("🔍 View All Product Detections"):
                    st.dataframe(detections)

            else:
                st.warning(data.get("message", "No products were detected in the image."))

        except requests.exceptions.HTTPError as e:
            st.error(f"🚫 HTTP Error: {e.response.status_code} - Could not process the image.")
            st.code(e.response.text)
        except requests.exceptions.RequestException:
            st.error(f"🚫 Service Communication Error: Could not connect to the orchestrator at {ORCHESTRATOR_URL}.")
        except Exception as e:
            st.error(f"🚫 An unexpected error occurred: {e}")