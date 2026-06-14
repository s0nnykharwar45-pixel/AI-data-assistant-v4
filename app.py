# app.py
import streamlit as st
import pandas as pd
import plotly.express as px

# Import everything cleanly from our core packages
from core.cleaner import drop_duplicate_rows, fill_missing_numerical_values
from core.ml_engine import train_and_evaluate_classifier
from core.text_engine import analyze_text_document

st.set_page_config(page_title="AI Data Assistant v4", layout="wide")
st.title("🤖 AI Data Assistant (Version 4.0 Pro)")

uploaded_files = st.file_uploader("Upload CSV or TXT datasets", type=["csv", "txt"], accept_multiple_files=True)

if uploaded_files:
    for file in uploaded_files:
        st.markdown("---")
        
        # --- NEW & IMPROVED TEXT FILE PROCESSING ---
        if file.name.endswith('.txt'):
            st.header(f"📄 Text Document Pipeline: {file.name}")
            raw_text = file.read().decode("utf-8")
            
            # Call our brand-new text processing core
            stats = analyze_text_document(raw_text)
            
            # UI display cards
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            col_t1.metric("Words", f"{stats['word_count']:,}")
            col_t2.metric("Characters", f"{stats['char_count']:,}")
            col_t3.metric("Sentences", f"{stats['sentence_count']:,}")
            col_t4.metric("Est. Reading Time", f"{stats['reading_time']} min")
            
            st.subheader("📝 Preview Document Context")
            st.text_area("Live view window", raw_text[:1200], height=200)
            continue
            
        # --- PRO CSV DATA PROCESSING PINEPELINE ---
        st.header(f"📊 CSV Dataset Pipeline: {file.name}")
        if f"df_{file.name}" not in st.session_state:
            st.session_state[f"df_{file.name}"] = pd.read_csv(file)
            
        df = st.session_state[f"df_{file.name}"]
        
        # Cleaning Control Panel
        st.subheader("🧹 Structural Data Cleaning")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if st.button(f"Purge Duplicates", key=f"dup_{file.name}"):
                st.session_state[f"df_{file.name}"] = drop_duplicate_rows(df)
                st.rerun()
        with col_c2:
            if st.button(f"Fill Numeric Gaps (Mean)", key=f"fill_{file.name}"):
                st.session_state[f"df_{file.name}"] = fill_missing_numerical_values(df)
                st.rerun()
                
        st.dataframe(df.head(5))
        
        # Interactive Graph Engine
        st.subheader("📈 Visualization Canvas")
        col_v1, col_v2, col_v3 = st.columns(3)
        with col_v1: x_col = st.selectbox("X Axis Attribute", df.columns, key=f"x_{file.name}")
        with col_v2: y_col = st.selectbox("Y Axis Attribute", df.columns, key=f"y_{file.name}")
        with col_v3: chart_type = st.selectbox("Visual Form", ["Scatter", "Line", "Bar"], key=f"style_{file.name}")
            
        if st.button(f"Render Selection", key=f"btn_{file.name}"):
            if chart_type == "Scatter": fig = px.scatter(df, x=x_col, y=y_col)
            elif chart_type == "Line": fig = px.line(df, x=x_col, y=y_col)
            else: fig = px.bar(df, x=x_col, y=y_col)
            st.plotly_chart(fig, use_container_width=True)
            
        # Machine Learning Architecture Block
        st.subheader("🧠 High-Fidelity Machine Learning Evaluator")
        target_col = st.selectbox("Define Target Output Class", df.columns, key=f"target_{file.name}")
        
        if st.button(f"Run Pipeline Training", key=f"train_{file.name}"):
            try:
                # Execute the bug-fixed engine
                accuracy, feature_importance, cm, labels = train_and_evaluate_classifier(df, target_col)
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.metric(label="Calculated Model Accuracy", value=f"{accuracy * 100:.2f}%")
                    st.write("**Feature Predictive Weights:**")
                    st.bar_chart(feature_importance)
                    
                with col_m2:
                    st.write("**Dynamic Confusion Matrix Diagnostics:**")
                    
                    # CHATGPT IMPROVEMENT 2: Dynamic naming strings that handle multi-class targets safely
                    columns_mapping = [f"Predicted [{lbl}]" for lbl in labels]
                    indices_mapping = [f"Actual [{lbl}]" for lbl in labels]
                    
                    cm_df = pd.DataFrame(cm, columns=columns_mapping, index=indices_mapping)
                    st.dataframe(cm_df)
                    st.caption("Diagonal values represent accurate AI forecasts. Off-diagonal fields represent model misses.")
                    
            except Exception as e:
                st.error(f"Execution Error encountered during data processing: {e}")
else:
    st.info("System operational. Drop standard CSV tables or TXT reports into the workspace above.")