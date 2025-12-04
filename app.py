import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
import io
import sys
import traceback

# --- LIBRARY IMPORTS (Safe Fail-over) ---
try: from groq import Groq
except: pass
try: import google.generativeai as genai
except: pass
try: from openai import OpenAI
except: pass

# --- 1. CONFIGURATION & STYLING ---
st.set_page_config(
    page_title="DataSense Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS (Enterprise UI)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #F8F9FA;
    }
    
    /* Clean White Cards */
    div.stDataFrame, div.stPlotlyChart, div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    
    /* Gradient Headers */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #1E293B, #334155);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Primary Action Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
    }
    
    /* Chat Input Fixed at Bottom */
    .stChatInput {
        position: fixed;
        bottom: 20px;
        padding-bottom: 20px;
        z-index: 100;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. DATA PROCESSING ENGINE ---
@st.cache_data
def load_data(file):
    if file.name.endswith('.csv'):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    
    # Intelligent Cleaning
    for col in df.columns:
        # Date Conversion
        if 'date' in col.lower() or 'time' in col.lower():
            try: df[col] = pd.to_datetime(df[col])
            except: pass
    
    # Numeric Cleanup (Removing zero prices if likely error)
    if 'price' in df.columns:
        df = df[df['price'] > 0]
        
    return df

# --- 3. AI ENGINE (Multi-Provider) ---
def ask_ai(provider, api_key, model, query, df):
    # 1. Prepare Data Context
    buffer = io.StringIO()
    df.info(buf=buffer)
    df_info = buffer.getvalue()
    stats = df.describe().to_string()
    head = df.head(3).to_string()
    
    # 2. System Prompt (Strict Engineering)
    sys_prompt = f"""
    You are a Senior Data Analyst.
    
    DATA CONTEXT:
    - Columns: {list(df.columns)}
    - Info: {df_info}
    - First 3 Rows: {head}
    - Stats: {stats}
    
    USER QUERY: {query}
    
    CRITICAL RULES:
    1. If the user asks for a visualization (plot, chart, graph):
       - Write Python code using 'plotly.express' as 'px'.
       - Save the figure to a variable named 'fig'.
       - Do NOT use plt.show().
    
    2. If the user asks for a calculation/number/table:
       - Write Python code using pandas.
       - Save the result to a variable named 'result'.
    
    3. If the user asks a general question (e.g. "What is this data?"):
       - Just return a plain text answer explaining the data.
       - DO NOT write python code.
    
    4. RETURN FORMAT:
       - If writing code: Return ONLY the code block. No markdown.
       - If writing text: Return the text directly.
    """
    
    try:
        # Switch Logic
        if provider == "Groq":
            client = Groq(api_key=api_key)
            completion = client.chat.completions.create(
                messages=[{"role":"user","content":sys_prompt}],
                model=model,
                temperature=0
            )
            return completion.choices[0].message.content
            
        elif provider == "OpenAI":
            client = OpenAI(api_key=api_key)
            completion = client.chat.completions.create(
                messages=[{"role":"system","content":"You are a python coding expert."},
                          {"role":"user","content":sys_prompt}],
                model=model,
                temperature=0
            )
            return completion.choices[0].message.content
            
        elif provider == "Gemini":
            genai.configure(api_key=api_key)
            model_g = genai.GenerativeModel(model)
            return model_g.generate_content(sys_prompt).text

    except Exception as e:
        return f"API Error: {str(e)}"

# --- 4. SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.title("🧠 DataSense Pro")
    st.caption("Enterprise Analytics Agent")
    st.markdown("---")
    
    # 1. Provider Selection
    provider = st.radio("AI Provider", ["Groq", "OpenAI", "Gemini"], horizontal=True)
    
    # 2. Dynamic Key Input
    api_key = None
    if provider == "Groq":
        default_key = st.secrets["GROQ_API_KEY"] if "GROQ_API_KEY" in st.secrets else ""
        api_key = st.text_input("Groq API Key", value=default_key, type="password")
        model = st.selectbox("Model", ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"])
        st.markdown("[Get Free Key](https://console.groq.com/keys)")
        
    elif provider == "OpenAI":
        api_key = st.text_input("OpenAI API Key", type="password")
        model = st.selectbox("Model", ["gpt-4o", "gpt-3.5-turbo"])
        
    elif provider == "Gemini":
        api_key = st.text_input("Gemini API Key", type="password")
        model = st.selectbox("Model", ["gemini-1.5-flash", "gemini-pro"])

    st.markdown("---")
    
    # 3. File Upload
    uploaded_file = st.file_uploader("📂 Upload Dataset", type=["csv", "xlsx"])
    
    # 4. History Control
    if st.button("🗑️ Reset Conversation"):
        st.session_state.messages = []
        st.rerun()

# --- 5. MAIN APPLICATION LOGIC ---
if uploaded_file:
    # Load Data
    df = load_data(uploaded_file)
    
    # Initialize Session State
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- DASHBOARD HEADER ---
    st.markdown(f"### 📊 Analysis: {uploaded_file.name}")
    
    # KPI Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", df.shape[1])
    
    num_cols = df.select_dtypes(include=['number']).columns
    if len(num_cols) > 0:
        m3.metric("Numeric Features", len(num_cols))
        m4.metric("Missing Values", f"{df.isnull().sum().sum():,}")

    st.markdown("---")

    # --- MAIN TABS ---
    tab_data, tab_stats, tab_chat = st.tabs(["📋 Data Explorer", "📈 Advanced Statistics", "💬 AI Analyst"])

    # TAB 1: DATA EXPLORER
    with tab_data:
        st.dataframe(df.head(100), use_container_width=True, height=500)

    # TAB 2: ADVANCED STATS
    with tab_stats:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("#### 🔢 Descriptive Statistics")
            st.dataframe(df.describe().T, use_container_width=True, height=500)
        with c2:
            st.markdown("#### 📉 Visual Distribution")
            if len(num_cols) > 0:
                col_sel = st.selectbox("Select Column", num_cols)
                fig_dist = px.histogram(df, x=col_sel, marginal="box", 
                                      color_discrete_sequence=['#4F46E5'], 
                                      title=f"Distribution of {col_sel}")
                st.plotly_chart(fig_dist, use_container_width=True)
                
                st.markdown("#### 🔥 Correlation Matrix")
                if len(num_cols) > 1:
                    corr = df[num_cols].corr()
                    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r")
                    st.plotly_chart(fig_corr, use_container_width=True)

    # TAB 3: CHAT INTERFACE
    with tab_chat:
        # 1. Display History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                # Text
                if msg.get("content"):
                    st.markdown(msg["content"])
                # Chart
                if msg.get("fig"):
                    st.plotly_chart(msg["fig"], use_container_width=True)
                # Code
                if msg.get("code"):
                    with st.expander("🛠️ See Python Code"):
                        st.code(msg["code"], language="python")

        # 2. Chat Input
        if query := st.chat_input("Ask a question about your data..."):
            if not api_key:
                st.error("⚠️ Please enter your API Key in the sidebar.")
            else:
                # Add user message
                st.session_state.messages.append({"role": "user", "content": query})
                with st.chat_message("user"):
                    st.markdown(query)

                # Generate Response
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        # Get AI Response
                        raw_response = ask_ai(provider, api_key, model, query, df)
                        
                        # CLEANUP: Remove markdown
                        clean_response = re.sub(r"```python|```", "", raw_response).strip()
                        
                        # EXECUTION ENGINE
                        env = {"df": df, "px": px, "go": go, "pd": pd, "st": st}
                        capture = io.StringIO()
                        sys.stdout = capture
                        
                        try:
                            # Heuristic: If it looks like code, run it. If not, print it.
                            if "px." in clean_response or "result =" in clean_response or "df" in clean_response:
                                exec(clean_response, {}, env)
                                sys.stdout = sys.__stdout__ # Reset
                                
                                output_text = ""
                                output_fig = None
                                
                                # Capture Results
                                if 'result' in env:
                                    output_text = str(env['result'])
                                    st.success(output_text)
                                elif 'fig' in env:
                                    output_fig = env['fig']
                                    st.plotly_chart(output_fig, use_container_width=True)
                                elif capture.getvalue():
                                    output_text = capture.getvalue()
                                    st.info(output_text)
                                else:
                                    output_text = "Analysis complete (No specific output returned)."
                                    st.warning(output_text)
                                
                                # Save to history
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": output_text if not output_fig else None,
                                    "fig": output_fig,
                                    "code": clean_response
                                })
                                
                            else:
                                # It's just text
                                st.markdown(raw_response)
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": raw_response
                                })

                        except Exception as e:
                            # Fallback: It might be text that looked like code
                            st.markdown(raw_response)
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": raw_response
                            })
                            # st.error(f"Error: {e}") # Optional debugging

else:
    # LANDING PAGE
    st.markdown("""
    <div style='text-align: center; margin-top: 100px;'>
        <h1 style='font-size: 3rem;'>🧠 DataSense Pro</h1>
        <p style='color: #64748B; font-size: 1.2rem;'>
            Upload a CSV file to unlock <b>Auto-Analytics</b>, <b>Visualizations</b>, and <b>AI Insights</b>.
        </p>
        <br>
        <div style='display: inline-block; background: #EEF2FF; padding: 20px 40px; border-radius: 12px; border: 1px solid #C7D2FE;'>
            <p style='color: #4F46E5; margin: 0; font-weight: 600;'>
                👈 Start by uploading a file in the sidebar
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)