import streamlit as st

# Set page configuration
st.set_page_config(
    page_title="Julius AI Clone",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS to match the UI
st.markdown("""
<style>
    /* Global Styles */
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
        color: white;
    }
    
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Sidebar Styles */
    .sidebar-logo {
        font-size: 24px;
        font-weight: bold;
        color: #58a6ff;
        margin-bottom: 20px;
    }
    
    .sidebar-user {
        display: flex;
        align-items: center;
        padding: 10px;
        background: #21262d;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    
    .sidebar-item {
        padding: 10px;
        border-radius: 6px;
        cursor: pointer;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 14px;
        color: #c9d1d9;
    }
    
    .sidebar-item:hover {
        background-color: #21262d;
    }
    
    .new-task-btn {
        background-color: #21262d;
        border: 1px solid #30363d;
        color: white;
        padding: 10px;
        border-radius: 8px;
        width: 100%;
        text-align: left;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Main Content Styles */
    .main-header {
        display: flex;
        justify-content: flex-end;
        align-items: center;
        padding: 10px 20px;
        gap: 20px;
    }
    
    .upgrade-text {
        color: #8b949e;
        font-size: 14px;
        text-align: center;
        margin-top: 50px;
    }
    
    .upgrade-link {
        color: #58a6ff;
        text-decoration: none;
    }
    
    .central-heading {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        margin-top: 40px;
        margin-bottom: 40px;
    }
    
    /* Input Box Styles */
    .input-container {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 15px;
        max-width: 800px;
        margin: 0 auto;
    }
    
    .input-placeholder {
        color: #8b949e;
        font-size: 18px;
        margin-bottom: 20px;
    }
    
    .input-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .footer-left {
        display: flex;
        gap: 15px;
        align-items: center;
        color: #8b949e;
    }
    
    .footer-right {
        display: flex;
        gap: 10px;
        align-items: center;
    }
    
    .model-selector {
        background: transparent;
        border: none;
        color: #8b949e;
        font-size: 12px;
    }
    
    .send-btn {
        background-color: #1f6feb;
        color: white;
        border: none;
        border-radius: 50%;
        width: 32px;
        height: 32px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    
    
    /* Quick Action Chips */
    .chips-container {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 20px;
    }
    
    .chip {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 5px 15px;
        font-size: 13px;
        color: #c9d1d9;
        display: flex;
        align-items: center;
        gap: 5px;
    }

    /* Hide Streamlit components */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="sidebar-logo">Julius</div>', unsafe_allow_html=True)
    
    # User profile
    st.markdown("""
    <div class="sidebar-user">
        <div style="background: #f0f0f0; width: 24px; height: 24px; border-radius: 50%; margin-right: 10px;"></div>
        <span style="font-size: 14px;">varsha188377@gm...</span>
    </div>
    """, unsafe_allow_html=True)
    
    # New Task
    st.markdown('<button class="new-task-btn">📝 New Task</button>', unsafe_allow_html=True)
    
    # Menu Items
    menu_items = [
        ("📊", "Library"),
        ("🔌", "Data Connectors"),
        ("🤖", "Custom Agents"),
        ("📁", "Files")
    ]
    
    for icon, label in menu_items:
        st.markdown(f'<div class="sidebar-item"><span>{icon}</span> {label}</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">🔍 Search tasks</div>', unsafe_allow_html=True)
    
    # Bottom sections
    st.markdown("<div style='position: fixed; bottom: 20px; width: 220px;'>", unsafe_allow_html=True)
    st.markdown('<div style="color: #8b949e; font-size: 12px; margin-bottom: 10px;">Try</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">🗄️ Connect your data</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-item">💬 Community Slack</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="background: #1c2128; border: 1px solid #30363d; border-radius: 8px; padding: 10px; margin-top: 15px;">
        <div style="font-size: 13px; font-weight: bold;">Invite friends</div>
        <div style="font-size: 11px; color: #8b949e;">Earn up to 10,100 credits</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- MAIN CONTENT ---

# Top Header
st.markdown("""
<div class="main-header">
    <div style="display: flex; align-items: center; gap: 5px; background: #21262d; padding: 2px 8px; border-radius: 4px; font-size: 12px;">
        🪙 50
    </div>
    <div style="color: #8b949e;">⚙️</div>
    <div style="width: 24px; height: 24px; border-radius: 50%; background: #444;"></div>
</div>
""", unsafe_allow_html=True)

# Upgrade Text
st.markdown("""
<div class="upgrade-text">
    Free plan | <a href="#" class="upgrade-link">Upgrade to get full powers</a>
</div>
""", unsafe_allow_html=True)

# Central Heading
st.markdown('<div class="central-heading">What can I do for you today?</div>', unsafe_allow_html=True)

# Chat Input Box
st.markdown("""
<div class="input-container">
    <div class="input-placeholder">Build a professional slide deck...</div>
    <div class="input-footer">
        <div class="footer-left">
            <span>➕</span>
            <span style="display: flex; align-items: center; gap: 5px;">📊 Reasoning</span>
            <span>🖥️</span>
        </div>
        <div class="footer-right">
            <span class="model-selector">Julius 1.2 Lite ▾</span>
            <div class="send-btn">⬆️</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)





# Bottom spacing
st.markdown("<br><br>", unsafe_allow_html=True)
