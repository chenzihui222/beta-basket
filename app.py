"""
Beta Portfolio Visualizer - 主题切换版本
支持数据缓存、优化算法、可视化增强、多主题
"""
import os
import io
import pickle
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

# 导入原有模块
from data_fetcher import DataFetcher, AShareDataFetcher
from beta_calculator import BetaCalculator
from portfolio_optimizer import PortfolioOptimizer

# ============== 主题配置 ==============

THEMES = {
    "默认亮色": {
        "name": "默认亮色",
        "bg_color": "#ffffff",
        "sidebar_bg": "#f0f2f6",
        "text_color": "#262730",
        "header_color": "#1f77b4",
        "button_color": "#1f77b4",
        "button_hover": "#145a8c",
        "accent_color": "#1f77b4",
        "success_color": "#28a745",
        "warning_color": "#ffc107",
        "danger_color": "#dc3545",
        "info_bg": "#e7f3ff",
        "border_color": "#e0e0e0",
        "card_bg": "#f8f9fa",
        "chart_colors": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
        "grid_color": "#e0e0e0",
        "is_dark": False
    },
    "深色主题": {
        "name": "深色主题",
        "bg_color": "#0e1117",
        "sidebar_bg": "#1e1e1e",
        "text_color": "#fafafa",
        "header_color": "#4dabf7",
        "button_color": "#339af0",
        "button_hover": "#228be6",
        "accent_color": "#4dabf7",
        "success_color": "#51cf66",
        "warning_color": "#ffd43b",
        "danger_color": "#ff6b6b",
        "info_bg": "#1a3a52",
        "border_color": "#373737",
        "card_bg": "#262730",
        "chart_colors": ["#4dabf7", "#ff922b", "#51cf66", "#ff6b6b", "#9775fa", "#ffa94d"],
        "grid_color": "#373737",
        "is_dark": True
    },
    "柔和蓝色": {
        "name": "柔和蓝色",
        "bg_color": "#f0f4f8",
        "sidebar_bg": "#e3f2fd",
        "text_color": "#2c3e50",
        "header_color": "#1976d2",
        "button_color": "#2196f3",
        "button_hover": "#1976d2",
        "accent_color": "#1976d2",
        "success_color": "#4caf50",
        "warning_color": "#ff9800",
        "danger_color": "#f44336",
        "info_bg": "#e3f2fd",
        "border_color": "#bbdefb",
        "card_bg": "#ffffff",
        "chart_colors": ["#1976d2", "#ff9800", "#4caf50", "#f44336", "#9c27b0", "#795548"],
        "grid_color": "#e0e0e0",
        "is_dark": False
    },
    "绿色自然": {
        "name": "绿色自然",
        "bg_color": "#f1f8e9",
        "sidebar_bg": "#e8f5e9",
        "text_color": "#1b5e20",
        "header_color": "#2e7d32",
        "button_color": "#43a047",
        "button_hover": "#2e7d32",
        "accent_color": "#2e7d32",
        "success_color": "#66bb6a",
        "warning_color": "#ffa726",
        "danger_color": "#ef5350",
        "info_bg": "#e8f5e9",
        "border_color": "#c8e6c9",
        "card_bg": "#ffffff",
        "chart_colors": ["#2e7d32", "#f57c00", "#388e3c", "#d32f2f", "#7b1fa2", "#5d4037"],
        "grid_color": "#e0e0e0",
        "is_dark": False
    },
    "紫罗兰色": {
        "name": "紫罗兰色",
        "bg_color": "#f3e5f5",
        "sidebar_bg": "#ede7f6",
        "text_color": "#4a148c",
        "header_color": "#7b1fa2",
        "button_color": "#9c27b0",
        "button_hover": "#7b1fa2",
        "accent_color": "#7b1fa2",
        "success_color": "#4caf50",
        "warning_color": "#ff9800",
        "danger_color": "#e91e63",
        "info_bg": "#f3e5f5",
        "border_color": "#e1bee7",
        "card_bg": "#ffffff",
        "chart_colors": ["#7b1fa2", "#ff9800", "#4caf50", "#e91e63", "#2196f3", "#795548"],
        "grid_color": "#e0e0e0",
        "is_dark": False
    },
    "樱花粉": {
        "name": "樱花粉",
        "bg_color": "#fff0f5",
        "sidebar_bg": "#fce4ec",
        "text_color": "#880e4f",
        "header_color": "#c2185b",
        "button_color": "#ec407a",
        "button_hover": "#c2185b",
        "accent_color": "#e91e63",
        "success_color": "#4caf50",
        "warning_color": "#ff9800",
        "danger_color": "#f44336",
        "info_bg": "#fce4ec",
        "border_color": "#f8bbd0",
        "card_bg": "#ffffff",
        "chart_colors": ["#ec407a", "#ff9800", "#4caf50", "#2196f3", "#9c27b0", "#795548"],
        "grid_color": "#f8bbd0",
        "is_dark": False
    }
}

# ============== 配置与常量 ==============

INDEX_CONFIG = {
    "沪深300 (CSI 300)": {"code": "000300", "market": "a_share", "desc": "中国A股核心指数"},
    "上证指数 (SSE Composite)": {"code": "000001", "market": "a_share", "desc": "上海证券交易所综合指数"},
    "深证成指 (SZSE Component)": {"code": "399001", "market": "a_share", "desc": "深圳证券交易所成份指数"},
    "创业板指 (ChiNext)": {"code": "399006", "market": "a_share", "desc": "创业板指数"},
    "科创50 (STAR 50)": {"code": "000688", "market": "a_share", "desc": "科创板50指数"},
    "中证500 (CSI 500)": {"code": "000905", "market": "a_share", "desc": "中小盘指数"},
    "标普500 (S&P 500)": {"code": "^GSPC", "market": "us", "desc": "美国大盘指数"},
    "纳斯达克100 (Nasdaq 100)": {"code": "^NDX", "market": "us", "desc": "科技股指数"},
    "道琼斯工业 (Dow Jones)": {"code": "^DJI", "market": "us", "desc": "道琼斯工业平均指数"},
    "罗素2000 (Russell 2000)": {"code": "^RUT", "market": "us", "desc": "小盘股指数"},
}

ASSET_LIBRARY = {
    "a_share": {
        "宽基ETF": {
            "510300.SS": {"name": "沪深300ETF", "category": "宽基", "liquidity": "高"},
            "510500.SS": {"name": "中证500ETF", "category": "宽基", "liquidity": "高"},
            "510050.SS": {"name": "上证50ETF", "category": "宽基", "liquidity": "高"},
            "159915.SZ": {"name": "创业板ETF", "category": "宽基", "liquidity": "高"},
            "159901.SZ": {"name": "深证100ETF", "category": "宽基", "liquidity": "高"},
            "588000.SS": {"name": "科创50ETF", "category": "宽基", "liquidity": "高"},
        },
        "行业ETF": {
            "512880.SS": {"name": "证券ETF", "category": "金融", "liquidity": "高"},
            "512000.SS": {"name": "券商ETF", "category": "金融", "liquidity": "高"},
            "512800.SS": {"name": "银行ETF", "category": "金融", "liquidity": "中"},
            "515030.SS": {"name": "新能源车ETF", "category": "科技", "liquidity": "高"},
            "512480.SS": {"name": "半导体ETF", "category": "科技", "liquidity": "高"},
            "512760.SS": {"name": "芯片ETF", "category": "科技", "liquidity": "高"},
            "515050.SS": {"name": "5GETF", "category": "科技", "liquidity": "中"},
            "512690.SS": {"name": "酒ETF", "category": "消费", "liquidity": "高"},
            "159928.SZ": {"name": "消费ETF", "category": "消费", "liquidity": "中"},
            "512980.SS": {"name": "传媒ETF", "category": "传媒", "liquidity": "中"},
            "512200.SS": {"name": "地产ETF", "category": "地产", "liquidity": "中"},
            "515220.SS": {"name": "煤炭ETF", "category": "能源", "liquidity": "中"},
        },
        "跨境ETF": {
            "513050.SS": {"name": "中概互联网ETF", "category": "跨境", "liquidity": "高"},
            "513100.SS": {"name": "纳指ETF", "category": "跨境", "liquidity": "高"},
            "159941.SZ": {"name": "纳指100ETF", "category": "跨境", "liquidity": "中"},
            "510900.SS": {"name": "H股ETF", "category": "跨境", "liquidity": "中"},
        },
    },
    "us": {
        "大盘ETF": {
            "SPY": {"name": "SPDR S&P 500", "category": "大盘", "liquidity": "极高"},
            "VOO": {"name": "Vanguard S&P 500", "category": "大盘", "liquidity": "极高"},
            "IVV": {"name": "iShares Core S&P 500", "category": "大盘", "liquidity": "极高"},
            "VTI": {"name": "Vanguard Total Stock", "category": "大盘", "liquidity": "极高"},
        },
        "科技股ETF": {
            "QQQ": {"name": "Invesco QQQ", "category": "科技", "liquidity": "极高"},
            "VGT": {"name": "Vanguard Info Tech", "category": "科技", "liquidity": "高"},
            "XLK": {"name": "Technology Select", "category": "科技", "liquidity": "高"},
        },
        "小盘ETF": {
            "IWM": {"name": "iShares Russell 2000", "category": "小盘", "liquidity": "极高"},
            "IJR": {"name": "iShares Core S&P Small", "category": "小盘", "liquidity": "高"},
            "VB": {"name": "Vanguard Small-Cap", "category": "小盘", "liquidity": "高"},
        },
        "行业ETF": {
            "XLF": {"name": "Financial Select", "category": "金融", "liquidity": "高"},
            "XLE": {"name": "Energy Select", "category": "能源", "liquidity": "高"},
            "XLI": {"name": "Industrial Select", "category": "工业", "liquidity": "高"},
            "XLV": {"name": "Health Care Select", "category": "医疗", "liquidity": "高"},
            "XLU": {"name": "Utilities Select", "category": "公用", "liquidity": "高"},
            "XLP": {"name": "Consumer Staples", "category": "消费", "liquidity": "高"},
        },
        "债券ETF": {
            "TLT": {"name": "iShares 20+ Treasury", "category": "债券", "liquidity": "高"},
            "IEF": {"name": "iShares 7-10 Treasury", "category": "债券", "liquidity": "高"},
            "AGG": {"name": "iShares Core US Bond", "category": "债券", "liquidity": "高"},
            "BND": {"name": "Vanguard Total Bond", "category": "债券", "liquidity": "高"},
        },
    }
}

RISK_PROFILES = {
    "保守型": {"beta_range": (0.3, 0.8), "desc": "追求稳定，抗跌性强", "color": "#28a745"},
    "稳健型": {"beta_range": (0.8, 1.2), "desc": "平衡风险收益", "color": "#17a2b8"},
    "进取型": {"beta_range": (1.2, 1.8), "desc": "适度承担风险", "color": "#ffc107"},
    "激进型": {"beta_range": (1.5, 2.5), "desc": "追求高收益", "color": "#dc3545"},
}

# ============== 数据缓存类 ==============

class DataCache:
    def __init__(self, cache_dir="./cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_duration = timedelta(hours=6)
    
    def _get_cache_key(self, *args) -> str:
        key_str = "|".join(str(arg) for arg in args)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> str:
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")
    
    def get(self, *args):
        cache_key = self._get_cache_key(*args)
        cache_path = self._get_cache_path(cache_key)
        
        if not os.path.exists(cache_path):
            return None
        
        file_time = datetime.fromtimestamp(os.path.getmtime(cache_path))
        if datetime.now() - file_time > self.cache_duration:
            os.remove(cache_path)
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except:
            return None
    
    def set(self, data, *args):
        cache_key = self._get_cache_key(*args)
        cache_path = self._get_cache_path(cache_key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"缓存失败: {e}")
    
    def clear(self):
        for file in os.listdir(self.cache_dir):
            if file.endswith('.pkl'):
                os.remove(os.path.join(self.cache_dir, file))

cache = DataCache()

# ============== 主题应用函数 ==============

def get_current_theme():
    theme_name = st.session_state.get('theme', '默认亮色')
    if theme_name not in THEMES:
        theme_name = '默认亮色'
    return THEMES[theme_name]

def apply_theme_css(theme):
    css = f"""
    <style>
        .stApp {{
            background-color: {theme['bg_color']};
        }}
        
        section[data-testid="stSidebar"] {{
            background-color: {theme['sidebar_bg']};
        }}
        
        section[data-testid="stSidebar"] .stMarkdown {{
            color: {theme['text_color']};
        }}
        
        .main-header {{
            font-size: 2.5rem;
            font-weight: bold;
            color: {theme['header_color']};
            text-align: center;
            margin-bottom: 0.5rem;
        }}
        
        .sub-header {{
            font-size: 1.1rem;
            color: {theme['text_color']};
            opacity: 0.7;
            text-align: center;
            margin-bottom: 2rem;
        }}
        
        .stButton>button {{
            width: 100%;
            height: 3rem;
            font-size: 1.1rem;
            font-weight: bold;
            background-color: {theme['button_color']};
            color: white;
            border: none;
            border-radius: 5px;
            transition: all 0.3s ease;
        }}
        
        .stButton>button:hover {{
            background-color: {theme['button_hover']};
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }}
        
        .stSlider {{
            background-color: {theme['card_bg']};
            padding: 10px;
            border-radius: 5px;
        }}
        
        .stTextInput>div>div>input, .stTextArea textarea {{
            background-color: {theme['card_bg']};
            color: {theme['text_color']};
            border: 1px solid {theme['border_color']};
        }}
        
        .stSelectbox>div>div {{
            background-color: {theme['card_bg']};
            color: {theme['text_color']};
        }}
        
        .streamlit-expanderHeader {{
            background-color: {theme['sidebar_bg']};
            color: {theme['text_color']};
            border: 1px solid {theme['border_color']};
        }}
        
        .beta-suggestion {{
            background-color: {theme['info_bg']};
            color: {theme['text_color']};
            padding: 10px;
            border-radius: 5px;
            margin-top: 5px;
            font-size: 0.9rem;
            border-left: 3px solid {theme['accent_color']};
        }}
        
        .stDataFrame {{
            background-color: {theme['card_bg']};
        }}
        
        [data-testid="stMetricValue"] {{
            color: {theme['accent_color']};
            font-weight: bold;
        }}
        
        hr {{
            border-color: {theme['border_color']};
        }}
        
        .stAlert {{
            background-color: {theme['info_bg']};
            color: {theme['text_color']};
            border-left: 3px solid {theme['accent_color']};
        }}
        
        .stRadio > label {{
            color: {theme['text_color']};
        }}
        
        .stTabs [data-baseweb="tab-list"] {{
            background-color: {theme['sidebar_bg']};
        }}
        
        .stTabs [data-baseweb="tab"] {{
            color: {theme['text_color']};
        }}
        
        .stTabs [aria-selected="true"] {{
            background-color: {theme['accent_color']};
            color: white;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def create_chart_theme(theme):
    return {
        'layout': {
            'paper_bgcolor': 'rgba(0,0,0,0)',
            'plot_bgcolor': 'rgba(0,0,0,0)',
            'font': {'color': theme['text_color']},
            'title': {'font': {'color': theme['header_color']}},
            'xaxis': {
                'gridcolor': theme['grid_color'],
                'linecolor': theme['grid_color'],
                'tickfont': {'color': theme['text_color']},
                'title': {'font': {'color': theme['text_color']}}
            },
            'yaxis': {
                'gridcolor': theme['grid_color'],
                'linecolor': theme['grid_color'],
                'tickfont': {'color': theme['text_color']},
                'title': {'font': {'color': theme['text_color']}}
            },
            'legend': {
                'font': {'color': theme['text_color']},
                'bgcolor': 'rgba(0,0,0,0)'
            }
        },
        'colors': theme['chart_colors']
    }

# ============== 初始化页面配置 ==============

st.set_page_config(
    page_title="Beta Portfolio Visualizer Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============== 主题初始化 ==============

if 'theme' not in st.session_state:
    st.session_state['theme'] = '默认亮色'

current_theme = get_current_theme()
apply_theme_css(current_theme)

# ============== 侧边栏界面 ==============

with st.sidebar:
    st.header("⚙️ 参数配置")
    
    # ===== 主题设置 =====
    st.markdown("---")
    st.subheader("🎨 主题设置")
    
    theme_options = list(THEMES.keys()) + ["🎨 自定义主题"]
    selected_theme = st.selectbox(
        "选择主题",
        options=theme_options,
        index=theme_options.index(st.session_state['theme']) if st.session_state['theme'] in theme_options else 0
    )
    
    if selected_theme != st.session_state.get('theme'):
        if selected_theme == "🎨 自定义主题":
            st.session_state['show_custom_theme'] = True
        else:
            st.session_state['theme'] = selected_theme
            st.session_state['show_custom_theme'] = False
            st.rerun()
    
    if st.session_state.get('show_custom_theme', False):
        st.markdown("---")
        st.markdown("**自定义主题**")
        
        custom_name = st.text_input("名称", value="我的主题")
        custom_primary = st.color_picker("主色调", value="#1f77b4")
        custom_bg = st.color_picker("背景色", value="#ffffff")
        custom_text = st.color_picker("文字色", value="#262730")
        
        if st.button("✅ 应用", use_container_width=True):
            custom_theme = {
                "name": custom_name,
                "bg_color": custom_bg,
                "sidebar_bg": custom_bg,
                "text_color": custom_text,
                "header_color": custom_primary,
                "button_color": custom_primary,
                "button_hover": custom_primary + "dd",
                "accent_color": custom_primary,
                "success_color": "#28a745",
                "warning_color": "#ffc107",
                "danger_color": "#dc3545",
                "info_bg": custom_bg,
                "border_color": custom_text + "30",
                "card_bg": custom_bg,
                "chart_colors": [custom_primary, "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
                "grid_color": custom_text + "20",
                "is_dark": False
            }
            THEMES[custom_name] = custom_theme
            st.session_state['theme'] = custom_name
            st.session_state['show_custom_theme'] = False
            st.rerun()
    
    # ===== 指数选择 =====
    st.markdown("---")
    st.subheader("📈 选择指数")
    
    market_filter = st.radio(
        "市场",
        ["全部", "A股", "美股"],
        horizontal=True
    )
    
    if market_filter == "A股":
        filtered_indices = {k: v for k, v in INDEX_CONFIG.items() if v["market"] == "a_share"}
    elif market_filter == "美股":
        filtered_indices = {k: v for k, v in INDEX_CONFIG.items() if v["market"] == "us"}
    else:
        filtered_indices = INDEX_CONFIG
    
    selected_index_display = st.selectbox(
        "指数",
        options=list(filtered_indices.keys()),
        index=0
    )
    
    index_info = filtered_indices[selected_index_display]
    index_code = index_info["code"]
    market_type = index_info["market"]
    
    st.info(f"**{index_code}** | {index_info['desc']}")
    
    # ===== 风险偏好 =====
    st.subheader("🎯 风险偏好")
    
    risk_profile = st.selectbox(
        "风险偏好",
        options=list(RISK_PROFILES.keys()),
        index=1
    )
    
    risk_info = RISK_PROFILES[risk_profile]
    beta_min, beta_max = risk_info["beta_range"]
    
    st.markdown(f"""
    <div class='beta-suggestion'>
        💡 建议Beta: <b>{beta_min}-{beta_max}</b><br>
        <small>{risk_info['desc']}</small>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("**目标Beta**")
    target_beta = st.slider(
        "beta",
        min_value=0.0,
        max_value=3.0,
        value=(beta_min + beta_max) / 2,
        step=0.05,
        label_visibility="collapsed"
    )
    
    st.markdown(f"<div style='text-align: center; font-size: 1.5rem; color: {risk_info['color']}; font-weight: bold;'>{target_beta:.2f}</div>", 
                unsafe_allow_html=True)
    
    use_range = st.checkbox("使用Beta范围优化", value=False)
    if use_range:
        target_range = st.slider(
            "Beta范围",
            min_value=0.0,
            max_value=3.0,
            value=(target_beta - 0.2, target_beta + 0.2),
            step=0.1
        )
    
    # ===== 标的资产 =====
    st.subheader("📋 标的资产")
    
    asset_input_method = st.radio(
        "输入方式",
        ["从库中选择", "自定义输入"],
        horizontal=True
    )
    
    selected_assets = []
    
    if asset_input_method == "从库中选择":
        library = ASSET_LIBRARY.get(market_type, {})
        
        categories = list(library.keys())
        selected_categories = st.multiselect(
            "类别",
            options=categories,
            default=categories[:2] if categories else []
        )
        
        liquidity_filter = st.selectbox(
            "流动性",
            ["全部", "高流动性", "中高流动性"]
        )
        
        asset_options = []
        for cat in selected_categories:
            for code, info in library.get(cat, {}).items():
                if liquidity_filter == "高流动性" and info["liquidity"] != "极高":
                    continue
                if liquidity_filter == "中高流动性" and info["liquidity"] in ["低", "中"]:
                    continue
                
                label = f"{code} - {info['name']} [{info['category']}]"
                asset_options.append((code, label, info))
        
        selected_labels = st.multiselect(
            "标的",
            options=[opt[1] for opt in asset_options],
            default=[asset_options[i][1] for i in range(min(5, len(asset_options)))] if asset_options else []
        )
        
        selected_assets = [opt[0] for opt in asset_options if opt[1] in selected_labels]
    
    else:
        default_text = "SPY, QQQ, VTI, IWM" if market_type == "us" else "510300.SS, 510500.SS, 159915.SZ"
        custom_input = st.text_area(
            "代码（逗号分隔）",
            value=default_text,
            height=100
        )
        selected_assets = [s.strip() for s in custom_input.split(",") if s.strip()]
    
    st.caption(f"已选择 {len(selected_assets)} 个标的")
    
    # ===== 高级选项 =====
    with st.expander("🔧 高级选项"):
        opt_method = st.selectbox(
            "优化算法",
            ["least_squares (最小二乘法)", "linear_programming (线性规划)", "min_variance (最小方差)"]
        )
        opt_method = opt_method.split(" ")[0]
        
        allow_short = st.checkbox("允许做空", value=False)
        
        max_weight = st.slider(
            "最大权重 (%)",
            min_value=10,
            max_value=100,
            value=60,
            step=5
        )
        max_weight = max_weight / 100
        
        min_weight = st.slider(
            "最小权重 (%)",
            min_value=0,
            max_value=20,
            value=0,
            step=1
        )
        min_weight = min_weight / 100 if min_weight > 0 else None
        
        period = st.selectbox(
            "数据周期",
            ["6mo (6个月)", "1y (1年)", "2y (2年)"],
            index=1
        )
        period = period.split(" ")[0]
    
    # 生成按钮
    st.markdown("---")
    can_generate = len(selected_assets) >= 2
    
    if can_generate:
        generate_btn = st.button("🚀 生成组合", type="primary", use_container_width=True)
    else:
        st.warning("请至少选择2个标的")
        generate_btn = False
    
    # 缓存控制
    col_cache1, col_cache2 = st.columns(2)
    with col_cache1:
        if st.button("🗑️ 清除缓存", use_container_width=True):
            cache.clear()
            st.success("已清除")
    with col_cache2:
        st.caption(f"缓存: {len(os.listdir('./cache')) if os.path.exists('./cache') else 0}")
    
    # 帮助按钮 - 移至侧边栏底部
    st.markdown("---")
    if st.button("❓ Beta是什么？", use_container_width=True):
        st.session_state['show_help'] = True

# ============== 主页面 ==============

# 标题
st.markdown(f'<h1 class="main-header">📊 Beta Portfolio Visualizer Pro</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-header">智能Beta组合生成器 | 自动优化 | 实时分析 | 主题: {current_theme["name"]}</p>', unsafe_allow_html=True)

if st.session_state.get('show_help'):
    with st.expander("📖 Beta概念说明", expanded=True):
        st.markdown("""
        **Beta（贝塔系数）** 衡量投资组合相对于市场的波动程度：
        
        | Beta值 | 含义 | 风险等级 | 适用场景 |
        |-------|------|---------|---------|
        | 0.0-0.5 | 低波动，防御型 | 🟢 保守 | 熊市、避险 |
        | 0.5-1.0 | 低于市场波动 | 🟢 稳健 | 震荡市 |
        | 1.0 | 与市场同步 | 🔵 中性 | 基准参考 |
        | 1.0-1.5 | 高于市场波动 | 🟡 进取 | 牛市 |
        | 1.5-2.0 | 高波动 | 🔴 激进 | 强势牛市 |
        """)
        if st.button("关闭"):
            st.session_state['show_help'] = False
            st.rerun()

# ============== 核心功能函数 ==============

@st.cache_data(ttl=3600)
def fetch_data_cached(index_code: str, assets: tuple, period: str, market_type: str):
    cache_key = (index_code, assets, period, market_type)
    cached_data = cache.get(*cache_key)
    if cached_data:
        return cached_data
    
    if market_type == "a_share":
        fetcher = AShareDataFetcher(period=period)
    else:
        fetcher = DataFetcher(period=period)
    
    index_prices = fetcher.get_index_data(index_code)
    index_returns = fetcher.calculate_returns(index_prices)
    
    asset_prices, valid_assets = fetcher.get_assets_data(list(assets))
    asset_returns = fetcher.calculate_returns(asset_prices)
    
    aligned_data = pd.concat([asset_returns, index_returns], axis=1).dropna()
    
    result = {
        'asset_returns': aligned_data.iloc[:, :-1],
        'index_returns': aligned_data.iloc[:, -1],
        'index_prices': index_prices,
        'asset_prices': asset_prices,
        'valid_assets': valid_assets,
        'data_points': len(aligned_data)
    }
    
    cache.set(result, *cache_key)
    return result

def apply_chart_theme(fig, theme):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color=theme['text_color'],
        title_font_color=theme['header_color'],
        legend_font_color=theme['text_color']
    )
    fig.update_xaxes(gridcolor=theme['grid_color'], linecolor=theme['grid_color'])
    fig.update_yaxes(gridcolor=theme['grid_color'], linecolor=theme['grid_color'])
    return fig

def generate_portfolio():
    progress_bar = st.progress(0)
    status_placeholder = st.empty()
    
    try:
        status_placeholder.info("⏳ 正在获取数据...")
        progress_bar.progress(10)
        
        data = fetch_data_cached(index_code, tuple(selected_assets), period, market_type)
        
        if data['data_points'] < 30:
            raise ValueError(f"有效数据点不足（仅{data['data_points']}天）")
        
        progress_bar.progress(40)
        status_placeholder.success(f"✅ 数据获取完成: {data['data_points']} 个交易日")
        
        status_placeholder.info("⏳ 正在计算Beta值...")
        progress_bar.progress(55)
        
        beta_calc = BetaCalculator()
        betas = beta_calc.calculate_all_betas(data['asset_returns'], data['index_returns'])
        
        if not betas:
            raise ValueError("无法计算Beta值")
        
        progress_bar.progress(70)
        
        status_placeholder.info("⏳ 正在优化组合...")
        
        optimizer = PortfolioOptimizer(allow_short=allow_short, max_weight=max_weight)
        
        if use_range:
            opt_result = optimizer.optimize_beta_range(
                betas, target_range, asset_returns=data['asset_returns'].values
            )
        else:
            opt_result = optimizer.optimize(
                betas, target_beta, asset_returns=data['asset_returns'].values, method=opt_method
            )
        
        progress_bar.progress(85)
        
        weights = opt_result['weights']
        weights_array = np.array([opt_result['all_weights'].get(asset, 0) 
                                  for asset in data['asset_returns'].columns])
        portfolio_returns = np.dot(data['asset_returns'].values, weights_array)
        
        actual_beta = beta_calc.calculate_portfolio_beta(weights, betas)
        metrics = beta_calc.calculate_additional_metrics(
            pd.Series(portfolio_returns, index=data['asset_returns'].index),
            data['index_returns']
        )
        
        progress_bar.progress(100)
        status_placeholder.success("✅ 组合生成完成！")
        
        if 'portfolio_history' not in st.session_state:
            st.session_state['portfolio_history'] = []
        
        st.session_state['portfolio_history'].append({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'index': index_code,
            'target_beta': target_beta,
            'actual_beta': actual_beta,
            'assets': list(weights.keys())
        })
        
        return {
            **data,
            'betas': betas,
            'weights': weights,
            'all_weights': opt_result['all_weights'],
            'actual_beta': actual_beta,
            'metrics': metrics,
            'portfolio_returns': portfolio_returns,
            'optimization': opt_result
        }
        
    except Exception as e:
        status_placeholder.error(f"❌ 错误: {str(e)}")
        return None
    finally:
        progress_bar.empty()

# ============== 结果显示 ==============

if generate_btn and 'generate_btn' in locals():
    with st.spinner("生成组合中..."):
        result = generate_portfolio()
    
    if result:
        st.session_state['result'] = result
        st.balloons()

if 'result' in st.session_state:
    result = st.session_state['result']
    
    # 概览
    st.markdown("---")
    st.subheader("📊 组合概览")
    
    cols = st.columns(5)
    with cols[0]:
        st.metric("基准指数", index_code)
    with cols[1]:
        st.metric("目标Beta", f"{target_beta:.2f}")
    with cols[2]:
        diff = abs(result['actual_beta'] - target_beta)
        st.metric("实际Beta", f"{result['actual_beta']:.3f}", f"偏差 {diff:.3f}")
    with cols[3]:
        st.metric("年化波动率", f"{result['metrics']['asset_volatility']:.1%}")
    with cols[4]:
        st.metric("夏普比率", f"{result['metrics']['sharpe_ratio']:.3f}")
    
    # 组合详情
    st.markdown("---")
    st.subheader("📋 组合详情")
    
    portfolio_data = []
    for asset, weight in sorted(result['weights'].items(), key=lambda x: -abs(x[1])):
        if abs(weight) >= 0.001:
            asset_info = None
            for lib in ASSET_LIBRARY.get(market_type, {}).values():
                if asset in lib:
                    asset_info = lib[asset]
                    break
            
            portfolio_data.append({
                '代码': asset,
                '名称': asset_info['name'] if asset_info else asset,
                '类别': asset_info['category'] if asset_info else '-',
                '权重': weight,
                '权重(%)': f"{weight:.2%}",
                'Beta': result['betas'][asset],
                'Beta贡献': weight * result['betas'][asset]
            })
    
    portfolio_df = pd.DataFrame(portfolio_data)
    
    if not portfolio_df.empty:
        col_left, col_right = st.columns([3, 2])
        
        with col_left:
            formatted_df = portfolio_df[['代码', '名称', '类别', '权重(%)', 'Beta', 'Beta贡献']].copy()
            
            st.dataframe(
                formatted_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "代码": st.column_config.TextColumn("代码"),
                    "名称": st.column_config.TextColumn("名称"),
                    "类别": st.column_config.TextColumn("类别"),
                    "权重(%)": st.column_config.TextColumn("权重"),
                    "Beta": st.column_config.NumberColumn("Beta", format="%.3f"),
                    "Beta贡献": st.column_config.NumberColumn("Beta贡献", format="%.3f"),
                }
            )
            
            col_dl1, col_dl2, col_dl3 = st.columns(3)
            with col_dl1:
                csv = portfolio_df.to_csv(index=False)
                st.download_button("📥 CSV", csv, f"portfolio_{index_code}.csv", "text/csv", use_container_width=True)
            with col_dl2:
                json_str = portfolio_df.to_json(orient='records')
                st.download_button("📥 JSON", json_str, f"portfolio_{index_code}.json", "application/json", use_container_width=True)
            with col_dl3:
                buffer = io.BytesIO()
                portfolio_df.to_excel(buffer, index=False)
                st.download_button("📥 Excel", buffer, f"portfolio_{index_code}.xlsx",
                                  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
        
        with col_right:
            fig_pie = px.pie(
                portfolio_df,
                values='权重',
                names='名称',
                title="权重分配",
                hole=0.4,
                hover_data=['代码', 'Beta'],
                color_discrete_sequence=current_theme['chart_colors']
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie.update_layout(height=400, showlegend=False)
            fig_pie = apply_chart_theme(fig_pie, current_theme)
            st.plotly_chart(fig_pie, use_container_width=True)
    
    # 可视化
    st.markdown("---")
    st.subheader("📈 可视化分析")
    
    col_export1, col_export2 = st.columns([2, 5])
    with col_export1:
        if st.button("📷 导出图表", use_container_width=True):
            st.session_state['export_charts'] = True
    
    tabs = st.tabs(["Beta对比", "累计收益", "滚动Beta", "风险分析", "策略回测"])
    
    with tabs[0]:
        beta_df = pd.DataFrame({
            'Asset': list(result['betas'].keys()),
            'Beta': list(result['betas'].values()),
            'InPortfolio': [1 if result['weights'].get(asset, 0) >= 0.001 else 0 
                           for asset in result['betas'].keys()]
        })
        
        selected_color = current_theme['chart_colors'][0]
        unselected_color = current_theme['grid_color']
        colors = [selected_color if ip else unselected_color for ip in beta_df['InPortfolio']]
        
        fig_beta = go.Figure()
        fig_beta.add_trace(go.Bar(
            x=beta_df['Asset'], y=beta_df['Beta'], marker_color=colors,
            text=[f"{b:.2f}" for b in beta_df['Beta']], textposition='auto'
        ))
        
        fig_beta.add_hline(y=target_beta, line_dash="dash", line_color=current_theme['success_color'])
        fig_beta.add_hline(y=result['actual_beta'], line_dash="solid", line_color=current_theme['danger_color'])
        fig_beta.add_hline(y=1.0, line_dash="dot", line_color=current_theme['text_color'])
        
        fig_beta.update_layout(title="标的Beta值对比", height=450, showlegend=False)
        fig_beta = apply_chart_theme(fig_beta, current_theme)
        st.plotly_chart(fig_beta, use_container_width=True)
    
    with tabs[1]:
        port_cum = (1 + pd.Series(result['portfolio_returns'], index=result['asset_returns'].index)).cumprod()
        idx_cum = (1 + result['index_returns']).cumprod()
        
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(x=port_cum.index, y=(port_cum.values-1)*100,
                                    mode='lines', name='组合', line=dict(color=current_theme['chart_colors'][0], width=2)))
        fig_cum.add_trace(go.Scatter(x=idx_cum.index, y=(idx_cum.values-1)*100,
                                    mode='lines', name=index_code, line=dict(color=current_theme['chart_colors'][1], width=2)))
        fig_cum.update_layout(title="累计收益对比 (%)", xaxis_title="日期", yaxis_title="收益率 (%)", height=450)
        fig_cum = apply_chart_theme(fig_cum, current_theme)
        st.plotly_chart(fig_cum, use_container_width=True)
        
        excess = ((port_cum.iloc[-1] - 1) - (idx_cum.iloc[-1] - 1)) * 100
        st.metric("超额收益", f"{excess:.2f}%", delta="跑赢指数" if excess > 0 else "跑输指数")
    
    with tabs[2]:
        window = 63
        rolling_betas, dates = [], []
        
        for i in range(window, len(result['portfolio_returns']) + 1):
            p_window = result['portfolio_returns'][i-window:i]
            i_window = result['index_returns'].iloc[i-window:i]
            if len(p_window) == len(i_window) and len(p_window) > 10:
                cov = np.cov(p_window, i_window)[0, 1]
                var = np.var(i_window, ddof=1)
                if var > 0:
                    rolling_betas.append(cov / var)
                    dates.append(result['asset_returns'].index[i-1])
        
        if rolling_betas:
            fig_roll = go.Figure()
            # Convert hex color to rgba for fillcolor
            fill_color_hex = current_theme['chart_colors'][4]
            fill_color_rgba = f"rgba({int(fill_color_hex[1:3], 16)}, {int(fill_color_hex[3:5], 16)}, {int(fill_color_hex[5:7], 16)}, 0.15)"
            fig_roll.add_trace(go.Scatter(x=dates, y=rolling_betas, mode='lines',
                                         line=dict(color=current_theme['chart_colors'][4], width=2),
                                         fill='tonexty', fillcolor=fill_color_rgba))
            fig_roll.add_hline(y=target_beta, line_dash="dash", line_color=current_theme['success_color'])
            fig_roll.add_hline(y=1.0, line_dash="dot", line_color=current_theme['text_color'])
            fig_roll.add_hline(y=np.mean(rolling_betas), line_dash="dash", 
                              line_color=current_theme['chart_colors'][1])
            fig_roll.update_layout(title="63日滚动Beta", xaxis_title="日期", yaxis_title="Beta", height=450)
            fig_roll = apply_chart_theme(fig_roll, current_theme)
            st.plotly_chart(fig_roll, use_container_width=True)
    
    with tabs[3]:
        col1, col2 = st.columns(2)
        with col1:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=result['portfolio_returns'], nbinsx=50,
                                           marker_color=current_theme['chart_colors'][0], opacity=0.7,
                                           histnorm='probability density', name='组合'))
            fig_dist.add_trace(go.Histogram(x=result['index_returns'], nbinsx=50,
                                           marker_color=current_theme['chart_colors'][1], opacity=0.7,
                                           histnorm='probability density', name='指数'))
            fig_dist.update_layout(title="收益率分布", barmode='overlay', height=400)
            fig_dist = apply_chart_theme(fig_dist, current_theme)
            st.plotly_chart(fig_dist, use_container_width=True)
        
        with col2:
            aligned = pd.concat([
                pd.Series(result['portfolio_returns'], index=result['index_returns'].index),
                result['index_returns']
            ], axis=1).dropna()
            
            fig_scatter = px.scatter(x=aligned.iloc[:, 1], y=aligned.iloc[:, 0],
                                    trendline="ols", title="组合收益 vs 指数收益", opacity=0.5,
                                    color_discrete_sequence=[current_theme['chart_colors'][0]])
            fig_scatter.update_layout(height=400)
            fig_scatter = apply_chart_theme(fig_scatter, current_theme)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
            corr = np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
            st.success(f"📊 相关系数: {corr:.3f} | R²: {corr**2:.3f}")
    
    with tabs[4]:
        port_returns = pd.Series(result['portfolio_returns'], index=result['asset_returns'].index)
        # 处理时区问题 - 确保索引是 tz-naive
        if port_returns.index.tz is not None:
            port_returns.index = port_returns.index.tz_localize(None)
        monthly_returns = port_returns.resample('M').agg(lambda x: (1 + x).prod() - 1)
        
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            positive_months = (monthly_returns > 0).sum()
            st.metric("盈利月数", f"{positive_months}/{len(monthly_returns)}", 
                     f"{positive_months/len(monthly_returns):.1%}")
        with col_b2:
            st.metric("最大月收益", f"{monthly_returns.max():.2%}")
        with col_b3:
            st.metric("最大月亏损", f"{monthly_returns.min():.2%}")
        
        fig_monthly = go.Figure()
        bar_colors = [current_theme['success_color'] if x > 0 else current_theme['danger_color'] 
                     for x in monthly_returns.values]
        fig_monthly.add_trace(go.Bar(x=monthly_returns.index, y=monthly_returns.values,
                                    marker_color=bar_colors))
        fig_monthly.update_layout(title="月度收益", xaxis_title="月份", yaxis_title="收益率",
                                 height=350, showlegend=False)
        fig_monthly = apply_chart_theme(fig_monthly, current_theme)
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    # 统计指标
    st.markdown("---")
    st.subheader("📋 详细统计指标")
    
    stats_data = {
        "指标": ["年化收益率", "年化波动率", "Beta", "Alpha", "R²", "夏普比率", "胜率"],
        "组合": [
            f"{result['metrics']['asset_annual_return']:.2%}",
            f"{result['metrics']['asset_volatility']:.2%}",
            f"{result['metrics']['beta']:.3f}",
            f"{result['metrics']['alpha']:.3f}",
            f"{result['metrics']['r_squared']:.3f}",
            f"{result['metrics']['sharpe_ratio']:.3f}",
            f"{(result['portfolio_returns'] > 0).mean():.1%}"
        ],
        "指数": [
            f"{result['metrics']['index_annual_return']:.2%}",
            f"{result['metrics']['index_volatility']:.2%}",
            "1.000",
            "0.000",
            "1.000",
            f"{result['metrics']['index_annual_return']/result['metrics']['index_volatility']:.3f}" if result['metrics']['index_volatility'] > 0 else "N/A",
            f"{(result['index_returns'] > 0).mean():.1%}"
        ]
    }
    st.table(pd.DataFrame(stats_data))

else:
    # 欢迎页面
    st.info("👈 请在左侧配置参数，点击 **生成组合** 按钮")
    
    st.markdown("""
    ### 🚀 快速开始指南
    
    1. **选择主题** - 在左侧选择喜欢的主题风格
    2. **选择指数** - 从下拉菜单选择A股或美股指数
    3. **设置风险偏好** - 选择保守/稳健/进取/激进
    4. **选择标的** - 从资产库选择ETF或自定义输入
    5. **点击生成** - 获取最优权重组合
    
    ### 📊 输出内容
    - ✅ 组合权重表（支持CSV/JSON/Excel导出）
    - 📈 5类可视化图表
    - 📋 完整统计指标
    """)
    
    # 历史记录
    if 'portfolio_history' in st.session_state and st.session_state['portfolio_history']:
        st.markdown("---")
        st.subheader("🕐 历史记录")
        history_df = pd.DataFrame(st.session_state['portfolio_history'][-5:])
        history_df = history_df.iloc[::-1]
        st.dataframe(history_df, use_container_width=True, hide_index=True)

# 页脚
st.markdown(f"""
<div style='text-align: center; color: {current_theme['text_color']}60; font-size: 0.85rem; padding: 20px;'>
    📊 Beta Portfolio Visualizer Pro | 主题: {current_theme['name']} | 
    支持指数: 沪深300 | 上证指数 | 创业板指 | 标普500 | 纳斯达克100
</div>
""", unsafe_allow_html=True)