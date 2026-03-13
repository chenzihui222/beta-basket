#!/bin/bash

# Beta Portfolio Visualizer 启动脚本
# Beta投资组合可视化平台启动脚本

echo "🚀 Beta Portfolio Visualizer"
echo "=============================="
echo ""

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "❌ 错误: 未找到 Python3，请先安装 Python 3.7+"
    exit 1
fi

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "📦 创建虚拟环境..."
    python3 -m venv venv
fi

# 激活虚拟环境
echo "🔄 激活虚拟环境..."
source venv/bin/activate

# 安装依赖
echo "📥 安装依赖..."
pip install -q --upgrade pip
pip install -q -r requirements_web.txt

# 启动应用
echo ""
echo "✅ 启动 Web 应用..."
echo "📱 请在浏览器中打开: http://localhost:8501"
echo ""
streamlit run app.py