#!/bin/bash
# 网络访问设置脚本

echo "🔧 Beta Portfolio 网络访问配置"
echo "================================"
echo ""

# 检查当前监听状态
echo "📊 当前端口监听状态："
ss -tlnp | grep 8501 || netstat -tlnp | grep 8501
echo ""

# 检查公网IP
echo "🌐 公网IP地址："
curl -s ifconfig.me
echo ":8501"
echo ""

# 尝试开放端口（可能需要sudo）
echo "🔓 尝试开放8501端口..."
if command -v ufw &> /dev/null; then
    sudo ufw allow 8501/tcp 2>/dev/null && echo "✅ ufw防火墙: 端口已开放" || echo "⚠️ ufw: 需要sudo权限或已开放"
fi

if command -v firewall-cmd &> /dev/null; then
    sudo firewall-cmd --permanent --add-port=8501/tcp 2>/dev/null
    sudo firewall-cmd --reload 2>/dev/null
    echo "✅ firewalld: 端口已开放" || echo "⚠️ firewalld: 需要sudo权限"
fi

# iptables（备用）
sudo iptables -A INPUT -p tcp --dport 8501 -j ACCEPT 2>/dev/null && echo "✅ iptables: 规则已添加" || echo "⚠️ iptables: 需要sudo权限"

echo ""
echo "📋 访问地址："
echo "  公网: http://$(curl -s ifconfig.me):8501"
echo "  本地: http://localhost:8501"
echo ""
echo "⚠️ 如果仍然无法访问，请检查："
echo "  1. 云服务器安全组/防火墙规则"
echo "  2. 路由器端口转发（内网环境）"
echo "  3. 公司/学校网络策略"