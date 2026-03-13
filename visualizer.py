"""
可视化模块 - 生成组合分析图表
"""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class PortfolioVisualizer:
    """组合可视化器"""
    
    def __init__(self, style='seaborn-v0_8'):
        """初始化可视化器"""
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
    
    def plot_beta_comparison(self, betas, target_beta, weights, save_path=None):
        """
        绘制标的Beta与目标Beta对比图
        
        Args:
            betas: dict，标的Beta值
            target_beta: 目标Beta
            weights: dict，标的权重
            save_path: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 图1: Beta值对比
        assets = list(betas.keys())
        beta_values = [betas[a] for a in assets]
        weight_values = [weights.get(a, 0) for a in assets]
        
        colors = ['green' if b < target_beta else 'red' for b in beta_values]
        
        x_pos = np.arange(len(assets))
        bars = ax1.bar(x_pos, beta_values, color=colors, alpha=0.7)
        ax1.axhline(y=target_beta, color='blue', linestyle='--', linewidth=2, label=f'Target Beta: {target_beta}')
        ax1.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5, label='Market Beta = 1')
        ax1.set_xlabel('Assets')
        ax1.set_ylabel('Beta')
        ax1.set_title('Individual Asset Betas vs Target')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(assets, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2: 组合权重饼图
        if weights:
            # 过滤掉权重为0的
            non_zero = {k: v for k, v in weights.items() if abs(v) > 0.001}
            if non_zero:
                ax2.pie(non_zero.values(), labels=non_zero.keys(), autopct='%1.1f%%', startangle=90)
                ax2.set_title('Portfolio Allocation')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        return fig
    
    def plot_portfolio_performance(self, portfolio_returns, index_returns, save_path=None):
        """
        绘制组合表现对比图
        
        Args:
            portfolio_returns: 组合每日收益率
            index_returns: 指数每日收益率
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 累计收益图
        ax1 = axes[0, 0]
        port_cum = (1 + portfolio_returns).cumprod()
        idx_cum = (1 + index_returns).cumprod()
        
        ax1.plot(port_cum.index, port_cum.values, label='Portfolio', linewidth=2)
        ax1.plot(idx_cum.index, idx_cum.values, label='Index', linewidth=2, alpha=0.7)
        ax1.set_title('Cumulative Returns')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Cumulative Return')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 滚动Beta
        ax2 = axes[0, 1]
        window = 63
        rolling_betas = []
        dates = []
        
        for i in range(window, len(portfolio_returns) + 1):
            p_window = portfolio_returns.iloc[i-window:i]
            i_window = index_returns.iloc[i-window:i]
            
            aligned = pd.concat([p_window, i_window], axis=1).dropna()
            if len(aligned) > 10:
                cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
                var = np.var(aligned.iloc[:, 1], ddof=1)
                if var > 0:
                    rolling_betas.append(cov / var)
                    dates.append(portfolio_returns.index[i-1])
        
        if rolling_betas:
            ax2.plot(dates, rolling_betas, linewidth=2, color='purple')
            ax2.axhline(y=np.mean(rolling_betas), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(rolling_betas):.2f}')
            ax2.set_title('Rolling Beta (63-day)')
            ax2.set_xlabel('Date')
            ax2.set_ylabel('Beta')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 收益率分布
        ax3 = axes[1, 0]
        ax3.hist(portfolio_returns, bins=50, alpha=0.7, label='Portfolio', density=True)
        ax3.hist(index_returns, bins=50, alpha=0.7, label='Index', density=True)
        ax3.set_title('Return Distribution')
        ax3.set_xlabel('Daily Return')
        ax3.set_ylabel('Density')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 散点图（相关性）
        ax4 = axes[1, 1]
        aligned = pd.concat([portfolio_returns, index_returns], axis=1).dropna()
        ax4.scatter(aligned.iloc[:, 1], aligned.iloc[:, 0], alpha=0.5, s=10)
        
        # 添加回归线
        if len(aligned) > 0:
            z = np.polyfit(aligned.iloc[:, 1], aligned.iloc[:, 0], 1)
            p = np.poly1d(z)
            x_line = np.linspace(aligned.iloc[:, 1].min(), aligned.iloc[:, 1].max(), 100)
            ax4.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
            
            correlation = np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
            ax4.text(0.05, 0.95, f'Corr: {correlation:.3f}', transform=ax4.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax4.set_title('Portfolio vs Index Returns')
        ax4.set_xlabel('Index Return')
        ax4.set_ylabel('Portfolio Return')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        return fig
    
    def plot_efficient_frontier(self, betas, asset_returns, target_beta, save_path=None):
        """
        绘制有效前沿（仅用于两个资产的情况）
        
        Args:
            betas: 标的Beta值
            asset_returns: 资产收益率
            target_beta: 目标Beta
            save_path: 保存路径
        """
        if len(betas) != 2:
            print("有效前沿图仅支持两个资产")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        beta_array = np.array(list(betas.values()))
        asset_names = list(betas.keys())
        
        # 计算组合的预期收益和风险
        weights_range = np.linspace(0, 1, 100)
        portfolio_returns = []
        portfolio_risks = []
        portfolio_betas = []
        
        for w in weights_range:
            weights = np.array([w, 1-w])
            port_return = np.mean(np.dot(asset_returns, weights)) * 252
            port_risk = np.std(np.dot(asset_returns, weights)) * np.sqrt(252)
            port_beta = np.dot(weights, beta_array)
            
            portfolio_returns.append(port_return)
            portfolio_risks.append(port_risk)
            portfolio_betas.append(port_beta)
        
        # 绘制有效前沿
        scatter = ax.scatter(portfolio_risks, portfolio_returns, c=portfolio_betas, 
                           cmap='RdYlGn', s=30, alpha=0.6)
        plt.colorbar(scatter, ax=ax, label='Portfolio Beta')
        
        # 标记目标Beta的位置
        target_idx = np.argmin(np.abs(np.array(portfolio_betas) - target_beta))
        ax.scatter(portfolio_risks[target_idx], portfolio_returns[target_idx], 
                  color='red', s=200, marker='*', label=f'Target Beta ({target_beta})', zorder=5)
        
        # 标记单个资产
        for i, name in enumerate(asset_names):
            ret = np.mean(asset_returns[:, i]) * 252
            risk = np.std(asset_returns[:, i]) * np.sqrt(252)
            ax.scatter(risk, ret, color='blue', s=100, marker='s', label=name, zorder=5)
        
        ax.set_xlabel('Risk (Annualized Volatility)')
        ax.set_ylabel('Expected Return (Annualized)')
        ax.set_title('Efficient Frontier with Beta Color Coding')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig