"""
Beta计算模块 - 计算标的相对于指数的Beta值
"""
import numpy as np
import pandas as pd
from scipy import stats


class BetaCalculator:
    """Beta值计算器"""
    
    def __init__(self, risk_free_rate=0.0):
        """
        初始化Beta计算器
        
        Args:
            risk_free_rate: 无风险利率（年化），默认为0
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate_single_beta(self, asset_returns, index_returns, method='linear'):
        """
        计算单个标的的Beta值
        
        Args:
            asset_returns: 标的每日收益率
            index_returns: 指数每日收益率
            method: 计算方法 ('linear', 'rolling', 'exponential')
            
        Returns:
            float: Beta值
        """
        # 确保数据对齐
        aligned_data = pd.concat([asset_returns, index_returns], axis=1).dropna()
        
        if len(aligned_data) < 30:
            raise ValueError("数据点不足，无法计算Beta")
        
        y = aligned_data.iloc[:, 0]  # 标的收益率
        x = aligned_data.iloc[:, 1]  # 指数收益率
        
        if method == 'linear':
            # 简单线性回归：beta = Cov(r_asset, r_index) / Var(r_index)
            covariance = np.cov(y, x)[0, 1]
            index_variance = np.var(x, ddof=1)
            
            if index_variance == 0:
                raise ValueError("指数方差为零，无法计算Beta")
            
            beta = covariance / index_variance
            
        elif method == 'rolling':
            # 使用滚动窗口计算
            window = min(63, len(aligned_data) // 4)  # 约3个月或1/4数据
            rolling_beta = self._calculate_rolling_beta(y, x, window)
            beta = rolling_beta.mean()
            
        elif method == 'exponential':
            # 指数加权Beta
            beta = self._calculate_exponential_beta(y, x)
            
        else:
            raise ValueError(f"未知的计算方法: {method}")
        
        return beta
    
    def calculate_all_betas(self, assets_returns, index_returns, method='linear'):
        """
        计算所有标的的Beta值
        
        Args:
            assets_returns: DataFrame，各标的每日收益率
            index_returns: Series，指数每日收益率
            method: 计算方法
            
        Returns:
            dict: 标的代码到Beta值的映射
        """
        betas = {}
        
        for asset in assets_returns.columns:
            try:
                beta = self.calculate_single_beta(assets_returns[asset], index_returns, method)
                betas[asset] = beta
                print(f"{asset}: Beta = {beta:.4f}")
            except Exception as e:
                print(f"计算 {asset} 的Beta失败: {e}")
                continue
        
        return betas
    
    def calculate_rolling_beta_series(self, asset_returns, index_returns, window=63):
        """
        计算Beta的时间序列（用于可视化）
        
        Args:
            asset_returns: 标的每日收益率
            index_returns: 指数每日收益率
            window: 滚动窗口大小（交易日）
            
        Returns:
            pandas.Series: Beta的时间序列
        """
        aligned_data = pd.concat([asset_returns, index_returns], axis=1).dropna()
        y = aligned_data.iloc[:, 0]
        x = aligned_data.iloc[:, 1]
        
        rolling_betas = []
        dates = []
        
        for i in range(window, len(aligned_data) + 1):
            y_window = y.iloc[i-window:i]
            x_window = x.iloc[i-window:i]
            
            covariance = np.cov(y_window, x_window)[0, 1]
            index_variance = np.var(x_window, ddof=1)
            
            if index_variance > 0:
                beta = covariance / index_variance
                rolling_betas.append(beta)
                dates.append(aligned_data.index[i-1])
        
        return pd.Series(rolling_betas, index=dates)
    
    def calculate_portfolio_beta(self, weights, betas):
        """
        计算组合Beta值
        
        Args:
            weights: dict或array，标的权重
            betas: dict或array，标的Beta值
            
        Returns:
            float: 组合Beta
        """
        if isinstance(weights, dict) and isinstance(betas, dict):
            portfolio_beta = sum(weights[asset] * betas[asset] 
                               for asset in weights if asset in betas)
        else:
            portfolio_beta = np.dot(weights, betas)
        
        return portfolio_beta
    
    def _calculate_rolling_beta(self, y, x, window):
        """计算滚动Beta序列"""
        betas = []
        for i in range(window, len(y) + 1):
            y_window = y.iloc[i-window:i]
            x_window = x.iloc[i-window:i]
            
            covariance = np.cov(y_window, x_window)[0, 1]
            index_variance = np.var(x_window, ddof=1)
            
            if index_variance > 0:
                beta = covariance / index_variance
                betas.append(beta)
        
        return pd.Series(betas)
    
    def _calculate_exponential_beta(self, y, x, span=63):
        """使用指数加权计算Beta"""
        # 计算指数加权协方差和方差
        cov = y.ewm(span=span).cov(x).iloc[-1]
        var = x.ewm(span=span).var().iloc[-1]
        
        return cov / var if var > 0 else 1.0
    
    def calculate_additional_metrics(self, asset_returns, index_returns):
        """
        计算额外的风险指标
        
        Returns:
            dict: 包含alpha、R²、相关系数等指标
        """
        aligned_data = pd.concat([asset_returns, index_returns], axis=1).dropna()
        y = aligned_data.iloc[:, 0]
        x = aligned_data.iloc[:, 1]
        
        # 线性回归
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        # 年化波动率
        asset_volatility = y.std() * np.sqrt(252)
        index_volatility = x.std() * np.sqrt(252)
        
        # 年化收益率
        asset_annual_return = y.mean() * 252
        index_annual_return = x.mean() * 252
        
        # Alpha（年化）
        alpha = intercept * 252
        
        return {
            'beta': slope,
            'alpha': alpha,
            'r_squared': r_value ** 2,
            'correlation': r_value,
            'p_value': p_value,
            'asset_volatility': asset_volatility,
            'index_volatility': index_volatility,
            'asset_annual_return': asset_annual_return,
            'index_annual_return': index_annual_return,
            'sharpe_ratio': asset_annual_return / asset_volatility if asset_volatility > 0 else 0
        }