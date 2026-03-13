"""
组合优化模块 - 求解最优权重以匹配目标Beta
"""
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds


class PortfolioOptimizer:
    """组合优化器"""
    
    def __init__(self, allow_short=False, max_weight=None):
        """
        初始化优化器
        
        Args:
            allow_short: 是否允许做空
            max_weight: 单个标的的最大权重（None表示无限制）
        """
        self.allow_short = allow_short
        self.max_weight = max_weight
    
    def optimize(self, betas, target_beta, asset_returns=None, method='least_squares'):
        """
        优化组合权重以达到目标Beta
        
        Args:
            betas: array或dict，各标的的Beta值
            target_beta: 目标Beta值
            asset_returns: 可选，用于计算波动率进行优化
            method: 优化方法 ('least_squares', 'min_variance', 'max_sharpe')
            
        Returns:
            dict: 优化结果，包含权重、组合Beta等
        """
        # 转换为numpy数组
        if isinstance(betas, dict):
            asset_names = list(betas.keys())
            beta_array = np.array(list(betas.values()))
        else:
            beta_array = np.array(betas)
            asset_names = [f"Asset_{i}" for i in range(len(betas))]
        
        n = len(beta_array)
        
        # 初始权重（等权重）
        initial_weights = np.ones(n) / n
        
        # 设置约束条件
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},  # 权重和为1
            {'type': 'eq', 'fun': lambda w: np.dot(w, beta_array) - target_beta}  # Beta匹配
        ]
        
        # 设置权重边界
        if self.allow_short:
            bounds = Bounds(-1.0, 1.0) if self.max_weight is None else Bounds(-self.max_weight, self.max_weight)
        else:
            bounds = Bounds(0.0, 1.0) if self.max_weight is None else Bounds(0.0, self.max_weight)
        
        # 定义目标函数
        if method == 'least_squares':
            # 最小化权重偏离等权重的程度（分散化）
            target_weights = np.ones(n) / n
            objective = lambda w: np.sum((w - target_weights) ** 2)
            
        elif method == 'min_variance':
            # 最小化组合波动率
            if asset_returns is None:
                raise ValueError("min_variance方法需要提供资产收益率数据")
            cov_matrix = np.cov(asset_returns.T)
            objective = lambda w: np.dot(w.T, np.dot(cov_matrix, w))
            
        elif method == 'max_sharpe':
            # 最大化夏普比率
            if asset_returns is None:
                raise ValueError("max_sharpe方法需要提供资产收益率数据")
            cov_matrix = np.cov(asset_returns.T)
            mean_returns = np.mean(asset_returns, axis=0)
            objective = lambda w: -(np.dot(w, mean_returns) / np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))))
            # 移除Beta约束，改用Beta范围约束
            constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
            
        else:
            raise ValueError(f"未知的优化方法: {method}")
        
        # 执行优化
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'disp': False}
        )
        
        if not result.success:
            print(f"警告: 优化可能未收敛: {result.message}")
        
        # 计算结果
        optimal_weights = result.x
        portfolio_beta = np.dot(optimal_weights, beta_array)
        
        # 过滤掉权重过小的标的（<0.1%）
        significant_weights = {}
        for i, name in enumerate(asset_names):
            if abs(optimal_weights[i]) >= 0.001:
                significant_weights[name] = optimal_weights[i]
        
        # 重新归一化权重
        total_weight = sum(abs(w) for w in significant_weights.values())
        if total_weight > 0:
            significant_weights = {k: v / total_weight for k, v in significant_weights.items()}
        
        result_dict = {
            'weights': significant_weights,
            'all_weights': dict(zip(asset_names, optimal_weights)),
            'portfolio_beta': portfolio_beta,
            'target_beta': target_beta,
            'beta_diff': abs(portfolio_beta - target_beta),
            'optimization_success': result.success,
            'objective_value': result.fun
        }
        
        # 计算组合统计指标
        if asset_returns is not None:
            result_dict.update(self._calculate_portfolio_stats(
                optimal_weights, asset_returns, asset_names
            ))
        
        return result_dict
    
    def optimize_beta_range(self, betas, beta_range, asset_returns=None):
        """
        优化组合使Beta落在目标范围内
        
        Args:
            betas: 标的Beta值
            beta_range: tuple (min_beta, max_beta)
            asset_returns: 可选的资产收益率
            
        Returns:
            dict: 优化结果
        """
        if isinstance(betas, dict):
            asset_names = list(betas.keys())
            beta_array = np.array(list(betas.values()))
        else:
            beta_array = np.array(betas)
            asset_names = [f"Asset_{i}" for i in range(len(betas))]
        
        min_beta, max_beta = beta_range
        n = len(beta_array)
        
        # 初始权重
        initial_weights = np.ones(n) / n
        
        # 约束条件
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},  # 权重和为1
            {'type': 'ineq', 'fun': lambda w: np.dot(w, beta_array) - min_beta},  # Beta >= min
            {'type': 'ineq', 'fun': lambda w: max_beta - np.dot(w, beta_array)}   # Beta <= max
        ]
        
        # 边界
        if self.allow_short:
            bounds = Bounds(-1.0, 1.0)
        else:
            bounds = Bounds(0.0, 1.0)
        
        # 目标：最小化波动率（如果有收益率数据）或最大化分散度
        if asset_returns is not None:
            cov_matrix = np.cov(asset_returns.T)
            objective = lambda w: np.dot(w.T, np.dot(cov_matrix, w))
        else:
            target_weights = np.ones(n) / n
            objective = lambda w: np.sum((w - target_weights) ** 2)
        
        # 优化
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9}
        )
        
        optimal_weights = result.x
        portfolio_beta = np.dot(optimal_weights, beta_array)
        
        # 过滤小权重
        significant_weights = {asset_names[i]: w for i, w in enumerate(optimal_weights) if abs(w) >= 0.001}
        
        return {
            'weights': significant_weights,
            'portfolio_beta': portfolio_beta,
            'beta_range': beta_range,
            'in_range': min_beta <= portfolio_beta <= max_beta,
            'optimization_success': result.success
        }
    
    def _calculate_portfolio_stats(self, weights, asset_returns, asset_names):
        """计算组合统计指标"""
        # 组合收益率
        portfolio_returns = np.dot(asset_returns, weights)
        
        # 年化收益率
        annual_return = np.mean(portfolio_returns) * 252
        
        # 年化波动率
        annual_volatility = np.std(portfolio_returns) * np.sqrt(252)
        
        # 夏普比率（假设无风险利率为0）
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown
        }