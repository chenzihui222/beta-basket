"""
Beta组合生成器主程序
整合数据获取、Beta计算、组合优化和可视化功能
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Union, Optional, Tuple

from data_fetcher import DataFetcher, AShareDataFetcher
from beta_calculator import BetaCalculator
from portfolio_optimizer import PortfolioOptimizer
from visualizer import PortfolioVisualizer


def generate_beta_portfolio(
    index_code: str,
    target_beta: float,
    assets: List[str],
    period: str = "1y",
    allow_short: bool = False,
    max_weight: Optional[float] = None,
    optimization_method: str = 'least_squares',
    beta_range: Optional[Tuple[float, float]] = None,
    market: str = 'us',
    visualize: bool = True,
    save_plots: Optional[str] = None
) -> Dict:
    """
    生成目标Beta组合的主函数
    
    Args:
        index_code: 指数代码（如 '^GSPC', '000300.SS', 'A300'）
        target_beta: 目标Beta值
        assets: 标的代码列表（ETF或股票）
        period: 历史数据周期，默认"1y"
        allow_short: 是否允许做空，默认False
        max_weight: 单个标的最大权重限制
        optimization_method: 优化方法 ('least_squares', 'min_variance', 'max_sharpe')
        beta_range: Beta范围优化（如 (1.2, 1.5)），为None时使用精确目标
        market: 市场类型 ('us' 或 'a_share')
        visualize: 是否生成可视化图表
        save_plots: 图表保存路径前缀
        
    Returns:
        dict: 包含组合信息的字典
    """
    
    print("=" * 60)
    print("Beta Portfolio Generator")
    print("=" * 60)
    print(f"Index: {index_code}")
    print(f"Target Beta: {target_beta}")
    print(f"Assets: {', '.join(assets)}")
    print(f"Market: {market}")
    print("=" * 60)
    
    # 1. 数据获取
    print("\n[1/5] Fetching data...")
    if market.lower() in ['a_share', 'china', 'a']:
        fetcher = AShareDataFetcher(period=period)
    else:
        fetcher = DataFetcher(period=period)
    
    try:
        # 获取指数数据
        index_prices = fetcher.get_index_data(index_code)
        index_returns = fetcher.calculate_returns(index_prices)
        
        # 获取标的资产数据
        asset_prices, valid_assets = fetcher.get_assets_data(assets)
        asset_returns = fetcher.calculate_returns(asset_prices)
        
        # 对齐数据
        aligned_data = pd.concat([asset_returns, index_returns], axis=1).dropna()
        asset_returns = aligned_data.iloc[:, :-1]
        index_returns = aligned_data.iloc[:, -1]
        
        print(f"Data aligned: {len(aligned_data)} trading days")
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        return {'error': str(e)}
    
    # 2. 计算Beta值
    print("\n[2/5] Calculating Betas...")
    beta_calc = BetaCalculator()
    betas = beta_calc.calculate_all_betas(asset_returns, index_returns)
    
    if not betas:
        return {'error': 'Failed to calculate betas for any asset'}
    
    # 3. 组合优化
    print("\n[3/5] Optimizing portfolio...")
    optimizer = PortfolioOptimizer(allow_short=allow_short, max_weight=max_weight)
    
    if beta_range:
        print(f"Using beta range: {beta_range}")
        opt_result = optimizer.optimize_beta_range(
            betas, beta_range, asset_returns=asset_returns.values
        )
    else:
        opt_result = optimizer.optimize(
            betas, target_beta, 
            asset_returns=asset_returns.values,
            method=optimization_method
        )
    
    # 4. 计算组合收益
    print("\n[4/5] Calculating portfolio metrics...")
    weights = opt_result['weights']
    weights_array = np.array([opt_result['all_weights'][asset] for asset in asset_returns.columns])
    portfolio_returns = np.dot(asset_returns.values, weights_array)
    
    # 计算实际组合Beta
    actual_beta = beta_calc.calculate_portfolio_beta(weights, betas)
    opt_result['actual_beta'] = actual_beta
    
    # 额外统计指标
    metrics = beta_calc.calculate_additional_metrics(
        pd.Series(portfolio_returns, index=asset_returns.index),
        index_returns
    )
    
    # 5. 生成报告
    print("\n[5/5] Generating report...")
    result = {
        'index': index_code,
        'target_beta': target_beta,
        'actual_beta': actual_beta,
        'portfolio': weights,
        'all_assets_beta': betas,
        'optimization': opt_result,
        'metrics': metrics,
        'period': period,
        'data_points': len(aligned_data)
    }
    
    # 打印结果
    print("\n" + "=" * 60)
    print("PORTFOLIO SUMMARY")
    print("=" * 60)
    print(f"\nTarget Beta: {target_beta:.4f}")
    print(f"Actual Beta: {actual_beta:.4f}")
    print(f"Difference: {abs(actual_beta - target_beta):.4f}")
    print(f"\nPortfolio Allocation:")
    for asset, weight in sorted(weights.items(), key=lambda x: -abs(x[1])):
        bar = '█' * int(abs(weight) * 50)
        print(f"  {asset:10s}: {weight:>7.2%} {bar}")
    
    print(f"\nRisk Metrics:")
    print(f"  Annual Return: {metrics['asset_annual_return']:.2%}")
    print(f"  Annual Volatility: {metrics['asset_volatility']:.2%}")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"  R-squared: {metrics['r_squared']:.3f}")
    print("=" * 60)
    
    # 6. 可视化
    if visualize:
        print("\nGenerating visualizations...")
        visualizer = PortfolioVisualizer()
        
        # Beta对比图
        if save_plots:
            visualizer.plot_beta_comparison(betas, target_beta, weights, 
                                          save_path=f"{save_plots}_beta_comparison.png")
            
            # 组合表现图
            visualizer.plot_portfolio_performance(
                pd.Series(portfolio_returns, index=asset_returns.index),
                index_returns,
                save_path=f"{save_plots}_performance.png"
            )
        else:
            visualizer.plot_beta_comparison(betas, target_beta, weights)
            visualizer.plot_portfolio_performance(
                pd.Series(portfolio_returns, index=asset_returns.index),
                index_returns
            )
    
    return result


def batch_generate_portfolios(
    index_code: str,
    target_betas: List[float],
    assets: List[str],
    **kwargs
) -> List[Dict]:
    """
    批量生成多个目标Beta的组合
    
    Args:
        index_code: 指数代码
        target_betas: 目标Beta值列表
        assets: 标的列表
        **kwargs: 其他参数传递给generate_beta_portfolio
        
    Returns:
        list: 多个组合结果
    """
    results = []
    for target in target_betas:
        print(f"\n\nGenerating portfolio for target beta: {target}")
        result = generate_beta_portfolio(index_code, target, assets, **kwargs)
        results.append(result)
    
    return results


# 示例用法
if __name__ == "__main__":
    # 美股示例
    print("\n" + "=" * 60)
    print("US MARKET EXAMPLE")
    print("=" * 60)
    
    result = generate_beta_portfolio(
        index_code='^GSPC',  # S&P 500
        target_beta=1.5,
        assets=['SPY', 'QQQ', 'IWM', 'VTI', 'VOO'],
        period='1y',
        allow_short=False,
        optimization_method='least_squares',
        market='us',
        visualize=True,
        save_plots='output/us_portfolio'
    )
    
    # A股示例（如果有akshare）
    try:
        print("\n" + "=" * 60)
        print("A-SHARE MARKET EXAMPLE")
        print("=" * 60)
        
        result_cn = generate_beta_portfolio(
            index_code='000300',  # 沪深300
            target_beta=1.2,
            assets=['510300.SS', '510500.SS', '159915.SZ'],  # ETF示例
            period='1y',
            allow_short=False,
            market='a_share',
            visualize=True,
            save_plots='output/cn_portfolio'
        )
    except Exception as e:
        print(f"A股示例运行失败（可能需要akshare）: {e}")