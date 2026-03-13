"""
数据获取模块 - 获取指数和标的的历史价格数据
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class DataFetcher:
    """数据获取器，用于抓取指数和标的的历史价格"""
    
    def __init__(self, period="1y"):
        """
        初始化数据获取器
        
        Args:
            period: 历史数据周期，默认为1年
        """
        self.period = period
    
    def get_index_data(self, index_code):
        """
        获取指数历史价格数据
        
        Args:
            index_code: 指数代码（如 '^GSPC' for S&P 500, '000300.SS' for CSI 300）
            
        Returns:
            pandas.Series: 指数收盘价
        """
        try:
            ticker = yf.Ticker(index_code)
            hist = ticker.history(period=self.period)
            
            if hist.empty:
                raise ValueError(f"无法获取指数 {index_code} 的数据")
            
            # 清理数据：移除缺失值
            close_prices = hist['Close'].dropna()
            
            print(f"成功获取指数 {index_code} 的数据，共 {len(close_prices)} 个交易日")
            return close_prices
            
        except Exception as e:
            print(f"获取指数数据失败: {e}")
            raise
    
    def get_assets_data(self, asset_codes):
        """
        获取多个标的的历史价格数据
        
        Args:
            asset_codes: 标的代码列表（如 ['SPY', 'QQQ', 'AAPL']）
            
        Returns:
            pandas.DataFrame: 所有标的的收盘价
        """
        asset_data = {}
        valid_assets = []
        
        for code in asset_codes:
            try:
                ticker = yf.Ticker(code)
                hist = ticker.history(period=self.period)
                
                if hist.empty or len(hist) < 30:  # 至少需要30个数据点
                    print(f"警告: {code} 数据不足或无效，跳过")
                    continue
                
                asset_data[code] = hist['Close']
                valid_assets.append(code)
                
            except Exception as e:
                print(f"警告: 获取 {code} 数据失败: {e}")
                continue
        
        if not asset_data:
            raise ValueError("没有有效的标的数据")
        
        # 合并为DataFrame
        df = pd.DataFrame(asset_data)
        
        # 数据清洗
        df = self._clean_data(df)
        
        print(f"成功获取 {len(valid_assets)} 个标的的数据: {', '.join(valid_assets)}")
        return df, valid_assets
    
    def _clean_data(self, df):
        """
        清洗数据：处理缺失值和停牌
        
        Args:
            df: 原始价格数据DataFrame
            
        Returns:
            pandas.DataFrame: 清洗后的数据
        """
        # 1. 删除缺失值过多的列（停牌超过10%）
        threshold = len(df) * 0.9
        df = df.dropna(axis=1, thresh=threshold)
        
        # 2. 对剩余缺失值使用前向填充
        df = df.fillna(method='ffill')
        
        # 3. 对开头缺失值使用后向填充
        df = df.fillna(method='bfill')
        
        return df
    
    def calculate_returns(self, prices):
        """
        计算每日收益率
        
        Args:
            prices: 价格序列（Series或DataFrame）
            
        Returns:
            pandas.Series或pandas.DataFrame: 每日收益率
        """
        returns = prices.pct_change().dropna()
        return returns


# A股相关数据获取扩展
class AShareDataFetcher(DataFetcher):
    """A股数据获取器，使用akshare作为备选"""
    
    def __init__(self, period="1y"):
        super().__init__(period)
        self.use_akshare = False
        try:
            import akshare as ak
            self.ak = ak
            self.use_akshare = True
        except ImportError:
            print("警告: akshare未安装，将仅使用yfinance获取A股数据")
    
    def get_index_data(self, index_code):
        """
        获取A股指数数据，优先使用akshare
        
        Args:
            index_code: 指数代码（如 '000300' for 沪深300, '399006' for 创业板指）
        """
        # 使用akshare获取A股指数（更准确）
        if self.use_akshare and not index_code.endswith('.SS') and not index_code.endswith('.SZ'):
            try:
                # 使用akshare获取A股指数
                hist = self.ak.index_zh_a_hist(symbol=index_code, period="daily", 
                                               start_date=self._get_start_date(),
                                               end_date=self._get_end_date())
                if not hist.empty and len(hist) > 30:
                    hist['日期'] = pd.to_datetime(hist['日期'])
                    hist.set_index('日期', inplace=True)
                    print(f"成功从akshare获取指数 {index_code} 的数据")
                    return hist['收盘']
            except Exception as e:
                print(f"akshare获取失败: {e}")
        
        # 备选：使用yfinance（仅适用于部分指数如 000300.SS, 399006.SZ）
        if not index_code.endswith('.SS') and not index_code.endswith('.SZ'):
            # 根据代码规则添加后缀
            # 00开头：上证指数；399开头：深证成指/创业板指
            if index_code.startswith('000') or index_code.startswith('999'):
                yf_code = f"{index_code}.SS"
            else:
                yf_code = f"{index_code}.SZ"
            
            print(f"尝试使用yfinance获取指数: {yf_code}")
            try:
                return super().get_index_data(yf_code)
            except:
                pass
        
        # 最后尝试原代码
        return super().get_index_data(index_code)
    
    def _get_start_date(self):
        """获取开始日期"""
        days = {"1y": 365, "2y": 730, "5y": 1825, "10y": 3650}
        days_back = days.get(self.period, 365)
        return (datetime.now() - timedelta(days=days_back)).strftime('%Y%m%d')
    
    def _get_end_date(self):
        """获取结束日期"""
        return datetime.now().strftime('%Y%m%d')