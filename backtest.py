import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os
import sys
import pickle
import warnings
from datetime import datetime
from scipy.stats import norm

plt.rcParams['figure.dpi'] = 150

class Config:
    EXCEL_PATH = '/Users/vedantsanghi/Documents/Nexus2/Historical stock composition of Nifty 50 and Nifty Next 50.xlsx'
    DATA_CACHE_PATH = './data/cache_prices.pkl'
    RESULTS_DIR = './results'
    
    IN_SAMPLE_START = '2013-01-01'
    IN_SAMPLE_END = '2020-12-31'
    OUT_SAMPLE_START = '2021-01-01'
    OUT_SAMPLE_END = '2025-02-16'
    
    INITIAL_CAPITAL = 10000000.0
    COMMISSION = 0.0005
    SLIPPAGE = 0.0005
    RISK_FREE_RATE = 0.0
    
    REBALANCE_FREQ = 'ME'
    TOP_N = 20
    LOOKBACK_MONTHS = 12
    SKIP_MONTHS = 1
    
    ROBUSTNESS_OPTS = [
        {'name': 'base', 'comm': 0.0005, 'slip': 0.0005, 'freq': 'ME'},
        {'name': 'high_cost', 'comm': 0.002, 'slip': 0.002, 'freq': 'ME'},
        {'name': 'weekly_rebal', 'comm': 0.0005, 'slip': 0.0005, 'freq': 'W'}
    ]

os.makedirs(os.path.dirname(Config.DATA_CACHE_PATH), exist_ok=True)
os.makedirs(Config.RESULTS_DIR, exist_ok=True)
warnings.filterwarnings('ignore')

class UniverseManager:
    def __init__(self, excel_path):
        self.excel_path = excel_path
        self.nifty50_data = pd.read_excel(excel_path, sheet_name='Nifty 50 Data')
        self.next50_data = pd.read_excel(excel_path, sheet_name='Nifty Next 50 Data')
        
    def get_all_tickers(self):
        t1 = self.nifty50_data.values.flatten()
        t2 = self.next50_data.values.flatten()
        tickers = pd.Series(np.concatenate([t1, t2])).dropna().unique()
        clean_tickers = [str(t).strip().upper() for t in tickers if isinstance(t, str)]
        return sorted(list(set(clean_tickers)))

    def get_constituents_on_date(self, date):
        def get_tickers_from_df(df, dt):
            cols = pd.to_datetime(df.columns, errors='coerce')
            valid_cols_idx = np.where(cols <= dt)[0]
            if len(valid_cols_idx) == 0: return []
            target_col = df.columns[valid_cols_idx[-1]]
            return df[target_col].dropna().astype(str).tolist()

        t50 = get_tickers_from_df(self.nifty50_data, date)
        tnex = get_tickers_from_df(self.next50_data, date)
        raw_list = list(set(t50 + tnex))
        return [f"{t}.NS" for t in raw_list if isinstance(t, str) and t.upper() != 'NAN']

class DataManager:
    def __init__(self, universe_manager):
        self.um = universe_manager
        
    def fetch_data(self):
        if os.path.exists(Config.DATA_CACHE_PATH):
            print("Loading price data from cache...")
            with open(Config.DATA_CACHE_PATH, 'rb') as f:
                return pickle.load(f)
        
        print("Downloading price data from Yahoo Finance...")
        raw_tickers = self.um.get_all_tickers()
        yf_tickers = [f"{t}.NS" for t in raw_tickers]
        
        chunk_size = 30
        all_data = []
        for i in range(0, len(yf_tickers), chunk_size):
            chunk = yf_tickers[i:i+chunk_size]
            print(f"Downloading chunk {i//chunk_size + 1}/{len(yf_tickers)//chunk_size + 1}...")
            try:
                data = yf.download(chunk, start='2011-01-01', end=datetime.today().strftime('%Y-%m-%d'), progress=False, group_by='ticker', auto_adjust=False)
                chunk_adj_close = pd.DataFrame()
                if len(chunk) == 1:
                    t = chunk[0]
                    if not data.empty and 'Adj Close' in data:
                        chunk_adj_close[t] = data['Adj Close']
                else:
                    for t in chunk:
                        try:
                            if t in data.columns.get_level_values(0):
                                chunk_adj_close[t] = data[t]['Adj Close']
                        except: pass
                if not chunk_adj_close.empty:
                    all_data.append(chunk_adj_close)
            except Exception as e:
                print(f"Error: {e}")
        
        if not all_data: raise ValueError("No data downloaded!")
        adj_close = pd.concat(all_data, axis=1).sort_index()
        with open(Config.DATA_CACHE_PATH, 'wb') as f: pickle.dump(adj_close, f)
        return adj_close

    def fetch_benchmark(self):
        print("Downloading Benchmark (^NSEI)...")
        bm = yf.download('^NSEI', start='2011-01-01', end=datetime.today().strftime('%Y-%m-%d'), progress=False, auto_adjust=False)['Adj Close']
        if isinstance(bm, pd.DataFrame):
            bm = bm.iloc[:, 0]
        return bm

def generate_signals(prices):
    monthly_prices = prices.resample('ME').last()
    mom = monthly_prices.pct_change(periods=Config.LOOKBACK_MONTHS - 1).shift(Config.SKIP_MONTHS)
    return mom.reindex(prices.index).ffill()

class Backtester:
    def __init__(self, prices, signals, universe_manager, config_override=None):
        self.prices = prices; self.signals = signals; self.um = universe_manager
        self.comm = Config.COMMISSION; self.slip = Config.SLIPPAGE; self.freq = Config.REBALANCE_FREQ
        if config_override:
            self.comm = config_override.get('comm', self.comm)
            self.slip = config_override.get('slip', self.slip)
            self.freq = config_override.get('freq', self.freq)

    def run(self, start_date, end_date):
        mask = (self.prices.index >= start_date) & (self.prices.index <= end_date)
        sim_prices = self.prices.loc[mask].copy()
        cash = Config.INITIAL_CAPITAL
        holdings = {}
        portfolio_history = []
        trade_log = []
        
        rebal_dates = sim_prices.reset_index().groupby(pd.Grouper(key='Date', freq=self.freq))['Date'].last()
        rebal_set = set(rebal_dates.dt.date)
        
        for date in sim_prices.index:
            current_date = date.date()
            current_close = sim_prices.loc[date]
            daily_holdings_val = 0
            
            remove_tickers = []
            for t, qty in holdings.items():
                if t in current_close and not pd.isna(current_close[t]):
                    daily_holdings_val += qty * current_close[t]
                else:
                    warnings.warn(f"Price missing for {t} on {current_date}, forced liquidation at 0")
                    trade_log.append({'Date': date, 'Ticker': t, 'Action': 'SELL_FORCED', 'Price': 0.0, 'Size': -qty, 'Value': 0, 'Cost': 0, 'Return': -1.0})
                    remove_tickers.append(t)
            for t in remove_tickers: del holdings[t]

            portfolio_history.append({'Date': date, 'NAV': cash + daily_holdings_val})
            
            if current_date in rebal_set:
                valid_tickers_today = self.um.get_constituents_on_date(date)
                day_signals = self.signals.loc[date]
                candidates = [t for t in valid_tickers_today if t in day_signals.index and not pd.isna(day_signals[t])]
                targets = day_signals[candidates].sort_values(ascending=False).head(Config.TOP_N).index.tolist()
                
                nav = cash + daily_holdings_val
                target_exposure = (1.0 / len(targets) * nav) if targets else 0.0
                
                for t in list(holdings.keys()):
                    if t not in targets:
                        px = current_close[t]
                        qty = holdings[t]
                        if pd.isna(px): continue
                        val = qty * px
                        cost = val * (self.comm + self.slip)
                        cash += (val - cost)
                        del holdings[t]
                        trade_log.append({'Date': date, 'Ticker': t, 'Action': 'SELL', 'Price': px, 'Size': -qty, 'Value': val, 'Cost': cost})
                
                for t in targets:
                    if pd.isna(current_close[t]) or current_close[t] <= 0: continue
                    px = current_close[t]
                    target_val = target_exposure
                    current_qty = holdings.get(t, 0)
                    current_val = current_qty * px
                    diff_val = target_val - current_val
                    
                    if abs(diff_val) > (nav * 0.005):
                        qty_change = int(diff_val / px)
                        if qty_change == 0: continue
                        trade_val = abs(qty_change * px)
                        trade_cost = trade_val * (self.comm + self.slip)
                        
                        if qty_change > 0:
                            if cash > (trade_val + trade_cost):
                                cash -= (trade_val + trade_cost)
                                holdings[t] = current_qty + qty_change
                                trade_log.append({'Date': date, 'Ticker': t, 'Action': 'BUY', 'Price': px, 'Size': qty_change, 'Value': trade_val, 'Cost': trade_cost})
                        else:
                            qty_to_sell = min(abs(qty_change), current_qty)
                            val_sell = qty_to_sell * px
                            cost_sell = val_sell * (self.comm + self.slip)
                            cash += (val_sell - cost_sell)
                            holdings[t] = current_qty - qty_to_sell
                            trade_log.append({'Date': date, 'Ticker': t, 'Action': 'SELL', 'Price': px, 'Size': -qty_to_sell, 'Value': val_sell, 'Cost': cost_sell})
                            if holdings[t] == 0: del holdings[t]

        return pd.DataFrame(portfolio_history).set_index('Date'), pd.DataFrame(trade_log)

def compute_metrics(nav_series, period_name):
    if nav_series.empty: return {}
    rets = nav_series.pct_change().dropna()
    
    total_ret = (nav_series.iloc[-1] / nav_series.iloc[0]) - 1
    days = (nav_series.index[-1] - nav_series.index[0]).days
    years = max(days / 365.25, 0.01)
    
    cagr = (1 + total_ret) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = (cagr - Config.RISK_FREE_RATE) / vol if vol > 0 else 0
    
    cum_max = nav_series.cummax()
    dd = (nav_series / cum_max) - 1
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    sortino = (cagr - Config.RISK_FREE_RATE) / (rets[rets<0].std() * np.sqrt(252)) if len(rets[rets<0]) > 0 else 0
    
    return {
        'Period': period_name,
        'CAGR': cagr,
        'Vol': vol,
        'Sharpe': sharpe,
        'Sortino': sortino,
        'MaxDD': max_dd,
        'Calmar': calmar,
        'WinRate': len(rets[rets>0])/len(rets) if len(rets)>0 else 0,
        'Trades': 0 
    }

def match_trades(trade_log):
    trades = []
    inventory = {} 
    
    for _, row in trade_log.iterrows():
        t = row['Ticker']
        qty = row['Size']
        px = row['Price']
        date = row['Date']
        action = row['Action']
        
        if qty > 0: 
            if t not in inventory: inventory[t] = []
            inventory[t].append({'date': date, 'price': px, 'qty': qty})
        else: 
            sell_qty = abs(qty)
            while sell_qty > 0 and t in inventory and inventory[t]:
                buy_item = inventory[t][0]
                matched_qty = min(sell_qty, buy_item['qty'])
                
                ret = (px - buy_item['price']) / buy_item['price']
                trades.append({
                    'Ticker': t,
                    'Entry Date': buy_item['date'],
                    'Exit Date': date,
                    'Entry Price': buy_item['price'],
                    'Exit Price': px,
                    'Return': ret,
                    'PnL': matched_qty * (px - buy_item['price'])
                })
                
                sell_qty -= matched_qty
                buy_item['qty'] -= matched_qty
                if buy_item['qty'] <= 1e-9:
                    inventory[t].pop(0) 
            
    return pd.DataFrame(trades)

def analyze_drawdowns(nav_series):
    cum_max = nav_series.cummax()
    dd = (nav_series / cum_max) - 1
    
    is_dd = dd < 0
    starts, ends = [], []
    curr_start = None
    
    for date, val in is_dd.items():
        if val and curr_start is None:
            curr_start = date
        elif not val and curr_start is not None:
            ends.append(date) 
            starts.append(curr_start)
            curr_start = None
    if curr_start is not None:
        starts.append(curr_start)
        ends.append(nav_series.index[-1])
        
    dd_periods = []
    for s, e in zip(starts, ends):
        period_dd = dd.loc[s:e]
        depth = period_dd.min()
        dd_periods.append({
            'Start Date': s,
            'End Date': e,
            'Duration (Days)': (e - s).days,
            'Depth': depth
        })
        
    return pd.DataFrame(dd_periods).sort_values('Depth').head(5)

def main():
    print("Initializing...")
    um = UniverseManager(Config.EXCEL_PATH)
    dm = DataManager(um)
    prices = dm.fetch_data().ffill()
    benchmark = dm.fetch_benchmark().ffill()
    signals = generate_signals(prices)
    
    print("Running Base Backtest...")
    bt = Backtester(prices, signals, um, Config.ROBUSTNESS_OPTS[0])
    nav_full, trade_log = bt.run(Config.IN_SAMPLE_START, Config.OUT_SAMPLE_END)
    
    completed_trades = match_trades(trade_log)
    
    metrics = []
    for name, start, end in [('In-Sample', Config.IN_SAMPLE_START, Config.IN_SAMPLE_END),
                             ('Out-of-Sample', Config.OUT_SAMPLE_START, Config.OUT_SAMPLE_END),
                             ('Full Period', Config.IN_SAMPLE_START, Config.OUT_SAMPLE_END)]:
        sub_nav = nav_full.loc[start:end]['NAV']
        m = compute_metrics(sub_nav, name)
        if not completed_trades.empty:
            sub_trades = completed_trades[(completed_trades['Exit Date'] >= start) & (completed_trades['Exit Date'] <= end)]
            m['Trades'] = len(sub_trades)
            m['WinRate'] = len(sub_trades[sub_trades['Return']>0]) / len(sub_trades) if len(sub_trades)>0 else 0
        metrics.append(m)
        
    pd.DataFrame(metrics).to_csv(f"{Config.RESULTS_DIR}/metrics_full.csv", index=False)
    pd.DataFrame([metrics[0]]).to_csv(f"{Config.RESULTS_DIR}/metrics_insample.csv", index=False)
    pd.DataFrame([metrics[1]]).to_csv(f"{Config.RESULTS_DIR}/metrics_oos.csv", index=False)

    bm_aligned = benchmark.reindex(nav_full.index, method='ffill')
    bm_norm = bm_aligned / bm_aligned.iloc[0] * Config.INITIAL_CAPITAL
    
    strat_perf = metrics[2] 
    bm_perf = compute_metrics(bm_aligned, 'Benchmark')
    
    comparison = pd.DataFrame([strat_perf, bm_perf]).T
    comparison.columns = ['Strategy', 'Benchmark']
    comparison.to_csv(f"{Config.RESULTS_DIR}/benchmark_comparison.csv")
    
    if not completed_trades.empty:
        wins = completed_trades[completed_trades['Return'] > 0]
        losses = completed_trades[completed_trades['Return'] <= 0]
        avg_win = wins['Return'].mean()
        avg_loss = losses['Return'].mean()
        win_rate = len(wins) / len(completed_trades)
        loss_rate = 1 - win_rate
        profit_factor = wins['PnL'].sum() / abs(losses['PnL'].sum()) if losses['PnL'].sum() != 0 else np.nan
        expectancy = (win_rate * avg_win) + (loss_rate * avg_loss)
        
        trade_stats = {
            'Total Trades': len(completed_trades),
            'Winning Trades': len(wins),
            'Losing Trades': len(losses),
            'Avg Win': avg_win,
            'Avg Loss': avg_loss,
            'Profit Factor': profit_factor,
            'Expectancy': expectancy
        }
        pd.DataFrame([trade_stats]).to_csv(f"{Config.RESULTS_DIR}/trade_statistics.csv", index=False)
    
    dd_table = analyze_drawdowns(nav_full['NAV'])
    dd_table.to_csv(f"{Config.RESULTS_DIR}/drawdown_analysis.csv", index=False)

    if not completed_trades.empty:
        worst_trades = completed_trades.sort_values('Return').head(10)
        worst_trades.to_csv(f"{Config.RESULTS_DIR}/failure_analysis.csv", index=False)

    rob_results = []
    rob_results.append({'Scenario': 'Base', 'CAGR': metrics[1]['CAGR'], 'Sharpe': metrics[1]['Sharpe'], 'MaxDD': metrics[1]['MaxDD']}) 
    
    for opt in Config.ROBUSTNESS_OPTS[1:]:
        print(f"Running Robustness: {opt['name']}...")
        bt_r = Backtester(prices, signals, um, opt)
        nav_r, _ = bt_r.run(Config.OUT_SAMPLE_START, Config.OUT_SAMPLE_END)
        m_r = compute_metrics(nav_r['NAV'], opt['name'])
        rob_results.append({'Scenario': opt['name'], 'CAGR': m_r['CAGR'], 'Sharpe': m_r['Sharpe'], 'MaxDD': m_r['MaxDD']})
    
    sub_periods = [('2013-2016', '2013-01-01', '2016-12-31'), ('2017-2020', '2017-01-01', '2020-12-31'), ('2021-2025', '2021-01-01', Config.OUT_SAMPLE_END)]
    for name, s, e in sub_periods:
        sub_nav = nav_full.loc[s:e]['NAV']
        if not sub_nav.empty:
            m_sub = compute_metrics(sub_nav, name)
            rob_results.append({'Scenario': f'Sub {name}', 'CAGR': m_sub['CAGR'], 'Sharpe': m_sub['Sharpe'], 'MaxDD': m_sub['MaxDD']})
            
    pd.DataFrame(rob_results).to_csv(f"{Config.RESULTS_DIR}/robustness_results.csv", index=False)

    plt.figure(figsize=(10,6))
    plt.plot(nav_full.index, nav_full['NAV'], label='Strategy')
    plt.axvline(pd.to_datetime(Config.OUT_SAMPLE_START), color='k', linestyle='--', label='OOS')
    plt.title('Portfolio NAV')
    plt.legend(); plt.grid()
    plt.savefig(f"{Config.RESULTS_DIR}/nav.png", dpi=300, bbox_inches='tight')
    
    curr_dd = (nav_full['NAV'] / nav_full['NAV'].cummax()) - 1
    plt.figure(figsize=(10,6))
    plt.fill_between(curr_dd.index, curr_dd, color='red', alpha=0.3)
    plt.plot(curr_dd.index, curr_dd, color='red')
    plt.title('Drawdown Profile')
    plt.grid()
    plt.savefig(f"{Config.RESULTS_DIR}/drawdown.png", dpi=300, bbox_inches='tight')
    
    rets = nav_full['NAV'].pct_change()
    roll_sharpe = rets.rolling(252).mean() / rets.rolling(252).std() * np.sqrt(252)
    plt.figure(figsize=(10,6))
    plt.plot(roll_sharpe.index, roll_sharpe)
    plt.title('Rolling 12-Month Sharpe Ratio')
    plt.axhline(0, color='k', linestyle='--')
    plt.savefig(f"{Config.RESULTS_DIR}/rolling_sharpe.png", dpi=300, bbox_inches='tight')
    
    roll_vol = rets.rolling(252).std() * np.sqrt(252)
    plt.figure(figsize=(10,6))
    plt.plot(roll_vol.index, roll_vol)
    plt.title('Rolling 12-Month Volatility')
    plt.savefig(f"{Config.RESULTS_DIR}/rolling_volatility.png", dpi=300, bbox_inches='tight')
    
    plt.figure(figsize=(10,6))
    plt.plot(nav_full.index, nav_full['NAV'] / nav_full['NAV'].iloc[0], label='Strategy')
    plt.plot(bm_aligned.index, bm_aligned / bm_aligned.iloc[0], label='Nifty 50', alpha=0.7)
    plt.title('Strategy vs Benchmark (Normalized)')
    plt.legend(); plt.grid()
    plt.savefig(f"{Config.RESULTS_DIR}/benchmark_comparison.png", dpi=300, bbox_inches='tight')
    
    if not completed_trades.empty:
        plt.figure(figsize=(10,6))
        plt.hist(completed_trades['Return'], bins=50, alpha=0.7, color='blue')
        plt.title('Distribution of Trade Returns')
        plt.axvline(0, color='k', linestyle='--')
        plt.savefig(f"{Config.RESULTS_DIR}/trade_distribution.png", dpi=300, bbox_inches='tight')
        
    rob_df = pd.DataFrame(rob_results)
    if not rob_df.empty:
        plt.figure(figsize=(10,6))
        rob_df.set_index('Scenario')['CAGR'].plot(kind='bar')
        plt.title('CAGR across Scenarios')
        plt.tight_layout()
        plt.savefig(f"{Config.RESULTS_DIR}/robustness.png", dpi=300, bbox_inches='tight')

    print("Analysis Completed. Artifacts saved in ./results/")

if __name__ == "__main__":
    main()
