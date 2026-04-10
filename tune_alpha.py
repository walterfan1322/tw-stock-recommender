"""
快速調校 hybrid alpha（多因子 vs LightGBM 混合比例）。
測試 alpha = 0.4 ~ 0.9，回報 Full 18M 報酬與 Sharpe。
"""
import warnings
warnings.filterwarnings('ignore')

from app.backtest import backtest_hybrid
from app.strategy import StrategyParams
from app.hybrid_strategy import HybridParams

params = StrategyParams()
start, end = '2024-07-01', '2025-11-28'

print('alpha | 多因子% | LGB% | Full 18M 報酬 | Sharpe | MaxDD')
print('-' * 65)

best_alpha, best_ret = 0.7, -999
for alpha in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    hybrid = HybridParams(alpha=alpha)
    r = backtest_hybrid(start, end, params, hybrid)
    if not r:
        print(f'{alpha:.1f}  | 無資料')
        continue
    eq = r['equity_curve']
    m = r['report']['metrics']
    total_ret = eq['equity'].iloc[-1] / eq['equity'].iloc[0] - 1
    if total_ret > best_ret:
        best_ret = total_ret
        best_alpha = alpha
    print(f'{alpha:.1f}  |  {alpha*100:.0f}%   | {(1-alpha)*100:.0f}%   | {total_ret:>10.2%}  | {m["sharpe"]:>6.3f} | {m["max_drawdown"]:>7.2%}')

print()
print(f'最佳 alpha = {best_alpha} → Full 18M: {best_ret:.2%}')
