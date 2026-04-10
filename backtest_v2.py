import warnings
warnings.filterwarnings('ignore')
import sys

from app.backtest import backtest
from app.strategy import StrategyParams

params = StrategyParams()
print('vol_exclude_pct:', params.vol_exclude_pct, flush=True)

periods = [
    ('2024-07-01', '2024-12-31', 'H2 2024'),
    ('2025-01-01', '2025-06-30', 'H1 2025'),
    ('2025-07-01', '2025-11-30', 'H2 2025'),
    ('2024-07-01', '2025-11-30', 'Full 18M'),
]

print('=== V2 策略（動能60/品質25/成長15，移除風險因子）===', flush=True)

for start, end, label in periods:
    print(f'Running {label}...', flush=True)
    r = backtest(start, end, params)
    if not r:
        print(f'{label}: 無資料')
        continue
    eq = r['equity_curve']
    m = r['report']['metrics']
    total_ret = eq['equity'].iloc[-1] / eq['equity'].iloc[0] - 1
    print(f'{label}: total={total_ret:.2%} cagr={m["cagr"]:.2%} sharpe={m["sharpe"]:.3f} maxdd={m["max_drawdown"]:.2%}', flush=True)

print('Done.', flush=True)
