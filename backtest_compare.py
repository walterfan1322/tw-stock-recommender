"""
全面對比三種策略：
  V1: 原始多因子 (動能45/品質25/成長20/風險-10)
  V2: 改良多因子 (動能60/品質25/成長15)
  V3-LGB: V2多因子 + LightGBM Hybrid (含法人特徵)
"""
import warnings
warnings.filterwarnings('ignore')

from app.backtest import backtest, backtest_hybrid
from app.strategy import StrategyParams
from app.hybrid_strategy import HybridParams

params = StrategyParams()
hybrid = HybridParams(alpha=0.7)   # 70% 多因子 + 30% LGB

periods = [
    ('2024-07-01', '2024-12-31', 'H2 2024'),
    ('2025-01-01', '2025-06-30', 'H1 2025'),
    ('2025-07-01', '2025-11-28', 'H2 2025'),
    ('2024-07-01', '2025-11-28', 'Full 18M'),
]

print('=' * 80)
print('策略對比報告')
print('=' * 80)
header = '{:<12} {:>12} {:>12} {:>12} {:>10} {:>10}'.format(
    '期間', 'V2多因子', 'V3-LGB混合', '差距(LGB-MF)', 'V2 Sharpe', 'V3 Sharpe'
)
print(header)
print('-' * 80)

for start, end, label in periods:
    r_mf = backtest(start, end, params)
    r_hyb = backtest_hybrid(start, end, params, hybrid)

    if not r_mf or not r_hyb:
        print(f'{label}: missing data')
        continue

    eq_mf  = r_mf['equity_curve']
    eq_hyb = r_hyb['equity_curve']
    ret_mf  = eq_mf['equity'].iloc[-1] / eq_mf['equity'].iloc[0] - 1
    ret_hyb = eq_hyb['equity'].iloc[-1] / eq_hyb['equity'].iloc[0] - 1
    diff    = ret_hyb - ret_mf
    sharpe_mf  = r_mf['report']['metrics']['sharpe']
    sharpe_hyb = r_hyb['report']['metrics']['sharpe']

    row = '{:<12} {:>11.2%} {:>11.2%} {:>+11.2%} {:>10.3f} {:>10.3f}'.format(
        label, ret_mf, ret_hyb, diff, sharpe_mf, sharpe_hyb
    )
    print(row)

print()
print('V2多因子 = 動能60% / 品質25% / 成長15%（移除風險因子）')
print('V3-LGB   = V2多因子70% + LightGBM30%（含法人買賣超特徵）')
