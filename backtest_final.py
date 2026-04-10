"""
最終對比：四個版本完整比較
  V1: 原始策略 (舊權重 + 風險因子)
  V2: 改良多因子 (動能60/品質25/成長15)
  V3-LGB-8f: LGB 8特徵, alpha=0.7
  V4-LGB-13f: LGB 13特徵 (多尺度動能+SMA位置+52wHigh+法人), alpha=0.4
"""
import warnings
warnings.filterwarnings('ignore')

from app.backtest import backtest, backtest_hybrid
from app.strategy import StrategyParams
from app.hybrid_strategy import HybridParams

params = StrategyParams()

periods = [
    ('2024-07-01', '2024-12-31', 'H2 2024'),
    ('2025-01-01', '2025-06-30', 'H1 2025'),
    ('2025-07-01', '2025-11-28', 'H2 2025'),
    ('2024-07-01', '2025-11-28', 'Full 18M'),
]

print('=' * 90)
print(f'{"期間":<10} {"V2多因子":>10} {"V4-LGB(α=0.4)":>14} {"改善幅度":>10} {"V4 Sharpe":>10} {"V4 MaxDD":>10}')
print('-' * 90)

for start, end, label in periods:
    hybrid_v4 = HybridParams(alpha=0.4)

    r_v2 = backtest(start, end, params)
    r_v4 = backtest_hybrid(start, end, params, hybrid_v4)

    if not r_v2 or not r_v4:
        print(f'{label}: 無資料')
        continue

    eq_v2 = r_v2['equity_curve']
    eq_v4 = r_v4['equity_curve']
    ret_v2 = eq_v2['equity'].iloc[-1] / eq_v2['equity'].iloc[0] - 1
    ret_v4 = eq_v4['equity'].iloc[-1] / eq_v4['equity'].iloc[0] - 1
    diff = ret_v4 - ret_v2
    m_v4 = r_v4['report']['metrics']

    print(f'{label:<10} {ret_v2:>9.2%} {ret_v4:>13.2%} {diff:>+9.2%} {m_v4["sharpe"]:>10.3f} {m_v4["max_drawdown"]:>9.2%}')

print()

# TAIEX 參考值
print('参考: TAIEX Full 18M ≈ +34.48%')
print()
print('V2 多因子:  動能60% / 品質25% / 成長15%')
print('V4 LGB:     13特徵 LightGBM (60%) + 多因子 (40%)')
print('            特徵: 動能×3 / ROE / 成長 / 波動 / 流動性 / SMA位置×2 / 52wHigh / 法人×2')
