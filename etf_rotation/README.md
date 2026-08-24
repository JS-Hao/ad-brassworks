# ETF 动量轮动回测

用 AmazingData 复现「菱少侠」帖中的 ETF 轮动，并对比简化四资产版与完整过滤版。

## 策略

**A. 四资产简化版**（帖中 245% 那组参数）

- 池：`518880.SH` 黄金、`513100.SH` 纳指、`159915.SZ` 创业板、`510180.SH` 上证180
- 每周一调仓，只持最强 1 只
- 过滤：收盘价 > MA20
- 打分：ROC25

**B. 完整规则**

- 池：帖中 16 只，或按名称扩展的跨境/宽基 ETF
- 最多 5 只等权；不足则留现金
- 入选：EMA60 > EMA120，Close > MA120 × 1.005，ROC20 > 0，ROC60 > 0
- 打分：ROC20 × 1.0 + ROC60 × 1.5
- 掉出 Top5 清仓；ROC20 < 0 减半；价格 < 成本 × 0.8 硬止损

## 运行

```bash
export AD_USERNAME=... AD_PASSWORD=... AD_HOST=101.230.159.234 AD_PORT=8600
python3 etf_rotation/backtest.py
```

关键数字见 `results.json`。
