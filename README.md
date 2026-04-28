# 台幣匯率預測與利差實證模型

這是一個用於研究新台幣匯率與利差關係的 Python 專案，目標是建立一個可重現的 empirical baseline：

- 直接串接中央銀行統計資料庫 API 取得 USD/TWD 匯率與台灣利率
- 下載美國利率序列作為對照
- 建立利差與匯率報酬的迴歸模型
- 輸出預測表現與圖表

## 模型想法

目前專案採用一個簡潔的線性模型：

$$
r_{t+1}^{FX} = \alpha + \beta_1 \cdot spread_{t-1} + \beta_2 \cdot r_{t-1}^{FX} + \beta_3 \cdot \Delta spread_t + \varepsilon_t
$$

其中：

- `r_{t+1}^{FX}` 是下一期匯率對數報酬
- `spread` 是台灣利率減去美國利率
- `r_{t-1}^{FX}` 是前一期匯率報酬
- `Δspread` 是利差變動

## 資料來源

- 匯率：中央銀行 API `BP01D01`
- 台灣利率：中央銀行 API `EG2AM01`
- 美國利率：FRED `DGS1`
- CSV：保留作為備用資料來源，格式見 [data/README.md](data/README.md)

## 專案結構

- `main.py`：命令列入口
- `src/twd_fx_model/data.py`：資料下載與對齊
- `src/twd_fx_model/model.py`：特徵工程、OLS、預測
- `src/twd_fx_model/cli.py`：CLI 與報表輸出
- `data/README.md`：台灣利率 CSV 格式說明

## 使用方式

先安裝專案依賴：

```bash
pip install -e .
```

預設直接用中央銀行 API，不需要先準備 CSV：

```bash
pip install -e .
python momentum.py
```

如果你要改成 CSV 備援模式：

```bash
python momentum.py --no-cbc-api --domestic-rate-csv data/tw_rate.csv
```

可選參數：

- `--cbc-fx-series-id`：預設 `BP01D01`
- `--cbc-rate-series-id`：預設 `EG2AM01`
- `--no-cbc-api`：停用 CBC API，改用 CSV/Yahoo fallback
- `--domestic-rate-column`：CSV 備援模式下指定利率欄位名稱
- `--fx-ticker`：CSV 備援模式下預設 `TWD=X`
- `--fx-period`：CSV 備援模式下預設 `10y`
- `--us-series-id`：預設 `DGS1`
- `--output-dir`：預設 `artifacts`

執行後會輸出：

- 模型係數
- RMSE、MAE、directional accuracy
- 下一期報酬預測值
- 圖檔 `artifacts/prediction_vs_actual.png`

## 注意事項

- 這是一個研究型 baseline，不是交易建議。
- 台灣利率序列最好使用一致頻率與明確來源，例如 CBC、OECD 或你自己的整理檔。
- 若未來要做更嚴謹的實證，可以加入匯率波動、通膨差、利差期限結構與共整合檢定。
