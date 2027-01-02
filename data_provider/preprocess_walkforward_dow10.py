"""
preprocess_walkforward_dow10.py
================================
Walk-Forward 實驗專用前處理。

與原前處理的差異：
  1. 期間拉長到 2012-01-01 ~ 2025-01-10
     （第一個 origin = 2018-01-02，需往前 1,260 個共同交易日 → 約 2013-01）
  2. 額外輸出 OHLC 原始價格檔（Close/High/Low），供
     - 價格重建的唯一 seed（2017 最後一個共同交易日的真實 Close）
     - 與真實股價比較繪圖
  3. dropna() 後的索引即為 10 檔股票的「共同交易日」

特徵定義與訓練時完全一致：
  rclose = log(C_t / C_{t-1})
  rhigh  = log(H_t / C_t)
  rlow   = log(L_t / C_t)

輸出：
  ./datasets/prediction/data_finance/dow10_wf_returns.csv   (date + 30 features)
  ./datasets/prediction/data_finance/dow10_wf_ohlc.csv      (date + 30 price cols)
"""

import os

if __package__:
    from . import dow10_preprocessing as dow
else:  # python data_provider/<script>.py
    import dow10_preprocessing as dow

TICKERS = dow.TICKERS
OUTPUT_DIR = dow.OUTPUT_DIR
START_DATE = "2012-01-01"
END_DATE   = "2025-01-10"   # yfinance 的 end 為 exclusive，多抓幾天確保含 2024-12-31

RETURNS_CSV  = os.path.join(OUTPUT_DIR, "dow10_wf_returns.csv")
OHLC_CSV     = os.path.join(OUTPUT_DIR, "dow10_wf_ohlc.csv")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    prices = dow.download_prices(START_DATE, END_DATE)
    # Shift between consecutive complete trading days, even across a missing quote.
    prices = prices.dropna()
    print(f"共同交易日筆數（Close/High/Low 皆完整）: {len(prices)}")
    feat_df = dow.log_features(prices)

    pred_mask = (feat_df.index >= "2018-01-02") & (feat_df.index <= "2024-12-31")
    n_pred    = int(pred_mask.sum())
    n_hist    = int((feat_df.index < "2018-01-02").sum())
    print(f"\n預測期 2018-01-02 ~ 2024-12-31 共同交易日: {n_pred} 天 (規格為 1761)")
    print(f"第一個 origin 之前可用歷史天數: {n_hist} 天 (需 >= 1260)")
    if n_pred != 1761:
        print(f"⚠️  實際天數 {n_pred} != 1761；walk_forward_dow10.py 會依實際天數推導期數與最後一期長度。")
    if n_hist < 1260:
        raise ValueError(f"歷史天數不足：{n_hist} < 1260，請把 START_DATE 往前調。")

    feat_df.reset_index().to_csv(RETURNS_CSV, index=False)
    print(f"\n✅ Log-return 特徵已儲存：{RETURNS_CSV}  shape={feat_df.shape}")

    ohlc_df = dow.aligned_prices(prices, feat_df.index)
    ohlc_df.reset_index().to_csv(OHLC_CSV, index=False)
    print(f"✅ OHLC 價格已儲存：{OHLC_CSV}  shape={ohlc_df.shape}")

    seed_date = feat_df.index[feat_df.index < "2018-01-02"][-1]
    print(f"\n價格重建 seed（2017 最後一個共同交易日）= {seed_date.date()}")
    print(ohlc_df.loc[seed_date, [f'{t}_Close' for t in TICKERS]].round(2).to_string())


if __name__ == "__main__":
    main()
