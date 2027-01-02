"""
diffusion_data_preprocessing_dow10.py
======================================
為 DOW Jones 10 支股票進行資料前處理，輸出 dow10_returns.csv。

特徵計算方式與原始 financial_returns.csv 相同：
  rclose = log(adj_close_t / adj_close_{t-1})
  rhigh  = log(high_t  / adj_close_t)
  rlow   = log(low_t   / adj_close_t)

訓練期間：2010-01-01 ~ 2023-12-31
輸出特徵數：30 (10 stocks × 3 features)
欄位順序：AAPL_rclose, AAPL_rhigh, AAPL_rlow, AMGN_rclose, ...
"""

import os

if __package__:
    from . import dow10_preprocessing as dow
else:  # python data_provider/<script>.py
    import dow10_preprocessing as dow

TICKERS = dow.TICKERS
OUTPUT_DIR = dow.OUTPUT_DIR
START_DATE = "2010-01-01"
END_DATE   = "2023-12-31"

OUTPUT_CSV  = os.path.join(OUTPUT_DIR, "dow10_returns.csv")
PRICE_CSV   = os.path.join(OUTPUT_DIR, "dow10_adj_close.csv")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    prices = dow.download_prices(START_DATE, END_DATE)
    # Shift before removing missing rows. A missing close invalidates the next return.
    feat_df = dow.log_features(prices)
    feat_df_out = feat_df.reset_index()  # 把 date 從 index 移到欄位
    feat_df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Log-return 特徵已儲存：{OUTPUT_CSV}")
    print(f"   Shape: {feat_df_out.shape}  (rows × cols, 30 features + 1 date)")

    # 同時儲存初始 adj_close（用於生成時反推絕對股價）
    prices["Close"].dropna().to_csv(PRICE_CSV)
    print(f"✅ Adj Close 已儲存：{PRICE_CSV}")

    # ==========================================
    # 簡單統計確認
    # ==========================================
    print("\n=== 簡單統計（rclose 部分）===")
    rclose_cols = [f"{t}_rclose" for t in TICKERS]
    print(feat_df[rclose_cols].describe().round(5))


if __name__ == "__main__":
    main()
