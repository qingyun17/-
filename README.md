# 證據位置如何影響語言模型的查找表現？

AT4 期末整合報告。實驗對同一題保留同一批鍵值紀錄，移動目標紀錄，測量 Qwen2.5-0.5B-Instruct 的取值正確率。主實驗比較 9、33、65 筆紀錄的首位、中位與末位，延伸實驗比較 65 筆條件下問題區塊的位置。共有 40 個題組、13 個條件與 520 筆模型輸出。

## 檔案

- `paper.pdf` 是完整論文。
- `src/run.py` 產生固定種子題組、啟動本機推理服務並保存逐題輸出。
- `src/analyze.py` 檢查資料、計算兩種評分、重抽樣區間與配對差異，並重建圖表。
- `results/predictions.jsonl` 含每筆提示、正解、模型原始回覆、結束原因與評分。每行一個 JSON 物件。
- `results/summary.csv` 含各條件的兩種正確率、區間、錯誤計數及輸入 token 範圍。
- `results/analysis.json` 含摘要與各個配對差異。三元素陣列依序為點估計、區間下界及上界，單位為百分點。
- `results/accuracy.png` 顯示各條件的寬鬆取值率。

## 只重建表格與圖

在倉庫根目錄執行。使用 Python 3.12.7 與 matplotlib 3.9.2，從既有輸出重建結果時不需模型或網路。

```sh
python -m pip install -r requirements.txt
python src/analyze.py
```

## 從模型重新生成

1. 下載 [llama.cpp b12893](https://github.com/ggml-org/llama.cpp/releases/tag/b12893) 的 CPU 套件並解壓縮。原始實驗使用 Windows x64、build 12893、commit `103b19e9f`。Windows 套件的 SHA-256 為 `08931333f211b9210872b3f5ff7a18251947a53ef0aed5a542f8b951b2c4839d`。
2. 從 [Qwen 官方固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) 下載 `qwen2.5-0.5b-instruct-q4_k_m.gguf`。權重為 491,400,032 位元組，SHA-256 為 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。
3. 把命令中的執行檔和模型路徑替換成實際路徑。程式在本機回環位址啟動 llama.cpp 服務，完成後會關閉服務。若連接埠已被使用，改用 `--port`。輸出檔須是新檔，避免覆蓋原始結果。

```sh
python src/run.py --server path/to/llama-server.exe --model path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --trials 40 --threads 12 --output rerun/predictions.jsonl
python src/analyze.py --input rerun/predictions.jsonl --output rerun
```

生成設定為 CPU、2,048 token 的推理上下文、單推理槽、零溫度、32 token 的生成上限。題組亂數種子為 4102026，bootstrap 的種子為 914。不同版本、硬體和數值運算可能改變個別生成結果。以倉庫內保存的逐題輸出可精確重建報告數值。模型權重及推理執行檔由各自上游提供。

## 評分

嚴格匹配只去除首尾空白。寬鬆取值抽出獨立三位數，去除題目識別碼與重複值後，若唯一剩餘值是正解就計為答對。以題組為單位進行 5,000 次百分位 bootstrap。配對差異使用同一題在兩種條件的得分差。

