# G05.5　QuantClaw 四類任務離線重播

[重播命令](../README.md#g055-quantclaw-四類任務離線重播) · [彙總 JSON](g05-quantclaw-router.json) · [四類設定](../configs/quantclaw.json) · [G05.4](g05-full-development.md)

**建議保留四類分配作工程對照，暫不採用為合格 baseline。** Content Only 在 284 題答對 245 題，Macro 86.27%，95% 區間 [82.22%, 89.94%]。比固定 TAQ-8 多 16 題、比 TAQ-16 多 25 題，與全 W8 同分。比同配比 Random 高 3.79 個百分點。請求 K 15.86、token K 14.64，均在 16 以內。**Math 未達既有品質門檻**，即使分類完全正確也一樣。

這是依 G05.4 子題型結果提出的探索性假設，在同一份 development 資料上重播。沒有更動原 E1b 規則、使用 validation 或 private test。所有答案均來自舊紀錄，新增 GPU 卡時為 0。

## 哪些分配有效

Math、Logic 各 142 題，Macro 各占一半。四類只供配置選擇及診斷。數字為答對率，Random 為期望值。

| 策略 | Math | Logic | Macro | 答對數 | 請求 K | Token K |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 94.37% | 76.06% | 85.21% | 242 | — | — |
| W8 | 94.37% | 78.17% | 86.27% | 245 | **32.00** | **32.00** |
| 固定 TAQ-8 | 92.96% | 68.31% | 80.63% | 229 | 8.00 | 8.00 |
| 固定 TAQ-16 | 90.14% | 64.79% | 77.46% | 220 | 16.00 | 16.00 |
| 兩類 Oracle (24,8) | 92.25% | 68.31% | 80.28% | 228 | 16.00 | **16.84** |
| 四類 Oracle | 92.96% | 79.58% | 86.27% | 245 | 15.86 | 14.64 |
| **QuantClaw Content Only** | **92.96%** | **79.58%** | **86.27%** | **245** | **15.86** | **14.64** |
| QuantClaw Full Prompt | 92.96% | 79.58% | 86.27% | 245 | 15.86 | 14.64 |
| 答案格式規則 | 92.96% | 79.58% | 86.27% | 245 | 15.86 | 14.64 |
| 同配比 Random | 93.42% | 71.54% | 82.48% | 234.24 | 15.86 | 15.65 |

W8 兩項預算超標，(24,8) 僅 token 加權超標。TAQ-8 的請求 K 約為主實驗的一半。K 僅代表 32 個區塊中的 W8 層數，不推算線上延遲、吞吐量或顯存。

![Macro 與請求加權 K，重疊點合併標示](g05-quantclaw-accuracy.svg)

### 四類 Oracle 從原始紀錄重算

| 題型 | 選用配置 | Oracle 及兩種實測 Router | 固定 TAQ-8 | W8 |
|---|---|---:|---:|---:|
| Math | TAQ-8 | 132/142 (92.96%) | 132 | 134 |
| Boolean | W8 | 40/51 (78.43%) | 34 | 40 |
| Web of Lies | W8 | 35/42 (83.33%) | 25 | 35 |
| Logical Deduction | TAQ-8 | 38/49 (77.55%) | 38 | 36 |

相對固定 TAQ-8，全部淨增益來自 Boolean 多 6 題及 Web of Lies 多 10 題。相對全 W8，Math 少 2 題，Deduction 多 2 題。四類 Oracle 只用真實類別查固定映射，沒有逐題選擇正確答案。

### 差距與品質門檻

| Content Only 減參考 | Macro 差距 (pp) | 雙側 95% 區間 (pp) |
|---|---:|---:|
| FP16 | +1.06 | [−2.46, +4.58] |
| W8 | 0.00 | [−2.83, +3.07] |
| 固定 TAQ-8 | +5.63 | [+2.35, +9.25] |
| 固定 TAQ-16 | +8.80 | [+4.13, +13.60] |
| 兩類 Oracle (24,8) | +5.99 | [+1.84, +10.27] |
| 四類 Oracle | 0.00 | [0.00, 0.00] |
| 同配比 Random | +3.79 | [+1.34, +6.39] |

沿用 G05.4 的 [PairedBootstrap](../src/taqclaw/comparison.py)，在 Math 142 個來源、Logic 113 個來源內分別成對重抽完整來源 10,000 次，seed 20270102。雙側區間採 2.5% 和 97.5% 分位數。未校正多重比較或同一開發集選策略的偏差。

每任務相對 FP16 點差須 ≥ −1 pp 且單側 95% 下界須 > −2 pp。Math −1.41 pp，下界 −5.63 pp，兩項皆未達。Logic +3.52 pp，下界 −0.69 pp，通過。完整集所有候選均未通過兩任務門檻。優先查 Math 在 TAQ-8 的損失，單靠修正本次的分類錯誤無法改善這項差距。

每個 Random 分別取該策略的 W8 請求占比 p，逐題計算 p × W8 正確值 + (1−p) × TAQ-8 正確值。本次 Oracle、Content、Full 和格式規則都選了 191 次 TAQ-8、93 次 W8，四組期望相同。固定各自的 p 重抽來源，區間不含額外擲幣變異。Token K 採 Σ(K × 長度) / Σ長度，長度為該配置的輸入加生成 token。隨機組先取分子、分母各自期望再相除。同請求比例仍有長度差異。

## 分類錯誤與格式洩漏

| 輸入 | 分類正確 | Accuracy（95% 區間） | Macro F1 | 誤分 | 換配置 | 對轉錯 | 錯轉對 | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Content Only | 227/284 | 79.93% [74.85, 84.61] | 65.62% | 57 | 0 | 0 | 0 | 0% |
| Full Prompt | 223/284 | 78.52% [73.35, 83.36] | 62.12% | 61 | 0 | 0 | 0 | 0% |
| 格式規則 | 284/284 | 100% [100, 100] | 100% | 0 | 0 | 0 | 0 | 0% |

![兩種輸入的四類混淆矩陣，列為真實類別，欄為預測](g05-quantclaw-confusion.svg)

| 真實類別 | Content Precision | Recall | F1 | Full Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Math | 97.16% | 96.48% | 96.82% | 96.48% | 96.48% | 96.48% |
| Boolean | 100% | 5.88% | 11.11% | 0% | 0% | 0% |
| Web of Lies | 46.67% | 100% | 63.64% | 45.16% | 100% | 62.22% |
| Logical Deduction | 90.00% | 91.84% | 90.91% | 89.80% | 89.80% | 89.80% |

- Content 有 48 題 Boolean 被判為 Web of Lies，兩者都用 W8。另外 9 題在 Math 與 Deduction 間混淆，兩者都用 TAQ-8。配置逐題與 Oracle 相同。若未來拆開這些映射，尤其要留意極低的 Boolean 召回率。
- 完整尾行單獨即可辨識全部類別，存在明確捷徑。加入尾行後官方 Router 多錯 3 題 Boolean 和 1 題 Deduction，分類差 −1.41 pp，成對 95% 區間 [−2.94, −0.33]。本次沒有觀察到它從格式獲益。Full 沒有預測任何 Boolean，零分母的 Precision 和 F1 記 0。
- 主實驗只移除 [questions.py](../src/taqclaw/questions.py) 自動附加的完整尾段，保留原文及選項。Full 使用未改動的 Question.prompt。格式對照只看尾段。所有 Llama 輸入、輸出與 G04.2 current 評分規則維持原樣。

## CPU 成本與重現

![兩種輸入的 CPU 分類 P50 與 P95](g05-quantclaw-latency.svg)

Intel Xeon Silver 4210R，PyTorch CPU 8 執行緒，逐題交替先後順序。Content P50/P95 為 204.2/275.9 ms，Full 為 209.2/353.9 ms。共用冷啟動 19.35 秒，包含匯入、載入本機模型、建立及載入 index，排除下載與檔案校驗。分類程序峰值 RSS 2,008 MiB。延遲涵蓋單次 adapter 呼叫，含官方進度輸出重導至檔案。沒有量測線上服務。

另開程序重建 index 並重跑分類，兩個 index 檔案雜湊、568 筆預測類別、confidence 及 top-k 均相同。重跑冷啟動為 11.42 秒，顯示啟動成本會波動。圖表與 JSON 保留第一次量測。

- [官方 EmbeddingTaskRouter](https://github.com/SparkEngineAI/QuantClaw-plugin/blob/81f9f5770cd416dbb30f6092846f7ca47f2d581b/router/embedding_task_router.py)，MIT，commit `81f9f5770cd416dbb30f6092846f7ca47f2d581b`。使用 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) 本機快照，revision `5617a9f61b028005a4858fdac845db406aefb181`，[十個檔案雜湊](../configs/bge-m3.sha256)。明確指定 CPU。
- 英文類別描述及關鍵字在分類前固定，未用開發題調整。設定 SHA-256 `f3a462fcd1f75a0196c48246f033cbfb73d346418d6ef934e23487b41e1cf8b6`。JSON 的 `manifest.index` 以 metadata 和 embedding 檔案雜湊識別 index，另記錄套件版本。
- [Adapter](../src/taqclaw/quantclaw.py) 只接收字串，呼叫官方 predict(top_k=4)。confidence 為含關鍵字加分的診斷分數，未作機率或分配門檻。逐題異常或無效回傳獨立計數，改用 TAQ-8。安裝或版本錯誤直接停止。
- [預測程序](../src/taqclaw/router_predictions.py) 先固定 manifest、題序雜湊、兩種輸入的預測及格式對照，最後寫摘要。[評測程序](../src/taqclaw/router_replay.py) 核對摘要後呼叫 development_report.verify_runs()，驗證 96 + 1,608 筆，依完整題號與配置查表。JSON 的 `freeze` 記錄摘要，`routers` 記錄分類品質，`policies` 提供各配置、配比對照、誤分翻轉及成對區間。逐題檔案只留本機。
