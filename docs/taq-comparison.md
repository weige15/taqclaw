# 官方 TAQ 與 taqclaw 的實作核對

**G04 的單卡生成與權重驗收仍有效，無須重跑。** 用同一組合成輸入和 50% W8 預算，官方程式選出的 16 層與 G04 完全相同。再把 G04 留存的原始權重樣本送進官方量化器，86,016 個 FP16 值全部與當時從 GPU 讀回的值相等。這些檢查只支持已測的配置與樣本，沒有驗證真實模型校正排名或答對率。

## 固定來源

- [官方 repository](https://github.com/amit1221levi/TAQ_You_Had_One_Job) 以 `git@github.com:amit1221levi/TAQ_You_Had_One_Job.git` 複製到 `third_party/taq/`，以 detached HEAD 固定在 [a05904001cab378f9de3f1dc46e65f75d4c989a2](https://github.com/amit1221levi/TAQ_You_Had_One_Job/commit/a05904001cab378f9de3f1dc46e65f75d4c989a2)。
- 比對目標為 [TAQ-9217/run_taq_icml.py](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py)。Git blob 為 `aca5ff2ea835d2fb1b7ecd86779fde8e08768edd`，檔案 SHA-256 為 `423da65149b16296f3f675c22b5af023522cf7504fc8daae163784f2ea757645`。與 G03 的 `local/upstream.py` 逐位元組相同。
- 本機 taqclaw 的 HEAD 為 `7e9e239602343886b9e755e3888cd4c444ce65aa`，實作包含未提交檔案。以本次 manifest 及 G03、G04 的檔案雜湊識別實測版本。第三方目錄已忽略，該提交未附獨立授權檔，專案不收錄第三方原始碼。

## 程式對應

| 官方入口 | taqclaw 對應位置 | 核對重點 |
| --- | --- | --- |
| [score_layers_taq、_Reservoir](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L617-L784) | [taq.py](../src/taqclaw/taq.py) 的 `Batch`、`calibrate`、`_Layer.sample/information/stability` | 有效 token、抽樣、資訊量與穩定度 |
| [taq_allocate_bits](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L786-L820) | [taq.py](../src/taqclaw/taq.py) 的 `_standardize`、`_Calibration.report`、`allocate_bits` | 排名、同分順序、百分比換算、全 W4 特例 |
| [QuantLinearWB](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L363-L444) | [quantization.py](../src/taqclaw/quantization.py) 的 `quantization_settings`、`quantize_dequantize` | W4/W8 分組仿射量化、FP16 還原 |
| [quantize_with_bit_map](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L447-L471) | [inference.py](../src/taqclaw/inference.py) 的 `load_checked_model`、`reference_group` 及 [verification.py](../src/taqclaw/verification.py) 的 `verify_layers` | 區塊、線性層、嵌入與輸出頭 |
| [TAQ 呼叫端](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L1295-L1325) | [taq.py](../src/taqclaw/taq.py) 的 `simulate`、`g04_config` 及 [inference.py](../src/taqclaw/inference.py) 的 `inputs` | 合成共用排名、Mixed-16、題單與配置雜湊 |

## 哪些條件要對齊

### 排名

1. 官方從模型輸出的 `hidden_states[1:]` 排除 embedding，依 attention mask 選取有效 token。本機由呼叫者傳入相同的 32 個區塊張量與遮罩。缺遮罩時全取。每層每批超過 128 個有效向量才預抽 128 個，跨批蓄水池預設 256 個。穩定度使用抽樣前的全部有效元素。
2. 資訊量 H 依實際程式用置中後的 ZᵀZ/n 求特徵值，負值截零，再以正規化頻譜求熵。官方註解也提到 ZZᵀ/n，兩邊實作均採前者。穩定度 S 為負的母體變異數。H 和 S 各自按層做 z-score，變異數分母為 31，加入 1e−12 再開根。兩項權重各 0.5，分數越高越優先，同分先取層號小者。TAQ 分支沒有強制保留頭尾層。特徵分解例外時官方以 H=0 繼續，本機會報錯。
3. 官方主程式將 Python、NumPy 和 torch 全域種子設為 42，預設評分批次 8，預抽樣在輸入所在裝置執行。本機預設種子 20270103，shared、Math、Logic 各有隔離的 Python 和 CPU torch 亂數流，按傳入批次處理。比較時重設上游種子，固定批次順序與遮罩。替身每次提供一個預製張量批次，因此 `batch_size=1` 代表一份批次，張量本身可含多列。不能從 CPU 一致推論 GPU 抽樣、其他批次順序也會一致。
4. 官方頂層另設 FP32 矩陣乘法精度為 high。本次分別按 CPU 環境預設及 high 重跑小型對照，均通過。只執行指定定義，不執行官方資料下載、載入模型或評測主程式。

### 配置與量化

| 設定 | 官方 TAQ | taqclaw |
| --- | --- | --- |
| 預算 | `max(1, ceil(層數 × 百分比 / 100))`，預設 25% | 整數 K 限 0、8、16、24、32。0 明確全 W4 |
| Mixed-16 | 在 32 層上傳入 `top_k_8bit_percent=50` | 共用排名取前 16，`bit_map` 依實體層號排列。16 指 W8 層數 |
| 權重儲存 | 以 QuantLinearWB 替換線性層。W4 每 byte 兩碼，W8 每 byte 一碼，預設快取還原結果。16 位項跳過 | CPU 一次處理一個矩陣，略過打包，把還原結果寫回原線性層。每套重載原始權重，僅接受 W4/W8 |
| 範圍與檢查 | 支援多種模型結構，遍歷區塊內的 nn.Linear | 固定 32 層，每層 4 個注意力、3 個 MLP 投影。缺層、額外投影或嵌入與輸出頭異動均拒絕 |
| 無效輸入 | 非正組長會調為 1。W4 打包需要可配對的元素 | 拒絕非正組長、W4 奇數組長、非有限組距及還原溢位 |

兩邊皆用 FP32 沿每個輸出列的輸入維分組，預設 128，尾端補零後算最小值與最大值。範圍小於 1e−8 時用 1 代替。令 Q 為 15 或 255，s 為範圍除以 Q，浮點零點 z = −min/(s+1e−12)。對 x/(s+1e−12)+z 取最近整數，中點取偶數，夾到 [0,Q]。最後以 (q−z)×s 還原為 FP16 並去掉補齊。相同的數值不能用來推斷兩者的記憶體、載入或執行成本相同。

## CPU 核對結果

環境為 CPython 3.11.18、torch 2.8.0+cpu、NumPy 2.4.6。使用 [check_taq.py](../tools/check_taq.py) 核對固定 SHA-256 後以 AST 載入官方定義，使用模擬 tokenizer 和區塊張量。所有浮點比較均要求完全相等。

| 檢查 | 實測 |
| --- | --- |
| 6 組合成輸入 × 3 種排名 | 18 份 H、S、合併分數及完整排名逐值一致。涵蓋多列遮罩、全 padding、單向量、128 邊界、預抽樣和蓄水池替換 |
| 各排名的 K=8、16、24、32 | 72 份精度表逐層一致 |
| 各排名的 K=0 | 18 次都出現預期差異。官方 0% 仍選排名第一層，本機 32 層全 W4 |
| W4、W8 各 6 組矩陣 | 常數、微小範圍、補零、非連續、單值和取整中點，12 組最大絕對誤差 0 |
| 相同 bit_map 套用到 32 層小模型 | 5 種 K 共 160 個矩陣的最大絕對誤差 0。K=0 在此直接提供全 W4 表，與上列百分比分配測試分開 |
| G03 合成共用排名 | 官方重算 10 個有效 token，32 層分數與順序相同。預設 K=8，50% 重現 G04 全部 16 個 W8 位置 |

G04 的 W8 層號為 `0, 2, 3, 4, 7, 8, 9, 14, 15, 18, 20, 22, 24, 25, 28, 31`。這張表只用來檢查推論。G03 的 rank.json、g04.json 重建後均與原檔逐位元組相同。

### G04 實際樣本

[check_taq_evidence.py](../tools/check_taq_evidence.py) 讀取保存的原始 FP16 權重組，每組各放一列，交給官方 QuantLinearWB 打包後還原，再與 G04 記錄的 GPU 實值比較。每個矩陣只抽一組，三套配置會重用相同位置。未載入完整模型或生成新回答。

| 配置 | W4 組 | W8 組 | 比對值數 | 最大絕對誤差 |
| --- | ---: | ---: | ---: | ---: |
| W4 | 224 | 0 | 28,672 | 0 |
| W8 | 0 | 224 | 28,672 | 0 |
| Mixed-16 | 112 | 112 | 28,672 | 0 |

核對 G02 題單、G03 設定和 G04 記錄的雜湊後，原有 48 筆輸出仍涵蓋相同 16 題與 3 套配置，無缺失或重複。W4 有 2 筆、Mixed-16 有 3 筆在 512 tokens 截斷，W8 無截斷。原有風險保留。官方評測使用 TriviaQA、MMLU-Pro、CodeMMLU，demo/full 的輸入上限 512、生成上限 1,024。G04 使用 GSM8K、BBH 開發題與聊天模板，輸入 1,024、生成 512。兩者的資料、解碼和評分流程不同，G04 不提供官方 benchmark 或正式品質結論。

## 建議修改項目（本次未變更演算法）

1. 保留整數 K 和全 W4 特例。跨工具交換時附明確的 bit_map 與 K，避免把官方預設 25% 當成 Mixed-16。
2. 真實校正時把批次邊界、遮罩、裝置、抽樣順序與亂數狀態和模型 revision 一起保存。遇到空有效 token 或特徵分解失敗時，先查資料與數值狀態。
3. 維持現有離線還原路徑。更動打包、快取或分組實作前，先用下列 CPU 檢查守住逐層數值。若只核對舊結果，直接讀保存的證據即可。

## 重現

在專案根目錄使用已安裝 CPU torch 與測試依賴的 Python 3.11 環境，安裝方式見 [README](../README.md)。[下載腳本](../scripts/setup_taq.sh) 預設 SSH，沒有 GitHub SSH 設定可執行 `scripts/setup_taq.sh --https`。既有目錄若非指定來源或有本機修改，腳本會停止。

```bash
scripts/setup_taq.sh
git -C third_party/taq rev-parse HEAD
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
.venv/bin/python tools/check_taq.py third_party/taq/TAQ-9217/run_taq_icml.py
.venv/bin/python -m pytest -q
```

只有持有本機 G04 證據時才需要下面的命令。它只讀取設定、雜湊與小型樣本，不需要 GPU 或完整權重。

```bash
.venv/bin/python tools/check_taq_evidence.py runs/8e0f10fcfd53b1726a59ff3f
```
