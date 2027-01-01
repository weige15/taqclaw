# 第一版實驗約定

G01 只驗證安裝與合成預算。下列設計取自本機任務清單，供後續實作核對。
[內建 TOML](../src/taqclaw/experiment.toml) 保存模型、解碼與 K 的建議值。尚未凍結實驗或取得模型成績。

## 比較時固定什麼

- 使用 Python 3.11、Llama 3.1 8B Instruct、PyTorch 與 Hugging Face Transformers、同一份原始權重、相同題目與模板。Transformer 區塊編號 0–31，K 個用 W8，其餘用 W4。embedding、輸出頭和未調整部分保持一致。另列全 W4、全 W8 和 FP16，品質以 FP16 為參考。
- Activation 和 KV cache 均用 FP16。採 greedy 解碼，輸入上限 1,024 tokens，輸出上限 512 tokens，關閉跨題前綴快取。
- Math、Logic 等權，先用獲准的 GSM8K 和 BIG-Bench Hard 開發資料。先各抽少量題核對評分，再按成對分數波動估算獨立來源數。按原始來源分組，互斥分成搜尋校正、開發選擇、獨立驗證。各方案使用相同來源和同等總量的校正資料。只用前兩份調整方法，獨立驗證不得回饋同輪選擇。競賽私有測試集保持封存。
- 第一版暫緩 Reading、Coding、長輸入及隱藏任務。不微調模型、不按逐題難度選精度，不開發 CUDA 核心、Jev API 或排程器。

### 資料選用

G02 先驗證整個公開資料池，再建立等量清單。正式實驗在每份切分內取 Math、Logic **相同題數**，共用與專屬排名使用同一批校正題。校正只算排名，開發只做檢查、估算與選擇。單卡檢查用開發題各 8 題。依開發集逐題分差估算驗證題數，在開啟獨立驗證前鎖定抽樣規則、題數、題目清單雜湊與評分方式。G02 的 validation 清單是候選池，正式使用量待 G05 估算。

### 權重量化與還原

每套配置從原始權重重新建立，禁止重複量化。按區塊 0–31 的 `bit_map`，只處理區塊內線性層的權重，偏置不變。每項為 4 或 8，K 是 8 的個數。全 W4、Mixed-16、全 W8 對應 K=0、16、32。原始 FP16 參考完全跳過量化。

按 [TAQ QuantLinearWB](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L363-L473) 實作以下規則。G03 已核對 CPU 小型張量，真實模型待驗。

1. 轉 FP32，每個輸出列沿輸入維每 128 值一組，尾端補零後求組內最小值 m 和最大值 M。
2. 令 Q = 2ᵇ − 1，b 為該層位元。若 M − m 小於 1e−8，以 1 代替此差值。縮放 s 為差值除以 Q，浮點零點 z = −m / (s + 1e−12)。
3. 對 x / (s + 1e−12) + z 用 `torch.round` 取整，限制到 [0,Q] 得 q。將 (q − z) × s 轉 FP16，裁掉補齊部分後再做矩陣運算。保存分組、取整、縮放、零點規則及配置雜湊。

先以 RTX 3090 24GB、batch size 1、單卡一次一套配置規劃。耗時和顯存只估算實驗資源，不能用平均 K 或位元數推算加速、顯存節省或服務量。MixedServe 不在方案 A 範圍內。

## E0、E1 和 E2

TAQ-IS 在離線校正時計算各層重要性，按排名取前 K 層。共用排名用兩類等量混合校正，專屬排名按任務分開校正。表中的 K 依 Math、Logic 排列。

| 方案 | 任務來源 | 排名 | K | 比較目的 |
| --- | --- | --- | --- | --- |
| E0 | 不看任務 | 共用 | (16,16) | 固定主對照，另從 8、16、24 選最佳合格共用配置 |
| E1a | 評測端真實標籤 | 專屬 | (16,16) | 對 E0 比層位置 |
| E1b | 評測端真實標籤 | 共用 | 開發集選一對 | 對 E0 比層數分配 |
| E1c | 評測端真實標籤 | 專屬 | 沿用 E1b | 對 E1b 比相同層數下的排名 |
| E2 | QuantClaw Python Embedding Router | 沿用所選 E1 | 沿用同一對照表 | 對該 E1 比辨識損益 |

1. E1 為 Oracle，只有評測端可見真實標籤。先用共用排名在開發集從 (8,24)、(16,16)、(24,8) 選 E1b，E1c 沿用。若選 (16,16)，E1b 等同 E0，E1c 等同 E1a。相同設定與精度表可重用逐題結果。只在開發集選 E2 跟隨的 E1 版本。
2. 建議先淘汰任一任務品質未達標者，再按兩任務等權平均分數排序，同分先選平均 K 小者，再依事前固定順序。預先寫下全數失敗時的診斷方式，無合格者明列「尚無合格 baseline」，檢查評分、精度落差與樣本量。
3. 開啟獨立驗證前凍結配置、候選處理、比較規則及分類參數並記錄雜湊。E2 僅傳 prompt，排除題號、來源、答案、真實標籤及未來請求。用固定表將預測映射至兩套配置，失敗預設也從這兩套指定。分類分數不能直接當成正確機率。
4. 按任務報相對 FP16 差距、成對區間、最差任務和等權平均。等權平均 K 為 16，誤分或流量變化會改變實際值。另報請求與 token 加權的 W8 使用量、輸入輸出長度、實際 GPU 秒數和顯存峰值。預算不等須標出，不可宣稱同成本勝出。分清模擬、離線推算與線上實測。
5. 驗證前將設定寫入本機 `freeze.json`。每題保留兩套可能配置的答案，包含誤分時會用的配置。E2 在 CPU 分類後查表，缺紀錄或雜湊不符即停止。比較 E2 對 E0、所選 E1，以及按 E2 整體配置比例加權每題各配置實測分數的隨機對照。若兩類映射相同，分類不改變答案。
6. 請求平均 K = ΣKᵢ / N，token 加權 K = Σ(tᵢKᵢ) / Σtᵢ，兩者均列出與 16 的差。記錄輸入和生成 token 數，凍結前確定 tᵢ 的計數口徑。

## 上游核對清單

以下為規劃指定版本，G01 未匯入、執行或散布上游程式。接入前須核對版本、介面與授權，保留上游原狀。

| 參考 | 後續核對 |
| --- | --- |
| [TAQ a059040](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py) | 核對 score_layers_taq、taq_allocate_bits 的有效 token、抽樣、資訊量、穩定度、標準化與同分規則。上游百分比至少取一層，K=0 要另行處理。 |
| [QuantClaw-plugin 81f9f57](https://github.com/SparkEngineAI/QuantClaw-plugin/blob/81f9f5770cd416dbb30f6092846f7ca47f2d581b/router/embedding_task_router.py) | CPU EmbeddingTaskRouter，預設 BAAI/bge-m3。用 predict 回傳的 predicted_task_type_id 查表，另量分類延遲與記憶體。 |
| [GSM8K](https://github.com/openai/grade-school-math) 和 [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) | G02 已鎖定下列公開版本與使用範圍。 |

## 執行前待確認

- G02 已固定讀取、評分及重抽規則。正式樣本量待成對試跑。試跑候選值為每任務相對 FP16 平均差至少 −1 個百分點，依來源成對重抽的單側 95% 下界高於 −2 個百分點，方法間另報雙側 95% 區間。小樣本只供試跑。
- 待定項目包括正式驗證用量、模型校正批次與抽樣參數、模型與 tokenizer revision、聊天模板、生成種子、權重雜湊及 CUDA wheel。核對量化數值後鎖定設定。可用 `.[model]` 的版本作實機候選，正式執行須記錄完整套件版本。
- G05 起才試用品質門檻。正式門檻、候選同分順序、分類模型修訂、類別描述、關鍵字、門檻、分類同分處理與失敗預設配置均待凍結。

## 本機操作與續跑

- 每次只做指定 Goal，先讀專案指示、現有程式和進度。保留使用者變更，不推送、不開 Issue 或 PR。權重、題目、解答、逐題結果、金鑰和租機資訊放在忽略的 local/ 下。
- 每次實驗給唯一 run ID，保留設定、資料與版本雜湊及可安全續跑的檢查點。換機先核對，避免同時寫進度或共用同一張卡。完成或遇阻都更新[進度](progress.md)，列出版本、變更、命令、通過與未通過項、卡時、剩餘問題和下一條命令。
- 只用已分配的卡與預算。先小量測 GPU 秒與顯存峰值，依剩餘題數估算。無大批次時限先停在小規模檢查，提供預估卡時及續跑命令。不自行增租或使用計費 API。逐卡加總實際占用時間，含失敗重跑。
- 失敗時留最小重現案例，修正後重跑。缺依賴先做獨立工作並列缺項。不得改門檻、刪失敗題、改用較容易的驗證集或用模擬補實測。

<a id="G02"></a>
## G02 資料與計分規則

### 版本和來源

- Math 僅用 [GSM8K 3101c7d 的 train.jsonl](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)，取 `question` 和 `answer` 最後一個 `####` 之後的數字。
- Logic 選用 [BIG-Bench Hard 9ee07bd](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh) 的 `boolean_expressions`、`web_of_lies`、`logical_deduction_three_objects`，取 `examples` 的 `input` 和 `target`。三份都是公開 benchmark，本機自行切分，沒有假設上游提供 dev。兩庫根目錄均列 MIT，見 [GSM8K LICENSE](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE) 和 [BBH LICENSE](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/9ee07bd481feebf959a6b59d61ea57bdcf30964d/LICENSE)。保留 BBH canary，僅供本機評測，勿併入訓練語料或提交題庫。
- [questions.py](../src/taqclaw/questions.py) 列出四份檔案的 commit、SHA-256、題型與模板。只在指定 `--fetch` 時下載缺檔。版本不符立即停止，保留原檔，請先將不符的檔案移到另一個本機目錄再下載。
- 上游沒有共用原題 ID。以 NFKC、casefold、合併空白後的完整原題取 UTF-8 SHA-256 作 `id`。來源 `source` 用同法處理題幹，三物件推理去掉 `Options:` 起的選項，讓共用情境的不同問法留在一起。其他三類採全文。這只能防已識別的重複，無法保證語意改寫或模型預訓練未見過。
- `SHA256("20270101:" + source)` 轉整數模 10，0–5 為 calibration、6–7 為 development、8–9 為 validation。分組與順序無關，比例約 6/2/2。重複 ID、來源跨任務或切分、相同正規化 prompt 跨切分皆停止。抽樣前先驗全池，避免抽掉衝突題後掩蓋資料錯誤。CLI 只對 development 評分，未凍結前禁止用 validation 做模型比較。
- 評測端持有 `id, source, split, task, method, prompt, gold`。使用 `q.route(predict)` 逐題呼叫，唯一參數是字串 `q.prompt`。模板為 `{question}\n\nEnd with a separate line: Final answer: <{form}>`，依序代入 number、True or False、Yes or No、A, B or C。指示隨題目公開，無附加任務標籤或解答。

### 等量抽樣、G04 與 router

1. 每份切分先按 `SHA256("20270101:balance:" + id)` 升冪排序。兩類都取較小類別的題數，保留混排順序。此版本保留所有 Logic 題，只縮減一題一來源的 Math。來源只屬於一份切分。舊版全池與新版名冊的分母不同。
2. 在等量開發集內依 `SHA256("20270101:g04:" + id)` 升冪掃描。每個來源至多一題，Math 取 8，Logic 取布林 3、說謊推理 3、三物件演繹 2，涵蓋所有答案格式。來源不足就報錯，不借用其他切分。排序和選取不讀答題結果。
3. `g04.jsonl` 的 SHA-256 按檔案原始位元組計算。JSONL 用 UTF-8、鍵名升冪、Python json.dumps 預設分隔符、ensure_ascii=False，每行含尾端 LF。每份切分及 G04 都輸出 `router/` 對應檔，僅含相同的 prompt，順序一致。路由端不得接收檔名、行號或其他欄位。
4. `report.json` 記錄每份清單與設定雜湊，`manifest.sha256` 最後寫入，含報告校驗碼。重跑相同輸入時沿用已驗證的公開快取，保留獨立 run ID。續跑先核對校驗碼，不使用未完成的目錄。

### 評分與比較

1. 推論端負責以固定 tokenizer 計數。超過 1,024 輸入 tokens 不送模型，記 `input_truncated`。輸出因 512 tokens 上限停止記 `output_truncated`。兩旗標預設 false，評分器不從字數猜測。任一截斷都計零，輸入優先。無紀錄、缺 text 或全空白算 missing。無效 JSON、欄位型別、未知 ID、無效標準答案視為資料錯誤，停止整次執行。以檔案順序保留每個 ID 第一筆，後續只增加 replays。
2. 允許單獨答案，或推理後使用行首唯一的（容許空格或 tab 縮排） `Final answer:` 或 `####`。只正規化標記後的完整內容，忽略大小寫、邊界空白及一個句末句點。多重標記、含糊或不合規的答案計 malformed。可解析但不等於標準答案計 wrong。只有 correct 得一分。
3. number 以精確有理數比對，最多 256 字元，接受正負號、十進位數、合法千分位、數字前的美元符號或整數分數，拒絕零分母、科學記號與額外單位。boolean 僅 True/False，yes_no 僅 Yes/No，choice 僅 A/B/C，可加一對括號。
4. 預設按開發題 ID 排序取 Math 前 9、Logic 各型前 3，逐一測試改寫標準答案、有效錯答及格式錯誤。正式比較以同一份完整名冊對齊，任務內逐題平均，兩任務等權。accuracy 為 0–1，分差為候選減參考的百分點。
5. [comparison.py](../src/taqclaw/comparison.py) 按任務和來源排序，種子 20270102。每輪各任務有放回抽取原來源數，兩系統共用抽樣，整組帶入來源下所有題目，依當輪總題數計分差。每輪再等權平均任務分差。共 10,000 輪，以含端點線性插值取 2.5% 和 97.5% 為雙側 95% 區間，5% 為單側 95% 下界。來源少或觀察差全相同時，區間不能用來保證泛化。

<a id="G03"></a>
## G03　TAQ-IS 的 CPU 實作

[taq.py](../src/taqclaw/taq.py) 對照 [TAQ a059040 的計分與配置函式](https://github.com/amit1221levi/TAQ_You_Had_One_Job/blob/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py#L617-L821)。輸入從模型的 hidden_states[1:] 開始。上游預設每批 8 題，本介面保留呼叫者的批次界線。呼叫者負責校正來源、tokenizer、截斷及模型 eval 模式。

1. 依批次、層號順序，按題目再按位置取 attention_mask 轉布林後為真的 token，轉 float32。缺 mask 時全取。空批的有效 token 數若為零就跳過統計，整個排名都無有效 token 時兩項分數為零，應檢查 `valid_tokens` 再使用。
2. 每層每批超過 128 個有效向量才用 CPU torch.randperm 取前 128。每層的蓄水池跨批保留最多 256 個候選，填滿後第 t 個候選從 0 到 t−1 均勻抽一個位置，落在池內便替換。共用、Math、Logic 各自以同一 seed 初始化獨立的 Python 和 PyTorch 亂數流，每個排名內各層依序消耗這兩個流。
3. 資訊量 H 將池中 n 個向量逐特徵置中成 Z，依上游實際程式求 ZᵀZ/n 的特徵值，負值截零。令 ε=1e−12，p 為各特徵值除以總和加 ε 的結果，H = −Σ p ln(p+ε)。少於兩筆或零譜時為零。保留 D×D 矩陣計算以核對浮點結果，大隱藏維度的 CPU 成本待測。
4. 穩定度 S 使用抽樣前所有有效元素。每批以 float32 求和及平方和，跨批用 Python float 累加，S = −max(0, E[x²]−E[x]²)。兩項各自跨 32 層扣除均值，除以 √(樣本變異數 + ε)，變異數分母 31。合併分數各占一半，降序排列，同分層號小者優先。上游沒有實際保留頭尾層。
5. 上游百分比取 ceil 後至少一層。這裡只接受整數 K，8、16、24、32 分別對應 25%、50%、75%、100%。K=0 直接全 W4。其他差異包括拒絕非正池容量、無效張量及非有限平方和，特徵分解失敗直接報錯，上游會將該層 H 設為零。
6. 輸入雜湊依序納入各批任務、題數、有效 token 數和各層有效 float32 內容的摘要。排名設定雜湊覆蓋輸入摘要、範圍、演算法版本、torch 版本、參數、分數及排名。每個配置再對 `ranking_sha256`、`k`、`bits` 取 SHA-256。JSON 按鍵排序且無額外空白。實際使用仍需另記題目清單、模型與 tokenizer 修訂。

### G03 量化介面與配置

[quantize_dequantize](../src/taqclaw/quantization.py) 接受單一非空 CPU 浮點矩陣。依上方量化規則以 FP32 運算，取最近整數，恰好在中點時取偶數。小於 1e−8 的範圍換成 1，包括常數組。最後裁去補零並輸出 FP16。只在新建的暫存張量上原地運算，不改動原始權重。每套精度表皆須從原始矩陣建立。

上游將 W4 兩碼打包成一個 byte，再解包還原。本機保留整數值在 FP32 暫存中直接還原，不保存壓縮權重。只接受整數 4、8 和正整數組長。W4 要求偶數組長以相容上游配對。非正組長在上游會被調為 1，本機直接報錯。拒絕非有限組距與溢位的 FP16 結果。對照測試涵蓋單元素、常數、極小範圍、補零、不連續矩陣、取整中點與 32 層的五份精度表。

`rank --save-g04 FILE` 將合成 shared 排名的 K=16 精度表存為 `bit_map`，與排名報告中該方案的 `bits` 相同。匯出檔的 `config_sha256` 涵蓋除自己外的全部欄位，包含用途、合成標記、種子、排名雜湊、K、精度表和量化設定。計算時使用 UTF-8、JSON 按鍵排序、無額外空白。檔案本身另用 SHA-256 核對。此配置只供推論檢查。

### 重跑上游核對

[指定提交的檔案樹](https://github.com/amit1221levi/TAQ_You_Had_One_Job/tree/a05904001cab378f9de3f1dc46e65f75d4c989a2) 沒有 LICENSE 或 COPYING，README 和目標程式未找到明示散布授權。授權待確認，保留上游檔於 Git 忽略的 local/，套件不包含上游原碼。[核對工具](../tools/check_taq.py) 先驗 SHA-256，再以 AST 只載入指定的排名、精度配置、量化和必要輔助定義。用模擬 tokenizer 和模型回傳相同的 mask 和張量，無需權重、datasets 或 transformers。

```bash
mkdir -p local
curl -fsSL https://raw.githubusercontent.com/amit1221levi/TAQ_You_Had_One_Job/a05904001cab378f9de3f1dc46e65f75d4c989a2/TAQ-9217/run_taq_icml.py -o local/upstream.py
CUDA_VISIBLE_DEVICES='' python tools/check_taq.py local/upstream.py
```
