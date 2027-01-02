# 本機進度

## G05.7 競賽 baseline 可行性與路由改善空間

**2027-01-02 UTC，基於 `2eeda23`，等待 review。** [結論與評分建議](g05-feasibility.md) · [彙總](g05-feasibility.json) · [映射 CSV](g05-feasibility-mappings.csv) · [重播命令](../README.md#g057-競賽-baseline-可行性)

- 重播七套配置 × 284 題，核對 1,988 筆與 G05.5 原始預測。G05.6 的兩個 worker 雜湊獨立固定於 `92e460a`，歷史重播結果未變。新硬體需獨立實驗版本。未重新分類、校正、生成或讀取 validation、private test。新增 GPU 0 卡時。
- 真實標籤與 Content 各 1,296 種映射，沒有同過品質點估計與雙預算者。A 保留為工程對照。兩配置逐題上限比 A 多 14 題，無法用於部署。A 在 10,000 次開發集重抽有 3,823 次 Request K 超標。
- Python 3.11.16 和 3.12.3 的 JSON、CSV、四張 SVG 逐位元組相同。獨立用 NumPy 核對兩組全枚舉、兩種配置數限制的前緣、兩組逐題上限與重抽統計。逐題診斷只保留於 Git 忽略的 `local/g05-feasibility-diagnostics.json`。
- 隔離 CPU 環境下 `python -m pytest -q -rs` 全部 262 項通過。PyTorch 2.8.0+cpu、Transformers 4.57.3 執行 `python -m tools.check_development --task-ranking`，核對 1,988 筆 token 紀錄、1,344 組量化權重抽樣與 291 個 FP16 參數張量。Ruff、變更檔格式與 `git diff --check` 通過。

下次可執行 `CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python -m taqclaw.feasibility --out local/feasibility-review`。先討論試榜的流量組成、預算窗口和獨立來源容量，尚未凍結正式競賽門檻。

## G05.4 完整 development 共用排名預算比較

**2027-01-01 UTC 完成，等待 review。** [判定與統計](g05-full-development.md) · [公開摘要](g05-full-development.json) · [CPU 複核及續跑](../README.md#g054-完整開發集預算比較)

- 只讀 G05.1 Shared 排名與 development。保留 G05.3 的 96 筆，在 `local/runs/g05-development/sweep` 新增 1,608 筆。六套各 284 題，合計 1,704 筆、255 個來源。GPU 0 全程 1.9667 卡時，剩 1.0333 卡時，已釋放。無需再生成。
- 完整集固定 K 和 E1b 都尚無合格 baseline。固定 TAQ-8 多答對一題，勝過 (24,8) 的點估計。真實標籤相對隨機分配 +0.53 點，雙側 95% 區間 [−1.78, +2.93]。建議先查 Logic 說謊推理的有效錯答及截斷，暫緩 Router。未使用 validation 或 private test。
- 舊版 72 組成對區間交叉核對一致。CPU 核對 1,704 筆解碼、1,120 組量化權重抽查及 291 個 FP16 參數。中斷時逐次保存累計用量，缺失尾段只報下界，另由外層程序控管總額。

## G05.3　固定 Shared 排名的 K-Sweep

**2027-01-01 UTC 完成，等待 review。** [結果與逐題變化](g05-budget-sweep.md) · [彙總 JSON](g05-budget-sweep.json) · [生成、續跑及重算命令](../README.md#g053-共用排名-k-sweep)。基於 `df82426` 的本機變更。Python 3.11.18、torch 2.8.0+cu128、Transformers 4.57.3、CUDA 12.8。沿用 G04 模型、生成設定、開發題及 G04.2 current。只讀 G05.1 真實 Shared 排名，種子 20270103，未執行校正、完整開發集、驗證集或 Router。

- Run `local/runs/g05-budget/`，設定摘要 `9059fdc8062676d46447ea220c4ccda089387e88af6bbaf1eafa7ccf263fe7c1`，outputs.jsonl SHA-256 為 `79b50d2c24a13505ebe1a0324a7c5db08e22362f24e653748aa14ad0aee2b438`。每套 Math 8 題、Logic 8 題，96/96 唯一組合。沿用通過完整核對的 W4、W8 共 32 筆，新增三個 TAQ 配置及 FP16 共 64 筆。未沿用合成 Mixed-16。
- K=0、8、16、24、32 與 FP16 分別答對 12、13、12、12、13、14 題。五組 Oracle 任務與請求平均 K 均為 16。(24,8) 比 (16,16) 多一題，與統一 K=8 同分。只有 16 個來源，不選正式 K 或門檻。
- GPU 0，單張 RTX 3090，新增載入至清理 590.11 秒，0.1639 卡時。峰值 allocated / reserved 為 15.054 / 15.195 GiB，退出後已用 1 MiB。第一次在 CPU 核對舊輸出時發現逐 token 重取詞表大小，109.251 秒中止，尚未載入模型。改為一次快取大小再逐 token 核對，成功命令 638.721 秒。含首次預檢的全程預留上限 0.2078 卡時。六套 284 題估計 2.36 卡時。
- 原始分片重算五套量化配置共 1,120 組及 FP16 全部 291 張量相符。G04 manifest 和評分產物不變。用暫存副本各移除一筆 W8 和 TAQ-16，CPU 恢復 W8，確認只排入缺少的 TAQ-16 題號，在模型載入前攔下。不同種子拒絕續跑。完整 pytest **181 passed**。離線重算 JSON 和兩張 SVG 逐位元組一致，Ruff check、變更檔格式和 git diff --check 通過。

複核只需 CPU，無需再執行生成。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
.venv/bin/python -m taqclaw.budget_report --run local/runs/g05-budget --check-g05 --out local/review
for file in g05-budget-sweep.json g05-budget-accuracy.svg g05-budget-oracle.svg; do
  cmp "local/review/$file" "docs/$file"
done
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
```

## G05.2　多種子排名穩定性

**2027-01-01 UTC 完成，等待 review。** [結果、設定與圖表](g05-stability.md) · [九份排名及逐層統計](g05-stability.json) · [重建命令](../README.md#g052-排名抽樣穩定性)。基於 `1eccd74` 加上本機變更。以 `calibrate --stability` 在 GPU 0 跑一次。固定 G05.1 的 16 題、題序、token ID、FP16 模型與環境。每題只做一次前向，三個抽樣種子共用輸入，CPU 完成九份排名與位置重播。

- Run `local/runs/468a61e107a44a49954f3b533fdc2257/`。rank.json SHA-256 為 `7c774caa1c0e705d48e844408aa7911a84af2d74d1a44accc1abca534667966c`。20270103 完整重現三份原始報告。九份均為 32 層，所有分數有限，同範圍跨種子 Stability 和輸入摘要相同。K=8、16、24 的 27 個 bit_map 均通過。
- Math 與 Logic 在 K=16 平均換 2.33 個 W8 位置，兩任務內跨種子平均換 2.83 個。未見任務差異穩定較大。15 個沒有首 token 的池均排入前五，尚無因果或答題品質結論。未進入 910 題，未使用其他切分、生成或評分。
- RTX 3090 峰值 allocated 15.022 GiB，16 次前向 1.120 秒，載入至清理 14.095 秒。清理後可用 23,781 MiB，CPU 結算 397.650 秒，退出後 GPU 已用 1 MiB。全程 459.649 秒，預留上限 0.1277 卡時。CPU 程序峰值 RSS 19.142 GiB。
- 完整 pytest **152 passed**。兩次 CPU 彙總的 JSON 與三張 SVG 位元組一致。Ruff check、變更檔格式和 git diff --check 通過。全庫格式檢查另有未修改的 comparison.py、demo.py、test_demo.py 三檔待格式化，保留原狀。

離線複核，不需要 GPU 或重新校正。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
run=local/runs/468a61e107a44a49954f3b533fdc2257
(cd "$run" && sha256sum -c manifest.sha256)
cmp "$run/sample.json" local/runs/faf7bfb62ae4405596da568b4dfae32d/sample.json
.venv/bin/python tools/calibration_stability.py "$run" local/review
for name in g05-stability.json g05-correlations.svg g05-w8-frequency.svg g05-position-info.svg; do
  cmp "local/review/$name" "docs/$name"
done
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
```

## G05.1　真實模型 TAQ-IS 校正

**2027-01-01 UTC 完成。** [實測報告與圖表](g05-calibration.md) · [完整 JSON](g05-rankings.json)。基於 `f81abbf6f40f37752edf8ffa99f51db15b29e4e3` 和本機新增 CLI。沿用 G04 的原始 Llama 3.1 8B Instruct、tokenizer、聊天模板及 FP16。只用 G02 校正題各 8 題，16 次單卡前向，Shared 1,664、Math 835、Logic 829 個有效 token。三份均為 `simulation=false`。未生成回答、計算 Accuracy、執行 910 題或改動 TAQ-IS。

- Run `local/runs/faf7bfb62ae4405596da568b4dfae32d/`，rank.json SHA-256 為 `3e29943a3ac5ccef09590df1f831fbd7b5803fd239323c5b70503848da788d66`。三份排名、分數、精度表、雜湊和 Spearman 核對通過。Math 與 Logic 的 K=16 重疊 12 層。已記錄首 token 抽樣與高名次的關聯，尚無品質結論。
- RTX 3090 GPU 0，峰值 allocated 15.022 GiB，前向 0.903 秒、CPU 排名 131.90 秒，整個 CLI 上限 0.0522 卡時。CPU 排名期間顯存未完全釋放，退出後回到 1 MiB。新增垃圾回收和剩餘配置量記錄，未額外啟動 GPU 測試。
- [校正命令](../README.md#g051-真實模型校正) 僅執行一次。完整 CPU pytest 143 passed。以下為離線複核命令。止於 G05.1，等待 review。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
run=local/runs/faf7bfb62ae4405596da568b4dfae32d
(cd "$run" && sha256sum -c manifest.sha256)
cmp "$run/rank.json" docs/g05-rankings.json
.venv/bin/python tools/check_calibration_positions.py "$run"
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
```

## G04.2　回答品質離線評分

**2027-01-01 UTC 完成。** [評分方法、逐題變化與重現命令](g04-scoring.md)。沿用 G04 的 48 筆真實輸出，三配置各 16 題。現有評分器下 W4 12/16、W8 13/16、Mixed-16 11/16。格式錯誤依序 1、1、2 筆，輸出截斷 2、0、3 筆，無輸入截斷。

- EleutherAI lm-evaluation-harness 固定在 `65a25f43a712bceced763bcb2a1e31e16936253f`（MIT）。[下載腳本](../scripts/setup_lm_eval.sh) 已驗證新下載、重跑及拒絕覆寫本機變更。
- GSM8K 和 BBH zeroshot 的 strict-match 與既有提示不相容，三配置皆 0/16。flexible-extract 依序為 11、10、9 題答對。8 次得分翻轉都來自 Logic 推理文字。建議保留現有評分為主。這批開發題不代表官方 benchmark。
- 本機 `local/g04-scoring/` 保存 report.json 和 tests.log。上游函式逐筆核對 96/96 一致，完整 CPU pytest **125 passed**。題單及輸出雜湊未變。未啟動 GPU、重新推論、使用獨立驗證集、依延遲排名或選正式配置。止於 G04.2，未進入 G05。

## G04.1　官方 TAQ 原始碼與 CPU 核對

**2027-01-01 UTC 完成。G04 單卡生成及逐層驗收仍有效。** 詳見[官方 TAQ 實作比較](taq-comparison.md)。保留 G01～G04 的程式、演算法和產物，四份 manifest 共 42 項均通過。只用 CPU，0 GPU 卡時，無新推論、無付費 API、未 commit 或 push。

- 用 [setup_taq.sh](../scripts/setup_taq.sh) 從指定 SSH 來源複製到 `third_party/taq/`，固定 `a05904001cab378f9de3f1dc46e65f75d4c989a2`。官方 `TAQ-9217/run_taq_icml.py` SHA-256 為 `423da65149b16296f3f675c22b5af023522cf7504fc8daae163784f2ea757645`，與 G03 留存檔完全一致。另在暫存目錄驗證 HTTPS、重跑及拒絕覆寫保護。上游工作樹乾淨，`/third_party/` 已加入 .gitignore。
- 18 份排名及 72 份非零預算精度表完全一致。官方 0% 仍選一層，本機 K=0 全 W4。12 組邊界矩陣和 160 個逐層矩陣 FP16 最大絕對誤差 0。官方預設 25% 為 K=8，50% 才重現 G03 合成 Mixed-16 的 16 個 W8 位置。
- [新增的唯讀核對工具](../tools/check_taq_evidence.py) 用官方 QuantLinearWB 重算 G04 保存的 672 組、86,016 值，全部與已記錄的 GPU 抽樣相同。題單與配置雜湊吻合，48 筆唯一組合仍完整，原有 5 筆輸出截斷保留。未比對完整模型每個權重或正式校正排名。
- 本機紀錄 `local/runs/a8055dd1388e4e2283b86589c9ecd9bc/` 含 reference.log、precision.log、evidence.log、tests.log、重跑結果與 manifest.sha256。兩次 CPU 測試各 **100 passed**。CPU 預設與 high 矩陣乘法精度下的小型對照都通過。重建的 rank.json、g04.json 與 G03 逐位元組一致。

在根目錄已驗證下列命令。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
scripts/setup_taq.sh
git -C third_party/taq rev-parse HEAD
git -C third_party/taq fsck --full
ref=third_party/taq/TAQ-9217/run_taq_icml.py
git check-ignore -v "$ref"
cmp "$ref" local/upstream.py
.venv/bin/python tools/check_taq.py "$ref"
.venv/bin/python tools/check_taq_evidence.py runs/8e0f10fcfd53b1726a59ff3f
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
sha256sum -c local/runs/a8055dd1388e4e2283b86589c9ecd9bc/manifest.sha256
```

本次止於 G04.1，未進入 G05。

## 方案 A G04　單卡最小驗證

**2027-01-01 UTC，48 個唯一組合全部通過生成與解碼檢查。** 只跑 G02 固定的 16 題開發題，每套 Math 8、Logic 8。全程一張 RTX 3090 24GB（GPU 0），batch size 1。未評分、選配置、執行 FP16 對照、完整 benchmark、router、雙卡或服務測試。競賽題保持封存，未推送。

### 本機產物

執行目錄 `runs/8e0f10fcfd53b1726a59ff3f/` 已被 Git 忽略。

- `outputs.jsonl` 含 48 筆輸出，記錄題號、配置、任務、輸入 token 雜湊、生成 token ID、文字、停止狀態、長度、耗時與 CUDA 峰值。SHA-256 為 `121852864b6b452512609bda753cc77206a1446041465ee77eac782d690e482c`。
- `summary.json` 是驗收摘要。`settings.json` 保存權重分片、tokenizer、模板、題單、精度表、量化、程式、套件、硬體與解碼設定。設定摘要為 `8e0f10fcfd53b1726a59ff3f10b434b300181002054ec07aeaec53db126cd904`。
- `W4.json`、`W8.json` 和 `Mixed-16.json` 保存逐層證據與嵌入、輸出頭完整雜湊。`attempts.jsonl` 記錄每套載入到釋放的資源用量。各配置的輸出 SHA-256 在續跑前後按原有行數核對，前 16 筆、前 32 筆均逐位元組一致。

| 配置 | W8／W4 層 | 可解碼非空 | 輸出截斷 | 生成 tokens | 峰值 allocated／reserved (GiB) | 載入至釋放 (秒) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4 | 0／32 | 16 | 2 | 2,813 | 15.054／15.193 | 136.68 |
| W8 | 32／0 | 16 | 0 | 2,051 | 15.008／15.170 | 115.63 |
| Mixed-16 | 16／16 | 16 | 3 | 3,413 | 15.054／15.195 | 184.75 |

**例外與限制。** 0 重複、0 缺漏、0 空白、0 解碼失敗、0 輸入截斷、0 生成例外、0 OOM。43 筆由 EOS 停止，5 筆達到 512 token 上限，均保留並標記。逐一查看這 5 筆的結尾，均未出現指定最終答案標記。Logic `d33dcafdce` 和 Math `4417e0d053` 在 W4 與 Mixed-16 都截斷，分別出現反覆推理、重複計算或延伸敘述。Math `f67e6f8adc` 只有 Mixed-16 截斷。沒有題目在三套都截斷。這是集中在少數題目的風險，16 題不足以判定普遍性。未改提示、調長度或重跑答案。無其他未通過項。

### 模型、權重與續跑

- 核對 G02 manifest 11 項和 G03 manifest 16 項。使用上列兩項指定的 g04.jsonl 和 g04.json，無可沿用的既有推論。套件為 Python 3.11.18、torch 2.8.0+cu128、Transformers 4.57.3。模型與 tokenizer 使用本機 `meta-llama/Llama-3.1-8B-Instruct` 同一 revision `0e9e39f249a16976918f6564b8830bc894c89659`。每套重新從原始 BF16 safetensors 載入 FP16。僅量化 32 個區塊的線性權重，組長 128，還原後以 FP16 推論。Mixed-16 使用 G03 合成排名，僅檢查推論。
- 套用同一聊天模板，固定模板日期 26 Jul 2024、種子 20270104、greedy、單 beam、SDPA、每題獨立 KV cache。輸入 59–150 tokens，上限 1,024，輸出上限 512。每個題號的輸入 token 雜湊三套一致。
- 每套逐層核對 4 個注意力與 3 個 MLP 投影。每個矩陣抽一組 128 值，先從原始 FP16 以獨立公式算預期值，再讀回 GPU 實際權重。三套共 672 組、86,016 值完全一致。另用 [CPU 驗收工具](../tools/check_inference.py) 從原始 safetensors 對應位置取值重算，輸入嵌入與輸出頭全矩陣轉 FP16 後的雜湊一致。逐套用已保存證據把預期第 17 層位元改錯，三次均檢出，未新增推論。
- 依設定雜湊選擇目錄，逐題原子更新。模型釋放後 PyTorch 每次仍回報 8,519,680 bytes 配置，為避免兩套同時駐留，程式先結束程序。前兩次因尚有缺項退出碼為 1，分別驗收 16 和 32 筆。確認 GPU 回到 1 MiB 後以相同命令接續。三次各生成 16 筆，沒有重複生成。載入至釋放共 437.06 秒，約 0.1214 卡時，包含 CPU 量化。此數字不含程序初始化、權重檔雜湊及後續 CPU 驗收。顯存峰值來自 PyTorch CUDA 計數器，未換算服務效能。

### 已執行命令

從專案根目錄建立獨立環境並核對套件。保留既有 CPU 環境。

```bash
.venv/bin/python -m venv local/inference
uv pip install --python local/inference/bin/python 'torch==2.8.0' 'transformers==4.57.3' 'numpy==2.4.6' pytest
uv pip install --python local/inference/bin/python --no-deps -e .
uv pip check --python local/inference/bin/python
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
```

CPU 測試 **100 passed**，套件與靜態檢查通過。以下單卡命令共執行三次，續跑前先確認原程序結束。已有完整結果可直接用下方 CPU 命令驗收。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 local/inference/bin/python -m taqclaw.inference
```

最終程序退出碼 0，`summary.json` 的 `passed` 為 true、`reused` 為 32、`verified` 為 48、`missing_or_invalid` 為空。摘要 SHA-256 為 `135396ca8dad871d6e753e12af63a2fbfbb0e03d1498669b66015ecdecc6682b`。從首次啟動至最後退出約 24 分鐘（14:07:04–14:31:02 UTC，含啟動、兩次續跑間隔及 CPU 檔案與解碼檢查，整段單卡預留上限約 0.40 卡時）。各次退出後 GPU 0 均回到 1 MiB。最後以 CPU 單獨核對 48/48 通過，結果見 `audit.log`。下列命令已驗證，不增加推論次數。

```bash
run=runs/8e0f10fcfd53b1726a59ff3f
sha256sum -c "$run/manifest.sha256"
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 local/inference/bin/python tools/check_inference.py "$run"
```

G04 已完成，無需補跑。以上只確認配置、可生成性與單卡容量，不據此比較答對率。

## 方案 A 新版 G03　TAQ-IS 與 FP16 還原

**2027-01-01 UTC 通過。** 僅在 CPU 使用合成張量。先核對 G02 的 11 個檔案及舊 G03 的 5 項校驗碼，全部相符。沿用新版 G01 的 HEAD 與任務清單。無模型、真題推論、GPU 或付費 API，0 卡時，未推送。詳見[操作方式](../README.md)及[數值規則](protocol.md#G03)。

### 供 G04 使用

主目錄為 `local/runs/aed5f1960c5741e08d3ae3c881a04a24/`，已確認 Git 忽略。

- **`g04.json` 僅供推論檢查**。使用合成 shared 排名，含 `simulation: true` 和 `purpose: G04 inference check only`。K=16，W8 區塊為 0、2、3、4、7、8、9、14、15、18、20、22、24、25、28、31，其餘 W4。組長 128，沿輸入維量化後還原 FP16。禁止當作正式校正結果。
- 配置內 `config_sha256` 為 `00fd45eedf8692fe7623b4f2c19a9890fd63de489e2a0db2bd40c0d812bcb62a`。整檔 SHA-256 為 `fcfb0e70d2f24f492467614f4e86a3b3c506531eead435a5bfd60d07e061e295`。
- `rank.json` SHA-256 為 `9d5f2fc39a2aebe5e1b3180cadd81165d81c58a02128574ef9ccf64565cef59b`，與舊版逐位元組相同。種子 20270103，池容量 256。shared、Math、Logic 有效 token 分別 10、5、5。各含 32 層的資訊量、穩定度、合併分數與排名。已獨立重算三份排名、15 份精度表和匯出配置的雜湊。每表有 32 項，恰好 K 個 8 和 32−K 個 4。

### 上游差異與實測

- 本機 `local/upstream.py` 對應 TAQ `a05904001cab378f9de3f1dc46e65f75d4c989a2`，SHA-256 為 `423da65149b16296f3f675c22b5af023522cf7504fc8daae163784f2ea757645`。僅載入校驗通過的必要定義。模型和 tokenizer 用測試替身。
- 6 組輸入 × 3 種排名。多列非連續 mask、全 padding、單一有效向量、128 個候選、超過 128 的預抽樣和跨批蓄水池替換均通過。18 份 H、S、標準化後合併分數與排序逐值一致。K=8、16、24、32 共 72 份配置完全一致。K=0 的 18 例，上游選 1 層，本機明確全 W4。
- 上游 QuantLinearWB 與本機還原函式在 W4、W8 各核對 6 組，涵蓋常數、微小範圍、補零、非連續、單值與取整中點。另將 5 份相同精度表交給上游 quantize_with_bit_map，逐一比對 160 個小型線性層矩陣，FP16 最大絕對誤差均為 0。本機省略打包，拒絕非法位元、非正組長、W4 奇數組長、非有限值和還原溢位。
- 本機與全新 CPython 3.11.18 環境均 **98 passed**，無略過。torch 2.8.0+cpu、NumPy 2.4.6、pytest 9.2.0。初次 pytest 也收集了本機舊測試備份，造成同名衝突，已將預設搜尋範圍設為 tests。修改前的三個檔案保存在本次目錄的 previous/，對照舊版雜湊通過。
- 乾淨環境按 README 安裝 CPU torch 和 `.[test,taq]`，從副本建置後執行 `python -m pip check`、測試和上游核對。另在專案外用 `taqclaw rank` 重跑，`repeat-rank.json` 和 `repeat-g04.json` 均與本機完全相同。結果見 packages.txt、tests.log、clean-tests.log、reference.log 和 clean-reference.log。Ruff、git diff --check 通過。

### 從根目錄重驗

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
run=local/runs/aed5f1960c5741e08d3ae3c881a04a24
sha256sum -c "$run/manifest.sha256"
.venv/bin/python -m pytest -q
.venv/bin/python tools/check_taq.py local/upstream.py
check=$(mktemp -d local/runs/taq.XXXXXXXX)
.venv/bin/python -m taqclaw rank --seed 20270103 --save-g04 "$check/g04.json" > "$check/rank.json"
cmp "$run/rank.json" "$check/rank.json"
cmp "$run/g04.json" "$check/g04.json"
```

下次先核對本次 manifest 及 G02 的 16 題清單。本次止於 G03。真實模型層對應、GPU 數值與記憶體、端到端生成及正式校正排名均待驗證。

## 方案 A 新版 G02　公開資料與開發題評分

**2027-01-01 UTC 通過。** 沿用新版 G01 的 HEAD、任務清單與實驗設定。G01 校驗通過。舊版紀錄保留，以下為新版等量清單。實作與操作見[協議](protocol.md#G02)及[README](../README.md)。

| 切分 | Math 題數 / 來源 | Logic 題數 / 來源 | 合計題數 / 來源 |
| --- | ---: | ---: | ---: |
| 校正 | 455 / 455 | 455 / 366 | 910 / 821 |
| 開發 | 142 / 142 | 142 / 113 | 284 / 255 |
| 獨立驗證候選池 | 153 / 153 | 153 / 120 | 306 / 273 |
| 合計 | 750 / 750 | 750 / 599 | 1,500 / 1,349 |

- 只用 `local/dev/` 內四個鎖定的公開檔案，逐一核對 SHA-256。全池 8,223 題先驗重，再依種子 20270101 按來源切分和等量選題。三份清單兩兩比對，題號、來源、prompt 交集均為 0。
- 主執行目錄 `local/runs/1f4d0c2e8d504c2e805731ac4916b852/`。設定 SHA-256 為 `191154d4f929d6d71ea8913da268ca935fd7191f84481c5e9809ce2480642c4a`，合併清單 `questions.jsonl` 為 `215be0facf7ef06d018f85595152864eef99e3791e2e097d489391eaf3212e65`。重跑 `a04386e97c7b42cc95557a4bd6944ca2` 除 run ID 外報告一致，所有資料與設定雜湊相同。
- **G04 固定清單** `g04.jsonl` SHA-256 為 `3f39652004c02e8fb052fef1fe597aef32644c23d488be40d3e267b588da3183`。開發題 Math 8、Logic 8，共 16 個不同來源。為涵蓋三種 Logic 格式，布林、說謊、三物件分別取 3、3、2 題。未執行 G04 推論。
- `router/g04.jsonl` SHA-256 為 `0f7dabd5debafcde8882c41041a6ccff71c8f7bd7c46ee00fa00a53cf0bc5d7c`。逐行比對三份切分及 G04，router 檔只有 prompt，順序和內容完全吻合。已用 `git check-ignore` 確認清單、報告與抽查檔被忽略。

### 評分抽查與重現

開發題 Math 9 題、Logic 三型各 3 題。等價答案 18 筆判對、有效錯答 18 筆判錯、無效格式 18 筆拒絕，54 次均符合預期。另逐型檢視第一題，獨立解題後以不同格式輸入，4 題均判對。此處只檢查評分器。

另以合成預測對同一檔案比較，run `0e96fa1b91934812aef822e0c2dba651`。284 題含 14 筆正確、輸入和輸出截斷各 1 筆、漏答 268 筆，重播 1 筆未增加分母或覆蓋首筆。以種子 20270102 按任務內來源成對重抽 10,000 輪，兩類與等權平均差、雙側 95% 區間端點、單側 95% 下界均為 0 百分點。

從根目錄以既有可編輯安裝重驗。第二個命令從已核對的公開快取建立新 run。以下校驗指向固定的主執行目錄。

```bash
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python -m taqclaw evaluate --help
.venv/bin/python -m taqclaw evaluate
run=local/runs/1f4d0c2e8d504c2e805731ac4916b852
(cd "$run" && sha256sum -c manifest.sha256 && sha256sum g04.jsonl router/g04.jsonl)
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
git diff --check
```

- 主目錄 11 個檔案校驗通過。完整 CPU 測試 **71 passed**，含跨切分洩漏、重播、漏答、截斷、同分零差、抽樣順序與 router 欄位。Ruff 與 Git 檢查通過。
- 另依 G01 的空白環境方法複製原始碼，在 CPython 3.11.18 執行 `python -m pip install ".[test]"`、`python -m pip check`、`python -m pytest -q`，**48 passed, 1 skipped**，只略過 torch 張量模組。用此安裝回到根目錄執行 `python local/audit.r1Wa9fyd/check.py`，自動跑兩次 evaluate 與一次同檔比較，再讀回清單獨立核對，結果在同目錄 check.log。
- GPU 0 卡時，無模型、付費 API 或遠端變更。未評分獨立驗證題，正式競賽題保持封存。下一次先核對上述 manifest。新版 G03 量化還原仍待處理，G05 再決定實際驗證樣本量。本次止於 G02。

## 方案 A 新版 G01　離線 CPU 驗收

**2027-01-01 UTC 通過。** 本次只更新 G01。沿用本機 taqclaw 0.1.0 和既有 CLI，延後載入評測模組，補上免權重提示、模型選用依賴、[設定](../src/taqclaw/experiment.toml)、[快速開始](../README.md)、[比較與量化規則](protocol.md)及私人檔案排除規則。HEAD 為 `7e9e239602343886b9e755e3888cd4c444ce65aa`，本次 `../taqclaw-goals.md` SHA-256 為 `11cd4fb3eb96b304868bc99e2c5b7457f16d3e1218d01c4c42606fe22e6673aa`。未推送。

### 從根目錄重現

在暫存副本建置，排除舊 build、.venv、資料和權重。主機有 GPU，驗收以空白 HOME、環境變數白名單和空的 CUDA_VISIBLE_DEVICES 隔離，沒有傳入金鑰。首次安裝從套件索引取得建置與測試依賴。

```bash
set -eu
work=$(mktemp -d)
echo "$work"
"$(uv python find --system 3.11)" -m venv "$work/venv"
mkdir -p "$work/project/src"
cp -r src/taqclaw "$work/project/src/"
cp -r tests README.md pyproject.toml "$work/project/"
cd "$work/project"
env -i HOME="$work" PATH="$work/venv/bin:/usr/bin:/bin" CUDA_VISIBLE_DEVICES="" PIP_CONFIG_FILE=/dev/null bash -ec '
python -V
python -m pip install ".[test]" > "$HOME/install.log"
python -m pip check
python -m pip list
python -c "from importlib.util import find_spec; assert not find_spec(\"torch\") and not find_spec(\"transformers\")"
python -m taqclaw --help
python -m taqclaw demo > "$HOME/demo.json"
cat "$HOME/demo.json"
python -m pytest -q
cd "$HOME"
taqclaw demo > repeat.json
python -c "import json; a,b=[json.load(open(f)) for f in [\"demo.json\",\"repeat.json\"]]; assert a.pop(\"run_id\") != b.pop(\"run_id\") and a == b"
'
```

- CPython 3.11.18、pip 26.3.1、pytest 9.2.0。安裝、pip check、CLI help 及兩種入口通過。**44 passed, 1 skipped**。未安裝 torch 或 transformers，既有 `tests/test_taq.py` 整個模組依預期略過。G01 範例測試全部通過。
- 僅合成 Math、Logic 各一筆，三組平均 K 都是 16。專案外重跑只有 run ID 改變。紀錄目錄 `local/runs/6364a9209e234ade8c6d144c1bcd4f3f/` 含 demo.json、repeat.json、install.log、check.sh 和 manifest.sha256。設定 SHA-256 為 `229928e8b0ead019ef39a6b7a556a3338e4c06768560db4ab86b91b5a3189379`。
- 另用空白環境從副本執行 `python -m pip wheel . -w "$HOME"`，在該 HOME 執行 `python -m pip install --no-index taqclaw*.whl` 和 `python -I -m taqclaw demo` 通過。只有 pip、setuptools 和 taqclaw。檢視 wheel 確認包含 TOML，沒有私人資料或權重，模型依賴只在選用群組。
- 逐一路徑執行 `git check-ignore -v`，21 個代表路徑均被忽略，含 data、datasets、runs、results、weights、models、checkpoints、逐題 JSONL、freeze.json、.env、金鑰、租機與規劃檔。實際 demo.json 也被忽略。`.venv/bin/ruff check src tests tools` 和 `git diff --check` 通過。
- 0 GPU 卡時，無計費 API。沒有模型推論、量化數值驗證或真實品質成績。模型依賴版本為候選值，未安裝或驗證硬體相容性。

下次先執行 `sha256sum -c local/runs/6364a9209e234ade8c6d144c1bcd4f3f/manifest.sha256`（本次已通過）。新版 G02 的等量取樣和 G03 的量化還原仍待各自核對。本次止於 G01。
