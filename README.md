# taqclaw

最新結果見 [G05.7 競賽 baseline 可行性](#g057-競賽-baseline-可行性)。保留 QuantClaw + TAQ A 作學生挑戰的工程對照。完整 development 的 Macro 為 86.27%，Request K 15.86、Token K 14.64。現有四類固定映射均未通過暫定品質與預算要求。

方案 A 只比較離線回答品質。先用兩筆合成請求檢查 Math 和 Logic 的混合精度預算。G01 只提供 CPU 範例，安裝後可離線執行，不需 GPU、模型權重、資料集或 API 金鑰。

## 快速開始

在專案根目錄用 Python 3.11 和空白虛擬環境執行。首次安裝需要能取得建置工具與 pytest。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
python -m taqclaw --help
python -m taqclaw demo
python -m pytest -q
```

若已用 uv 管理 Python，可將第一行換成 `"$(uv python find --system 3.11)" -m venv .venv`。
只跑範例可用 `python -m pip install .`，執行時只用標準函式庫。`taqclaw demo` 與模組命令等效。

| 用途 | 安裝命令 | 內容 |
| --- | --- | --- |
| G01 CPU 驗收 | `python -m pip install '.[test]'` | pytest。無 torch 時會略過 `test_taq.py` 和 `test_quantization.py`，不影響 demo |
| 既有張量測試 | `python -m pip install '.[test,taq]'` | PyTorch、NumPy，CPU wheel 安裝見下方 |
| 後續模型環境 | `python -m pip install '.[model]'` | PyTorch 2.8.0、Hugging Face Transformers 4.57.3，建議另建環境。單卡檢查使用 CUDA 12.8 版 torch |

G01 到此即可。模型依賴不含權重。單卡驗證命令見下方 G04。舊的 `gpu` 空群組僅為相容保留。

## 讀取模擬結果

JSON 會標出 `simulation: true`。K 是 32 個區塊中使用 W8 的數量，其餘使用 W4。
預設各送一筆 Math 和 Logic 合成請求。第一組分別用 8 和 24 個 W8 區塊，平均為 16。
三組的 `mean_k` 都應等於 `main_k`。這只能檢查分配規則，無法推論品質、速度或顯存。

內建[實驗設定](src/taqclaw/experiment.toml)隨套件安裝。範例只讀取 `model.blocks` 與 `budget` 的 `main_k`、`candidate_pairs`，
每次輸出新的 `run_id` 及整份設定的 `config_sha256`。要試改參數，可直接指定檔案，無須重新安裝。

```bash
mkdir -p local
cp -n src/taqclaw/experiment.toml local/trial.toml
python -m taqclaw demo --config local/trial.toml
```

命令預設只寫標準輸出。若要保存結果，可在命令後加上 `> "$(mktemp local/demo.XXXXXXXX)"`。
將私人資料、權重、金鑰和實驗紀錄留在 Git 忽略的 `local/`，不要寫入套件設定。

[實驗約定與待確認項目](docs/protocol.md) · [驗收紀錄與續作位置](docs/progress.md)

## 準備公開資料與檢查評分

從舊版升級先執行 `python -m pip install -e '.[test]'`。若 `local/dev/` 已有快取，直接用第二行。首次下載限指定版本的 GSM8K train 與三份公開 BBH 檔案，約 4.4 MB。

```bash
python -m taqclaw evaluate --fetch
python -m taqclaw evaluate
```

輸出 JSON 中的 `inventory` 列出各切分題數和來源數，`source_overlap` 應為 0。`parser_check` 用 18 題開發題的等價答案、刻意錯答及無效格式抽查評分器，沒有模型推論。每次產物在 `local/runs/<run_id>/`。

| 檔案 | 用途 |
| --- | --- |
| `calibration.jsonl`、`development.jsonl`、`validation.jsonl` | 每類分別 455、142、153 題。獨立驗證保留到設定凍結後 |
| `questions.jsonl` | 三份等量清單依上列順序串接，含標準答案，限評測端持有 |
| `g04.jsonl` | 固定開發題 Math 和 Logic 各 8 題。以 `g04_sha256` 核對，推論只傳 prompt |
| `router/` 下的同名切分檔與 `g04.jsonl` | 每行只有 `prompt` 欄位，與對應清單逐行對齊。分類時只傳字串 |
| `config.json`、`report.json`、`manifest.sha256` | 固定版本、種子與設定，執行結果及檔案校驗碼 |

從執行目錄跑 `sha256sum -c manifest.sha256` 可驗證完整性。不要將舊版全池預測混入新版。**目前只接受 284 題開發清單內的 ID**。

### 比較兩份預測

有預測後，每行一筆 JSON，`id` 取自清單中 `split` 為 `development` 的題目。可用兩個相同格式的檔案比較。以下為欄位示意。

```json
{"id":"替換為開發題 ID","text":"Final answer: 42","input_truncated":false,"output_truncated":false}
```

```bash
python -m taqclaw evaluate --candidate local/candidate.jsonl --reference local/reference.jsonl
```

只給 `--candidate` 可單獨評分。**分母包含全部開發題**，缺少的預測計零。續跑請依產生順序追加，重播沿用第一筆。比較方向為候選減參考，`delta_pp` 和區間單位皆為百分點。詳見[資料與計分規則](docs/protocol.md#G02)。

## TAQ-IS 選層與權重量化（CPU）

在已啟用的 Python 3.11 環境安裝 CPU 版 PyTorch 和選用依賴。只裝 `.[test]` 且環境沒有 torch 時會略過 TAQ 測試。

```bash
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[test,taq]'
python -m pytest -q
mkdir -p local/runs
run=$(mktemp -d local/runs/taq.XXXXXXXX)
python -m taqclaw rank --seed 20270103 --save-g04 "$run/g04.json" > "$run/rank.json"
echo "$run"
```

`rank` 只用合成張量。JSON 的 `rankings` 包含 `shared`、`Math`、`Logic`。依實體層號讀取 `info`、`stability`、`combined`。例如 `ranking[0]` 是最重要的層號，`plans` 列出 K=0、8、16、24、32 的 32 個 `bits` 和各自的 `config_sha256`。K=0 全 W4，K=32 全 W8。

**`g04.json` 僅用來檢查推論。** 它取合成共用排名的前 16 層，保存按層號排列的 `bit_map`、量化參數、種子和設定雜湊。沒有使用真題或模型權重，不能用來選正式配置。省略 `--save-g04` 只印排名報告，指定既有檔名會停止。已驗證的檔案路徑見[進度](docs/progress.md)。

用一個小型矩陣檢查量化和還原。函式保留輸入，沿每列的輸入維分組，預設每組 128，輸出同形狀的 FP16 權重。

```python
import torch
from taqclaw.quantization import quantize_dequantize

weight = torch.tensor([[0.0, 0.5, 1.5, 15.0]])
restored = quantize_dequantize(weight, bits=4, group_size=4)
assert restored.tolist() == [[0.0, 0.0, 2.0, 15.0]]
```

接現有模型時，用 Python 逐批傳入搜尋校正資料。每批只含一種任務。傳入 32 個 CPU 浮點張量，各為 [題數, token 數, 隱藏維度]，跳過 embedding。mask 為前兩維，省略時視為全部有效。

```python
from taqclaw.taq import Batch, calibrate, allocate_bits

def select_layers(outputs):
    batches = (
        Batch(task, states[1:], mask)
        for task, states, mask in outputs
    )
    reports = calibrate(batches, seed=20270103)
    return reports, allocate_bits(reports["shared"]["ranking"], 16)
```

共用排名要求 Math 和 Logic 題數相等，直接混合兩類有效向量。只做專屬排名時用 `calibrate(batches, shared=False)`，可以只傳一種任務。批次界線和順序會影響抽樣。見[演算法與上游核對命令](docs/protocol.md#G03)。

## G04 單卡推論檢查

已有結果時，先用 CPU 從原始權重重算抽樣並核對逐題輸出。這個命令只讀檔，不生成新答案。

```bash
run=runs/8e0f10fcfd53b1726a59ff3f
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 local/inference/bin/python tools/check_inference.py "$run"
```

如需補缺，從本機專案根目錄以同一模型環境執行。下例使用已分配的 GPU 0。需要 [G02、G03 的本機產物](docs/progress.md) 和使用者家目錄下 Hugging Face 快取中的 Llama 3.1 8B Instruct 指定版本。程式只讀本機檔案。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 local/inference/bin/python -m taqclaw.inference
```

輸出在 `runs/<run_id>/`。每題更新 `outputs.jsonl`，結束時查看 `summary.json` 的 `verified`、`missing_or_invalid` 和 `passed`。模型釋放後若仍有 CUDA 配置，程序會先退出，未滿 48 筆時退出碼為 1。確認 `attempts.jsonl` 無錯誤、GPU 已釋放後，重用上方命令續跑。程式會核對設定、逐層證據和逐題雜湊，只補缺失或無效紀錄。程式、套件、硬體或輸入改變會建立新的 run ID。

## G04.2 回答品質評分（CPU）

已有 G04 的 48 筆結果時，直接在專案根目錄重算，無需載入模型或安裝 lm-eval。以下命令只讀固定的開發題單與推論輸出，檔案缺失或 SHA-256 不符時會停止。

```bash
mkdir -p local/g04-scoring
python -m taqclaw.g04_scoring > local/g04-scoring/report.json
```

每配置固定 16 題。JSON 列出現有評分、strict-match 及 flexible-extract 的 Math、Logic、Macro、各題判定和截斷題號。用 `scripts/setup_lm_eval.sh` 可另行下載固定版本的 EleutherAI 原始碼供查閱。詳見[逐題結果、適用限制與重現方式](docs/g04-scoring.md)。這些是本機開發題結果，不能當作官方 benchmark 分數。

## G05.1 真實模型校正

[實測排名、分數圖與 K=16 配置](docs/g05-calibration.md) · [三份排名 JSON](docs/g05-rankings.json)。直接讀取 `rankings.Math.bit_map["16"]` 即可取得按層號排列的 32 個位元值。另有 `shared`、`Logic`，K 可選 8、16、24。

需要重新校正時，在專案根目錄使用 G04 的 GPU 環境和原始模型快取。以下命令會建立新目錄，跑 **16 次前向運算**。只查閱結果時無須執行。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  local/inference/bin/python -m taqclaw calibrate
```

預設使用 [G02 主目錄](docs/progress.md) 的 `calibration.jsonl`。若檔案已搬移，可加 `--questions 路徑/calibration.jsonl`，程式會核對完整檔案雜湊。最後一行顯示 `local/runs/<run_id>/rank.json`。在該目錄執行 `sha256sum -c manifest.sha256` 核對排名、設定和抽樣清單。沒有 manifest 代表未完成，無法從中途恢復。此命令固定每任務 8 題，無生成或評分。

## G05.2 排名抽樣穩定性

[比較結果與三張圖](docs/g05-stability.md) · [九份排名及逐層統計 JSON](docs/g05-stability.json)。查閱結果只需公開檔案。例如用以下命令列出 Math 在 K=16 時，三個種子未一致決定精度的層號。

```bash
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("docs/g05-stability.json").read_text())
freq = data["across_seeds"]["Math"]["layers"]["w8_frequency"]["16"]
print([i for i, p in enumerate(freq) if 0 < p < 1])
PY
```

若有本機 G05.2 run，可用 CPU 重建 JSON 與 SVG。輸出另存於指定目錄，無需模型。

```bash
run=local/runs/468a61e107a44a49954f3b533fdc2257
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python tools/calibration_stability.py "$run" local/review
cmp local/review/g05-stability.json docs/g05-stability.json
```

只有需要重新取得模型輸出時才執行以下命令。沿用 G05.1 環境、指定的一張 RTX 3090、G02 校正池及本機 `local/runs/faf7bfb62ae4405596da568b4dfae32d/{sample,settings}.json`。程式會在載入權重前比對題序、各題 token 雜湊、模型及版本設定。三個種子共用 16 次前向，最後一行印出新 run 的 `rank.json` 路徑。用該檔案的父目錄替換上方 `run` 即可分析新結果。新 run 的 ID 與計時會不同。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  local/inference/bin/python -m taqclaw calibrate --stability
```

## G05.3 共用排名 K-Sweep

[16 題結果與逐題變化](docs/g05-budget-sweep.md) · [彙總 JSON](docs/g05-budget-sweep.json) · [任務曲線](docs/g05-budget-accuracy.svg) · [Oracle 預算比較](docs/g05-budget-oracle.svg)

固定 G05.1 的真實 Shared 排名，只改 W8 層數。預設 K 為 0、8、16、24、32，另跑未量化 FP16。五種 Oracle 配對只讀既有結果。公開 JSON 不含題幹、答案或生成文字。

**只做 review** 時可直接用 CPU 檢查公開數字、題號配對與 SVG。手上有本機 run 和原題單時，再用第二條命令從逐題輸出重算 current 評分，無需 torch、模型或 GPU。

```bash
.venv/bin/python -m pytest -q tests/test_budget.py
.venv/bin/python -m taqclaw.budget_report --run local/runs/g05-budget \
  --out local/review --check-g05
for file in g05-budget-sweep.json g05-budget-accuracy.svg g05-budget-oracle.svg; do
  cmp "local/review/$file" "docs/$file"
done
```

**生成或續跑** 使用 G04 模型環境、原始快取和指定的單卡。以下為 G05.3 原始命令。新版計時程式的設定雜湊不同，已有的舊 run 請直接用上方 CPU 命令驗證，保留原目錄供 G05.4 使用。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 local/inference/bin/python -m taqclaw.budget_sweep \
  --questions local/runs/1f4d0c2e8d504c2e805731ac4916b852/g04.jsonl \
  --ranking docs/g05-rankings.json --k 0 8 16 24 32 --fp16 \
  --reuse-g04 runs/8e0f10fcfd53b1726a59ff3f --run local/runs/g05-budget
```

- 兩個 CLI 共用 `--questions`、`--ranking` 和 `--run`。題單接受 G02 development JSONL，預設固定 G04 題單。排名路徑可搬移，內容須符合 G05.1 原檔雜湊、Shared、種子 20270103 和真實標記。
- `--k` 接受不重複的 0–32 整數。例 `--k 8 16 --no-fp16` 只建兩套，`--k --fp16` 只建參考。自訂題單請省略 `--reuse-g04`，自訂實驗重算時省略 `--check-g05`，各用獨立的 run 和輸出目錄。兩任務及五個 K 齊全才列 Oracle，另有 FP16 才輸出兩張圖。
- `--reuse-g04` 僅核對並匯入 W4、W8。核對不符會停止，可記錄原因後省略此選項生成缺項。逐題原子寫入，續跑沿用原命令。設定、紀錄或權重證據不符時先保留原目錄查驗。請將 run 放在已忽略的 `local/` 下。

## G05.4 完整開發集預算比較

[決策與結果](docs/g05-full-development.md) · [彙總 JSON](docs/g05-full-development.json) · [Accuracy vs K](docs/g05-full-accuracy.svg) · [Oracle](docs/g05-full-oracle.svg) · [成對區間](docs/g05-full-gaps.svg)

**建議暫緩 Router。** 完整 284 題中，固定 TAQ-8 為 80.63%，真實標籤 (24,8) 為 80.28%，固定 TAQ-16 為 77.46%。(24,8) 比同配比隨機分配高 0.53 個百分點，95% 區間跨零。完整集的固定 K 與 E1b 都尚無合格 baseline。

**從本機原始紀錄重算** 使用以下 CPU 命令。重算需要原始 G02 的 `development.jsonl`、`g04.jsonl`、G05.3 的 `local/runs/g05-budget` 和本次的 `local/runs/g05-development`。固定題單位置見 [development.py](src/taqclaw/development.py)。不下載資料或模型。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
.venv/bin/python -m taqclaw.development_report --out local/review
for file in g05-full-development.json g05-full-accuracy.svg g05-full-oracle.svg g05-full-gaps.svg; do
  cmp "local/review/$file" "docs/$file" || exit 1
done

# 選用，需本機 G04 模型環境和原始權重，CPU 重新核對 token 與權重
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  local/inference/bin/python -m tools.check_development
```

**只在缺少新增推論時生成或續跑**。先通過 CPU 測試與 G05.3 原始紀錄核對。第一行只準備 268 題差集。第二行用固定單卡和新目錄，驗證後只補未完成組合。最後一行可從別的終端看進度。

```bash
.venv/bin/python -m taqclaw.development
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 local/inference/bin/python -m taqclaw.development --generate
.venv/bin/python -m taqclaw.development --status
```

- 保留整個 `local/runs/g05-development/`。外層 `sessions.json` 按單卡程序牆鐘扣抵 3 卡時，含啟動和失敗。內層 `sweep/attempts.jsonl` 每次載入一筆，逐題原子替換累計秒數和峰值，再保存答案。兩者有重疊，請勿相加。
- 續跑使用相同命令。程序突斷時已落盤的題目會重新驗證，`timing_complete=false` 的內層計時只有下界。外層若也中斷，能核對同次開機的單調時鐘時會保守計入停機空檔，無法核對則保留預扣額。不可換目錄重置額度。
- 只需 CPU 重算時不必啟動生成命令。缺失、錯置、雜湊不符或卡時不足時，保留原始檔案查驗。請勿提交本機題單、逐題輸出、權重與檢查點。

## G05.5 QuantClaw 四類任務離線重播

[結果與決策](docs/g05-quantclaw-router.md) · [彙總 JSON](docs/g05-quantclaw-router.json) · [混淆矩陣](docs/g05-quantclaw-confusion.svg) · [Accuracy vs K](docs/g05-quantclaw-accuracy.svg) · [CPU 延遲](docs/g05-quantclaw-latency.svg)

**Content Only 答對 245/284，Macro 86.27%。** 比固定 TAQ-8、TAQ-16 及同配比 Random 分別高 5.63、8.80、3.79 個百分點，與全 W8 同分。請求 K 15.86、token K 14.64。分類錯 57 題，全部仍選到與四類 Oracle 相同的配置。Math 相對 FP16 低 1.41 點，未達品質門檻。這是由 G05.4 結果衍生的探索性策略。

**已有凍結預測時只需離線評分。** 在專案根目錄使用 G05.4 的本機紀錄和 `local/runs/quantclaw/{manifest,predictions,summary}.json`，無需模型、index、torch 或 GPU。只看公開結果可單跑測試，缺本機檔案時會跳過實際紀錄重播。

```bash
.venv/bin/python -m pytest -q tests/test_router.py tests/test_budget_usage.py tests/test_output_audit.py
.venv/bin/python -m taqclaw.router_replay --out local/router-review
```

**初次分類** 需 Linux、Git、curl、sha256sum、Python 3.11 和 G02 固定的 development 題單。以下使用 uv 建立隔離環境，下載官方 MIT 程式及約 2.3 GB 的 BGE-M3，不更動 Llama 環境。取得模型後分類及重播皆離線。官方逐題進度寫入本機 log。

```bash
uv venv local/router-env --python 3.11
uv pip install --python local/router-env/bin/python 'torch==2.8.0+cpu' --index https://download.pytorch.org/whl/cpu
uv pip install --python local/router-env/bin/python -e '.[router]'
PATH="$PWD/local/router-env/bin:$PATH" scripts/setup_quantclaw.sh
run=local/runs/quantclaw
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  local/router-env/bin/python -B -m taqclaw.router_predictions --run "$run" 2>local/quantclaw.log
local/router-env/bin/python -m taqclaw.router_replay --run "$run" --out local/router-review
```

- [預測入口](src/taqclaw/router_predictions.py) 拒絕覆寫現有目錄。重測請指定新的 `run`，兩條命令使用同一路徑。預測及 summary 完成後才能評分。分類失敗選 TAQ-8，會列出 fallback 數。安裝、題序、雜湊或紀錄不符時停止。
- 重播同一份凍結預測可用 `cmp local/router-review/g05-quantclaw-router.json docs/g05-quantclaw-router.json` 比對。重新分類時延遲、記憶體及含計時的雜湊會改變，可比較 `freeze.modes` 內的 `labels_sha256` 與 `policies`。
- G05.4 已完成但外層計時中斷時，報告或狀態查詢會在取得排他鎖後一次保存保守用量，仍標示 `timing_complete=false`。CPU 稽核將合法空白輸出和跳過的超長輸入保留計零。重播不啟動 Llama、不重算 TAQ 排名。

## G05.6 QuantClaw 與任務專屬選層

[結果與建議](docs/g05-task-ranking.md) · [固定設定](configs/task-ranking.json) · [彙總 JSON](docs/g05-task-ranking.json) · [逐層配置](docs/g05-task-layers.svg) · [品質與預算](docs/g05-task-accuracy.svg) · [成對分差](docs/g05-task-paired.svg)

**建議保留 A。** 284 題 development 的 Content Only 答對數依序為 A 原始配置 245、B 共用 Math 排名 241、C 任務專屬 244。三組請求 K 都是 15.86，token K 都低於 16，Math 都未過品質門檻。單一排名種子只供探索。

**CPU 重播** 使用原本的 G05.4 紀錄、G05.5 首份 `local/runs/quantclaw` 凍結檔及 `local/runs/g05-task-ranking`。無需 torch、模型或 Router 環境。若只有公開檔案，可執行第一行，需本機資料的測試會略過。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_router.py tests/test_task_ranking.py
.venv/bin/python -m taqclaw.task_replay --out local/task-review --flips
for file in g05-task-ranking.json g05-task-layers.svg g05-task-accuracy.svg g05-task-paired.svg; do
  cmp "local/task-review/$file" "docs/$file" || exit 1
done
```

`--flips` 選用，會把 Math 和 Deduction 正誤翻轉的題號、預測類別和評分狀態寫入 `local/g05-task-flips.json`。公開目錄只輸出彙總與圖表。G05.5 測試容許重新分類產生的計時及記憶體差異，仍逐模式比對標籤摘要、混淆矩陣、配置和分數。G05.6 只接受原始凍結預測，請勿重新分類或重算校正。

**生成或續跑** 僅供缺少 Math-TAQ-8 紀錄時使用。需相同 G04 推論環境、原始模型與原 GPU UUID。換租同型卡需要新實驗版本，詳見[換機邊界](docs/g05-feasibility.md#可重現性與換機邊界)。先通過 CPU 測試，預檢會比對原始 1,704 筆。指定單卡指令只補缺題，已完成時核對後退出。最後一行可在另一個終端查看進度。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
.venv/bin/python -m taqclaw.task_ranking
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 local/inference/bin/python -m taqclaw.task_ranking --generate
.venv/bin/python -m taqclaw.task_ranking --status
```

保留整個 `local/runs/g05-task-ranking/`，含每題原子更新的 `sweep/outputs.jsonl`、內層計時和外層 `sessions.json`。同一額度累計 1,800 秒，包含啟動、驗證、失敗與重試。不要刪除用量檔或更換目錄。接近上限會保存進度並停止。可另以原始模型做獨立 CPU 稽核。稽核、重播和測試共用資料鎖，請依序執行。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  local/inference/bin/python -m tools.check_development --task-ranking
```

## G05.7 競賽 baseline 可行性

[分析與評分建議](docs/g05-feasibility.md) · [彙總 JSON](docs/g05-feasibility.json) · [映射 CSV](docs/g05-feasibility-mappings.csv) · [Request K 前緣](docs/g05-feasibility-request.svg) · [Token K 前緣](docs/g05-feasibility-token.svg) · [互補性](docs/g05-feasibility-complementarity.svg) · [預算重抽](docs/g05-feasibility-budget.svg)

**保留 A 作工程對照，尚未凍結正式競賽規則。** 兩套配置共 44 題正誤不同，A 選對其中 30 題。雙預算下，依凍結 Content Only 查表的事後最佳為 246/284，只比 A 多一題。知道每題正誤才能達到兩套逐題上限 259/284。A 在 284 題只剩一次 W8 額度，10,000 次 development 來源重抽中 38.23% 超出請求預算，不能當成線上機率。

**CPU 重播** 需要原 G05.4、G05.5 首份凍結預測與 G05.6 本機紀錄。在專案根目錄以 Python 3.11 或 3.12 執行，無需模型、torch、GPU 或網路。既有安裝若非 editable，可加 `PYTHONPATH=src`。

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
.venv/bin/python -m taqclaw.feasibility --out local/feasibility-review --diagnostics
for f in local/feasibility-review/g05-feasibility*; do
  cmp "$f" "docs/${f##*/}" || exit 1
done
.venv/bin/python -m pytest -q tests/test_feasibility.py tests/test_task_ranking.py
```

`--out` 輸出彙總、兩種路由各 1,296 列的映射與四張圖。`--diagnostics` 選用，逐題狀態和 token 數只寫入 Git 忽略的 `local/g05-feasibility-diagnostics.json`。只有公開檔案時可直接查看圖表、篩選 CSV 或執行測試，缺少本機紀錄的重播會略過。各歷史重播共用資料鎖，請依序執行。
