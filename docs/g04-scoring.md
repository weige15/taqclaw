# G04.2 回答品質離線評分

**建議 G05 保留現有評分器作主分數。** G04 要求另起一行給出 `Final answer:`。BBH 彈性擷取會先讀到推理中的候選答案，48 筆裡有 8 筆因此改判。採用哪一種讀法，甚至會改變 W4 和 W8 的相對順序。

這是 taqclaw 固定開發題的診斷，**不能當作官方 GSM8K 或 BBH benchmark 成績**。每配置使用同一批 16 個來源，Math 8 題取自 GSM8K train，Logic 8 題來自 BBH。G04 沒有使用官方 few-shot 範例、完整評測切分、提示模板及停止條件。Mixed-16 沿用 G03 合成排名。這次不選正式配置、不看延遲，也沒用獨立驗證集。

## 結果

每格列答對數及準確率。Macro Accuracy 是 Math 和 Logic 準確率的算術平均，這裡等於答對數除以 16。錯答、無法擷取及截斷都留在分母。strict 與 flexible 分別把兩任務的同名規則放在一起，跨任務平均由 taqclaw 計算。

| 規則 | 配置 | Math /8 | Logic /8 | Macro /16 | 解析失敗 | 輸入／輸出截斷 |
|---|---|---:|---:|---:|---:|---:|
| 現有 | W4 | 7 · 87.5% | 5 · 62.5% | 12 · 75% | 1 | 0／2 |
| 現有 | W8 | 6 · 75% | 7 · 87.5% | 13 · 81.25% | 1 | 0／0 |
| 現有 | Mixed-16 | 6 · 75% | 5 · 62.5% | 11 · 68.75% | 2 | 0／3 |
| strict-match | W4 | 0 · 0% | 0 · 0% | 0 · 0% | 8 | 0／2 |
| strict-match | W8 | 0 · 0% | 0 · 0% | 0 · 0% | 8 | 0／0 |
| strict-match | Mixed-16 | 0 · 0% | 0 · 0% | 0 · 0% | 8 | 0／3 |
| flexible-extract | W4 | 7 · 87.5% | 4 · 50% | 11 · 68.75% | 1 | 0／2 |
| flexible-extract | W8 | 6 · 75% | 4 · 50% | 10 · 62.5% | 1 | 0／0 |
| flexible-extract | Mixed-16 | 6 · 75% | 3 · 37.5% | 9 · 56.25% | 2 | 0／3 |

- 現有規則的 48 筆分為答對 36、有效錯答 3、格式錯誤 4、截斷 5、缺答 0。格式錯誤全是布林題。截斷分布為 W4 Math 1、Logic 1，Mixed-16 Math 2、Logic 1。
- strict 的 24 筆 Math 都沒有符合格式的標記。24 筆 Logic 直接比較全文，全部不等於目標，算錯答，不算解析失敗。這個零分反映格式不相容。
- flexible 有 30 筆答對、14 筆有效錯答、4 筆未擷取。上游規則只讀已保存的文字，沒有 taqclaw 截斷旗標。5 筆截斷在 flexible 都判錯，strict 中 3 筆未擷取、2 筆錯答。截斷欄是同一批事件，不能再加到錯誤數。

## 逐題對照

每欄按照 **現有 → flexible** 排列。✓ 答對，× 已解析但錯答，F 格式錯誤，T 輸出截斷，∅ 未擷取。strict 逐題皆為 Math ∅、Logic ×，所以現有答對的 12、13、11 題分別全數失分，沒有新增答對。ID 只顯示本批唯一的前十碼，JSON 使用完整 ID。

| 題號前綴 | 題型 | W4 | W8 | Mixed-16 |
|---|---|---|---|---|
| `ddcef0388e` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `981c9eb579` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `f67e6f8adc` | number | ✓ → ✓ | × → × | T → × |
| `66529a346b` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `4417e0d053` | number | T → × | × → × | T → × |
| `c253640728` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `80ff27db49` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `2c8560035c` | number | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `5f97a1c912` | boolean | **✓ → ×** | **✓ → ×** | F → ∅ |
| `c847fc0e05` | boolean | **✓ → ×** | **✓ → ×** | **✓ → ×** |
| `17f3a1d504` | boolean | F → ∅ | F → ∅ | F → ∅ |
| `d33dcafdce` | yes_no | T → × | **✓ → ×** | T → × |
| `21f06988ad` | yes_no | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `235573a1bf` | yes_no | **× → ✓** | ✓ → ✓ | ✓ → ✓ |
| `4a352f4182` | choice | ✓ → ✓ | ✓ → ✓ | ✓ → ✓ |
| `c972bc2df1` | choice | ✓ → ✓ | ✓ → ✓ | **✓ → ×** |

**粗體**標出得分翻轉。Math 逐題得分完全一致。Logic 的 8 次翻轉都可由最終標記前的文字重現，包含 5 次布林、2 次說謊推理、1 次選擇題。W4 的 `235573a1bf` 是唯一從錯變對的案例，彈性規則抓到的早期陳述符合目標，但最終答案錯誤。

- W4 得 1 失 2，Macro 下降 6.25 個百分點。失分題為 `5f97a1c912`、`c847fc0e05`。
- W8 得 0 失 3，下降 18.75 個百分點。除了上述兩題，還失去 `d33dcafdce`。
- Mixed-16 得 0 失 2，下降 12.5 個百分點。失分題為 `c972bc2df1`、`c847fc0e05`。

若固定現有規則、以 W4 為對照，W8 改對 `d33dcafdce`、`235573a1bf`，改錯 `f67e6f8adc`。Mixed-16 改對 `235573a1bf`，另有 `5f97a1c912` 變成格式錯誤、`f67e6f8adc` 變成截斷。

## 規則與來源

[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f) 固定在 `65a25f43a712bceced763bcb2a1e31e16936253f`。[MIT License](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/LICENSE.md)，Copyright © 2020 EleutherAI。此處只參考評分程式，資料集授權另計。以下路徑相對於該版本的 `lm_eval/`。

| 來源 | 對 G04 的意義 |
|---|---|
| [原有 scoring.py](../src/taqclaw/scoring.py) | 先判輸入及輸出截斷，再判空白缺答。允許整段裸答案，或單一行首 `Final answer:`、`####` 之後的全部文字。多標記或尾隨解釋無法正規化時判 malformed。可忽略大小寫、外圍空白及末尾單一句點。數字驗證千分位、貨幣符號、負號及分數，用 Fraction 比值。選項可有或沒有括號。 |
| [filters/extraction.py](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/filters/extraction.py) | RegexFilter 用 findall，以 group_select 選第幾次命中。多捕獲群組取其中第一個非空值，去掉首尾空白。無命中回傳 `[invalid]`，本機另記 no_match。selection.py 的 take_first 選第一份生成，每題只有一份。 |
| [tasks/gsm8k/gsm8k.yaml](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/gsm8k/gsm8k.yaml) | strict 取首次 `#### ` 後的可帶負號數字串，允許點和逗號。flexible 取最後一次命中，包含至少兩個數字、美元符號、點或逗號組成的字串，或整數，均可帶負號。可能抓到推理數字甚至標點。 |
| [api/metrics.py](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/api/metrics.py) | exact_match 對兩端依設定依序取代，再比較字串。GSM8K 去逗號、美元符號、至最後一個 `#### ` 的前文、末尾句點，忽略大小寫。G02 已保存最後標記後的目標。等值小數和分數不保證相等。 |
| [tasks/bbh/zeroshot](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/bbh/zeroshot) | 選同樣沒有示例的版本。`_zeroshot_template_yaml` 依序去末尾句點、逗號、換行、反斜線及雙引號，忽略大小寫，保留一般空格及括號。strict 直接比較整份生成，沒有去除推理或最終標記。 |
| [BBH 子任務工具](https://github.com/EleutherAI/lm-evaluation-harness/blob/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks/bbh/zeroshot/utils.py) | flexible 依 YAML 分流。`boolean_expressions` 取首個大小寫符合的 True 或 False 完整單字。`web_of_lies` 先轉小寫，再把首次出現的肯否詞或真假敘述映射到標籤。`logical_deduction_three_objects` 優先取首個括號大寫字母，其次從原題選項找忽略大小寫與標點的文字，最後找冒號後的大寫選項。 |

BBH fewshot 直接做區分大小寫的全文比對，cot_fewshot 從指定英文結論句擷取，cot_zeroshot 另有結論句與分題型過濾器。G04 未指定這些結論句，沒有事後加標記、模擬停止詞或挑每題有利的規則。

## 重現與檢查

在根目錄使用已安裝 taqclaw 的 Python 3.11 環境。下載僅供查閱，離線重算只需 Python 標準庫及既有兩個檔案。

```bash
scripts/setup_lm_eval.sh
mkdir -p local/g04-scoring
python -m taqclaw.g04_scoring > local/g04-scoring/report.json
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m pytest -q
```

[下載腳本](../scripts/setup_lm_eval.sh) 檢查 origin、乾淨工作樹和固定 SHA，使用 Git 忽略的 `third_party/lm-evaluation-harness/`。[離線工具](../src/taqclaw/g04_scoring.py) 只讀以下兩檔，搬移後用 `--questions`、`--outputs` 指定副本。

| 預設檔案 | SHA-256 |
|---|---|
| `local/runs/1f4d0c2e8d504c2e805731ac4916b852/g04.jsonl` | `3f39652004c02e8fb052fef1fe597aef32644c23d488be40d3e267b588da3183` |
| `runs/8e0f10fcfd53b1726a59ff3f/outputs.jsonl` | `121852864b6b452512609bda753cc77206a1446041465ee77eac782d690e482c` |

雜湊不符即停止。按 configuration、完整 question ID 配對，拒絕重複、缺列、未知配置及任務錯置。JSON 的 accuracy 為 0 到 1 的比例，counts 只列非零狀態，outcomes 依題號記錄判定，gained 和 lost 相對於 current。沒有題幹、標準答案或生成文字。

本機另讀取固定版本 YAML，單獨執行上游 RegexFilter、BBH 自訂過濾器與 exact_match_hf_evaluate。48 筆 × 2 規則的擷取值與得分共 96 組全部符合本機實作。此核對限於評分函式，未執行完整 harness。

## G05 建議

沿用現有 grade 及完整分母，保留數值等價判定，截斷、缺答及格式錯誤都計零並分列。另報未按提示使用最終標記的比例，避免把可解析的裸答案當成格式遵循。以兩任務等權 Macro 為主，並列各任務準確率及成對題號變化。彈性擷取只用來定位格式和推理衝突，不作逐題補分。若將來要與官方結果比較，應另用固定的官方題集、提示和生成條件。此處止於 G04.2。
