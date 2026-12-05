# 心臟 MRI 分割輔助診斷系統｜網頁展示版

> **⚠️ 原始 repo 必須是 2026-10-28 版結構：`Cardiac_MRI_Diagnosis/src/` 底下要有 `unet_segmentation`、`aha_mapping`、`clinical_metrics`、`disease_classification` 四個資料夾。**
> **如果放的是 `src/cmr/` 的新版，網頁會自動降級：沒有 U-Net 分割、沒有 17 節段分析，也沒有疾病分類。** 網頁不會因此當掉，所以畫面看起來正常，不代表流程有跑完。可以用 `docs/原始repo相依檔案雜湊.txt` 核對手上的版本。

> 本系統是研究用原型，僅供學術研究與教學展示，**不是醫療器材，不得用於臨床診斷或治療決策**。疾病分類一律標示為「研究候選，需人工審閱」，分數是「研究分數」，不是機率。

- **Windows 已驗證；macOS 已提供啟動步驟，待實機驗證。** 已驗證的是 Windows、Python 3.12（原專題既有驗收）。本包另外的實測範圍見第 10 節。
- macOS 看第 4 節，Windows 看第 5 節。
- 展示資料、原始 repo、權重與模型都**不在本包內**，要另外備妥（第 3 節）。

---

## 1. 這個版本能做什麼

| 一次網頁送件的流程 | 版本與能力 |
|---|---|
| 上傳與分割 | 接受 NIfTI（`.nii`、`.nii.gz`），可附 `Info.cfg`。U-Net 使用 2026-10-28 版權重。成果報告書中最終分割模型的成績**不能**套用到這一版網頁。 |
| 臨床指標與疾病分類 | 核心指標由原始 repo 的 `measure_global` 計算，網頁端負責轉接與品質檢查。疾病分類使用依原始訓練程式在本機重現的模型，畫面顯示「研究候選、需人工審閱」與研究分數。 |
| 審閱與報告 | 顯示切片、量測值與分類結果；模組四 v3.9 產生成人（18 歲以上）結構化報告與 PDF。17 節段壁厚只列量測值與參考範圍，不判定高低。 |
| 模組五（診斷建議） | 見第 8 節。網頁本身不依賴任何模型服務。 |

## 2. 本包內容（25 個檔案）

```text
README.md
requirements.txt
.gitignore
docs/原始repo相依檔案雜湊.txt
模組三_臨床指標/module3_metrics.py
模組六_前端/webapp/app.py                 ← 網頁主程式
模組六_前端/webapp/integration.py         ← 串接原始 repo 的唯一入口
模組六_前端/webapp/classify_worker.py     ← 疾病分類子程序
模組六_前端/webapp/slice_render.py
模組六_前端/webapp/module4_report.py      ← 模組四：報告與 PDF
模組六_前端/webapp/module5_adapter.py     ← 模組五接口（預設關閉）
模組六_前端/webapp/model_config.json      ← 分類模型位置與可信雜湊
模組六_前端/webapp/module5_config.json    ← 模組五開關（enabled: false）
模組六_前端/webapp/pages/intake.html      ← 輸入頁
模組六_前端/webapp/pages/result.html      ← 審閱頁
模組六_前端/webapp/static/css/theme.css
模組六_前端/webapp/static/fonts/（Inter 3 個、Noto Sans TC 3 個字型檔，及兩份 OFL 授權全文）
模組六_前端/webapp/啟動系統.bat           ← 只供 Windows 使用
```

`模組三_臨床指標` 與 `模組六_前端` 必須維持在同一層，名稱不能改（`app.py` 用相對路徑 import 模組三）。

本文件的路徑用 `/` 分隔；在 Windows 的命令提示字元裡請改成 `\`（第 5 節的指令已經寫成 Windows 格式）。

## 3. 要自行備妥的東西

以下路徑都從本資料夾（也就是倉庫根目錄）算起。這些目錄已列在 `.gitignore`，不會被推上 GitHub。

| 用途 | 放置位置 | 缺少時的影響 |
|---|---|---|
| 虛擬環境 | `.venv/`（Python 3.12）。macOS 的 Python 在 `.venv/bin/python`，Windows 在 `.venv\Scripts\python.exe`。 | Windows 的 `啟動系統.bat` 固定找 `.venv\Scripts\python.exe`，找不到就停止。 |
| 分割、17 節段、臨床指標 | `Cardiac_MRI_Diagnosis/`：完整的 **2026-10-28 版**原始 repo，保留原本結構（程式會驗證原始碼雜湊）。U-Net 權重放在 `Cardiac_MRI_Diagnosis/weight/best.pth`，可信 SHA256 是 `b9e1a7f599d735f29519cd71b3ac989cc576d9e32e153f0774cd8dc9c28200e6`（寫在 `integration.py` 第 40 行）。 | 沒有權重就不會做 U-Net 分割；如果上傳了醫師標註（GT）遮罩，會改用 GT，畫面上的流程狀態會註明來源。 |
| 疾病分類（研究候選） | `模組二_疾病分類/重現模型_20261112/training/model/` 下的 `model.pkl` 與 `manifest.json`。本包不含，需另外取得。 | 網頁仍可送件，疾病分類顯示「未分類」並寫明原因。 |
| 隨機示範按鈕 | `資料集/ACDC/database/training/`、`資料集/ACDC/database/testing/` | 回 `DEMO_NOT_FOUND`。 |
| 固定示範按鈕 | `模組六_前端/webapp/demo_data/patient001/` | 回 `DEMO_NOT_FOUND`。 |
| 手動上傳 | 你可以合法使用的 NIfTI 影像（ACDC 為 CC BY-NC-SA 4.0，僅限非商業研究） | — |

三種用法需要的東西：

| 想做的事 | 需要 |
|---|---|
| 只看到頁面 | `.venv` ＋ 四個套件（macOS 4-2 節／Windows 5-3 節） |
| 完成分割、指標與分類 | 上表的虛擬環境、原始 repo 與權重、分類模型，以及完整安裝（macOS 4-3 節／Windows 5-1 節） |
| 使用示範按鈕 | 再加上 ACDC 資料集或 `demo_data` |

## 4. 安裝與啟動（macOS，待實機驗證）

本節的指令沒有在 Mac 上實際跑過。路徑與套件依程式碼與 Windows 已測環境整理；能不能在你的 Mac 上安裝成功，要實際試過才知道。遇到問題時請記錄第 4-6 節列的資訊。

### 4-1 事前準備

1. **Python 3.12**：在「終端機」輸入 `python3.12 --version`，有顯示版本就可以。沒有的話，從 python.org 下載 macOS 安裝檔，或用 Homebrew 執行 `brew install python@3.12`。
2. **晶片**：在終端機輸入 `uname -m`。顯示 `arm64` 是 Apple 晶片（M1 以後）；顯示 `x86_64` 是 Intel Mac。完整流程要裝 torch 2.11.0，據 PyTorch 官方公告，2.3 版起不再提供 Intel Mac 的安裝檔（本包未實機查證），所以 **Intel Mac 很可能只能做到 4-2 節的「只看介面」**。
3. **切換到本資料夾**：在終端機輸入 `cd `（cd 後面有一個空格），再把本資料夾從 Finder 拖進終端機視窗，按 Enter。之後的指令都在這一層執行（含 `requirements.txt` 的那一層）。

### 4-2 只看介面

只想看輸入頁和空的審閱頁時，不必放原始 repo、權重或模型，只要裝網頁啟動時一定會 import 的四個套件（版本為 Windows 已測環境的版本）：

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install Flask==3.1.3 matplotlib==3.11.2 nibabel==5.4.2 numpy==2.5.3
./.venv/bin/python -B 模組六_前端/webapp/app.py
```

瀏覽器開 `http://127.0.0.1:5000/`。要停止，在終端機按 Control + C。病例結果頁需要一次成功的送件。

### 4-3 完整流程

先依第 3 節放好 `Cardiac_MRI_Diagnosis/`、U-Net 權重、分類模型與 `manifest.json`，並準備一份你可以合法使用的測試影像。`requirements.txt` 會引用原始 repo 的鎖定版本鏈（numpy、nibabel、matplotlib、scipy、scikit-learn 1.9.1、torch 2.11.0 等），所以原始 repo 要先放好。

在同一層、用同一個虛擬環境執行（還沒建虛擬環境的話，先執行 4-2 節第一行；網頁還開著的話，先按 Control + C 停止）：

```sh
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -B 模組六_前端/webapp/app.py
```

`啟動系統.bat` 是 Windows 專用，Mac 不能雙擊執行；Mac 一律用上面第三行啟動。

### 4-4 5000 埠被占用時（Mac 很常見）

macOS 12 以後內建的「AirPlay 接收器」常占用 5000 埠，這時開 `http://127.0.0.1:5000/` 可能看到 403 或別的畫面。兩種處理方式擇一：

- 改用 5001：

  ```sh
  ./.venv/bin/python -B -m flask --app 模組六_前端/webapp/app.py run --host 127.0.0.1 --port 5001
  ```

  瀏覽器改開 `http://127.0.0.1:5001/`。

- 或到「系統設定 → 一般 → AirDrop 與接力」把「AirPlay 接收器」關掉，再用 4-2 節第三行啟動。

### 4-5 與 Mac 有關的程式行為（讀碼結果）

- U-Net 推論用 CPU（原始 repo 的 `UNetPredictor` 預設），不需要 NVIDIA 顯示卡，也不會用到 Apple 晶片的 GPU。
- 疾病分類子程序沿用啟動網頁的那個 Python（`integration.py` 第 480 行的 `sys.executable`），所以一定要用 `.venv/bin/python` 啟動網頁。
- 這條流程不需要模組五的大型模型。
- PDF：會找 `/Applications/Google Chrome.app` 或 `/Applications/Microsoft Edge.app`（`module4_report.py` 第 1599–1606 行）。**Safari 不能用來轉 PDF**，Mac 上請先安裝 Chrome 或 Edge；也可用環境變數 `REPORT_PDF_BROWSER` 指向瀏覽器執行檔。都沒有時會退回 WeasyPrint 或 fpdf2 純文字版（中文字型找 `/System/Library/Fonts/PingFang.ttc`，這個路徑在新版 macOS 不一定存在）。請以實際下載的 PDF 核對中文與版面。

### 4-6 Mac 驗收紀錄（分兩段）

1. **Mac 入口通過**：首頁（輸入頁）、審閱頁都打得開，字型正常。
2. **Mac 完整流程通過**：送一件合適的測試影像，逐項確認：分割來源是 U-Net 預測遮罩（不是 GT 備援）、有臨床指標與研究候選、審閱頁打得開、下載的 PDF 中文可讀。

只拿到 GT 備援、「未分類」或只有頁面能開，請照實記錄，不要算成完整流程通過。安裝失敗時，請記錄 macOS 版本、晶片（`uname -m`）、Python 版本，以及第一個安裝失敗的套件名稱。

## 5. 安裝與啟動（Windows）

先開「命令提示字元」或 PowerShell，切換到本資料夾（含 `requirements.txt` 的那一層）。

### 5-1 建立虛擬環境並安裝（完整流程）

先依第 3 節放好 `Cardiac_MRI_Diagnosis\`，因為 `requirements.txt` 會引用其中的 `requirements.txt`（原始 repo 的鎖定版本鏈，包含 numpy、nibabel、matplotlib、scipy、scikit-learn 1.9.1、torch 等）。

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

### 5-2 啟動

雙擊 `模組六_前端\webapp\啟動系統.bat`。它會檢查 `.venv` 內是否有 flask、numpy、nibabel、scipy、torch、fpdf2，3 秒後自動開啟瀏覽器 `http://127.0.0.1:5000`。要停止，在那個黑色視窗按 Ctrl + C。

（找不到 `.venv` 時，視窗訊息會提到「執行根目錄的腳本重建環境」；本包沒有這個腳本，照 5-1 重建即可。）

### 5-3 只看介面

只想看輸入頁和空的審閱頁時，不必放原始 repo、權重或模型。這時 `pip install -r requirements.txt` 會因找不到原始 repo 的檔案而失敗，改裝網頁啟動時一定會 import 的四個套件（版本為已測環境的版本）：

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install Flask==3.1.3 matplotlib==3.11.2 nibabel==5.4.2 numpy==2.5.3
.venv\Scripts\python.exe -B 模組六_前端\webapp\app.py
```

瀏覽器開 `http://127.0.0.1:5000/`。這條路徑只能看介面；`啟動系統.bat` 會因為缺 torch 等套件而停止，要用上面第三行啟動。病例結果頁需要一次成功的送件。

### 5-4 5000 埠被占用時

在本資料夾執行，改用 5001：

```bat
.venv\Scripts\python.exe -B -m flask --app 模組六_前端\webapp\app.py run --host 127.0.0.1 --port 5001
```

瀏覽器改開 `http://127.0.0.1:5001/`。

## 6. 輸入與輸出

- 輸入頁必填：姓名、出生日期（系統計算年齡，未滿 18 歲不產生報告）、性別、身高、體重、心率、血壓。參考範圍依輸入的性別選擇。
- 報告的「檢查日期」是按下送出的那一天。
- 病例輸出寫在 `模組六_前端/webapp/static/cases/`（已列入 `.gitignore`，內含個資與影像衍生資料，**不要推上 GitHub**）。

## 7. 改用原始分類模型

本包預設使用「依原始訓練程式（seed 42）在本機重現的模型」，尚未和原始模型逐檔比對。要改用原始模型：

1. 把原始的 `model.pkl` 與 `manifest.json` 放到一個資料夾（建議放在 repo 外的同層目錄，例如 `模組二_疾病分類/原始模型/`）。
2. 修改 `模組六_前端/webapp/model_config.json`：
   - `model_dir`：改成新資料夾（相對於 `webapp` 資料夾的路徑）；
   - `model_sha256`：改成原始 `model.pkl` 的 SHA256（應從可信管道取得，不要只用手上檔案自己算出的值）。
   - 建議一併更新 `origin`、`original`、`source_text`，讓畫面與報告正確標示模型來源。
3. **scikit-learn 必須是 1.9.1**：原始程式會檢查 `manifest.json` 記錄的 `sklearn_version` 是否和環境一致，不一致就拒絕載入，分類顯示「未分類」。

## 8. 模組五（RAG-LLM 診斷建議）現況

- **網頁接口與關閉設定已完成。** `module5_config.json` 的 `enabled` 預設為 `false`，本包維持關閉。關閉、無服務、假回應三種情況都已驗證：無服務或生成失敗時，模組四報告照常產生。
- **Windows 本機小模型試跑過**，但最近一次逐項引用驗收（R02 範例）**未通過**。
- **真實模型經網頁全程送件尚未驗證。**
- **網頁本身不依賴任何模型服務**：不需要 Ollama、大型模型、檢索索引或模型伺服器。本包也不含模組五程式包（`module5_config.json` 指向的 `模組五_診斷建議/cmr_module5_pack` 不在本包）。

## 9. PDF

`module4_report.py`（第 1592 行起）依序嘗試：瀏覽器無頭列印（Edge／Chrome）→ WeasyPrint → fpdf2 純文字版。Windows 內建 Edge，已驗證可產生 PDF；Mac 要先安裝 Chrome 或 Edge（見 4-5 節）。也可用環境變數 `REPORT_PDF_BROWSER` 指定瀏覽器執行檔。實際 PDF 版面和所用的轉檔方式有關，請以下載的 PDF 核對中文與版面。

## 10. 本包的實測範圍

打包時（2026-12-05，Windows、Python 3.12）實際檢查過的項目：

| 檢查 | 結果 |
|---|---|
| 19 個程式與設定檔和來源提交比對 | 程式邏輯相同，只整理了註解（去掉開發過程的日期與內部代號）。Python 比對去掉註解與說明字串後的語法樹，HTML、CSS、JavaScript、批次檔比對去掉註解後的內容，JSON 比對說明欄以外的值：19 個都相同 |
| Python 語法、兩頁 JavaScript 語法（`node --check`） | 通過 |
| 兩份 OFL 授權和官方發行包內檔案比對 | 一致（4,380／4,481 bytes） |
| `module5_config.json` 的 `enabled` | 布林 `false` |
| `.gitignore` 攔下病例輸出、示範資料、原始 repo、模型、資料集、`.venv`、快取、影像與權重的假檔名 | 通過 |
| 用 Flask test client 對本包送 10 個 GET：`/`、`/result`、`theme.css`、6 個字型、`/api/v1/cases` | 10 個都回 200、內容正確，病例清單為空；載入的 `app.py`、`module3_metrics.py` 都來自本包 |

**本包沒有實測的部分**：
- **macOS 全部未實機驗證**（第 4 節的安裝、啟動、5001 指令、PDF）。
- Windows：`啟動系統.bat` 雙擊啟動、5-4 節的 5001 指令、`pip install -r requirements.txt`、U-Net 推論、疾病分類、送件、產生 PDF，以及在你的電腦上重現。這些在原專題的 Windows 環境驗證過，但不是用這個包驗證的。

上面的 GET 只證明網頁與靜態資源可以載入。

## 11. 授權與來源

- 字型：Inter 與 Noto Sans TC 均為 SIL Open Font License 1.1，授權全文在 `模組六_前端/webapp/static/fonts/OFL_Inter.txt`、`OFL_NotoSansTC.txt`（取自官方發行包，未修改）。
- 資料：ACDC 資料集為 CC BY-NC-SA 4.0，僅限非商業研究；引用 Bernard et al., IEEE TMI 2018。
- 原始 repo、U-Net 權重、分類模型與資料集各有自己的保留與散布限制，本包不收錄。
- 本包程式的授權：尚待專題負責人指定。
