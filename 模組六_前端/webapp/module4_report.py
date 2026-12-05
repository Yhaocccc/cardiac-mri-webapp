# -*- coding: utf-8 -*-
"""
================================================================================
 模組四：臨床報告生成模組（SCMR 結構版）
================================================================================
 專題：Cardiac MRI Segmentation Assistance System

 【定位】
   報告骨架、數值呈現規則、受控詞彙、未評估項目聲明都依 SCMR 2022 報告指引；
   系統算不出來的項目，一律明確標示「尚未評估」，不留白、不自行生成。

 【依據文獻（引用請指到節號）】
   [SCMR]  Hundley WG, et al. SCMR guidelines for reporting cardiovascular
           magnetic resonance examinations. J Cardiovasc Magn Reson 2022;24:29.
   [KB]    Kawel-Boehm N, et al. Reference ranges ("normal values") for CMR in
           adults and children: 2020 update. J Cardiovasc Magn Reson 2020;22:87.
   [SM]    Schulz-Menger J, et al. Standardized image interpretation and
           post-processing in CMR – 2020 update. J Cardiovasc Magn Reson 2020;22:19.
   [AHA17] Cerqueira MD, et al. Standardized myocardial segmentation and
           nomenclature for tomographic imaging of the heart. Circulation 2002;105:539.

 【報告骨架】
   一、檢查資訊            SCMR I.B / I.D / I.E
   二、檢查方法            SCMR I.D.6
   三、影像發現
       3.1 左心室結構與功能  SCMR II.A.1
       3.2 右心室結構與功能  SCMR II.B
       3.3 區域分析（AHA 17 節段）SCMR II.A.1.v / II.A.2
       3.4 未評估項目聲明    預設不顯示，見 SHOW_NOT_ASSESSED
   四、結論                SCMR V
   五、免責與簽核          SCMR V / VI

 【輸入】三份 JSON（檔案路徑或 dict 皆可）
   classification ← 疾病分類（研究候選，或「未分類」）
   metrics        ← 模組三（含 regional 17 節段）
   patient        ← 模組六前端

 【輸出】report.md / report.html / report.pdf / report.json + 回傳 dict
   回傳 dict 另含：
   regional、not_assessed、scmr_coverage、data_provenance

 【執行】
   python module4_report.py
================================================================================
"""

import html as _html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime


# ==============================================================================
# §1  顯示開關與全域設定
# ==============================================================================

SHOW_DERIVED_METRICS = True    # SV / CO / CI / indexed 值。SCMR II.A.1.iv 列為建議必報 → 預設開
SHOW_META_LINE       = False   # 標題下方的「版本／SCMR 覆蓋率」說明列（展示時關閉；覆蓋率仍寫入 report.json）
SHOW_TABLE_HINT      = True    # 表格下方的參考範圍說明
SHOW_REGIONAL        = True    # 3.3 區域分析（AHA 17 節段）。改成 False 就整段不顯示，並自動列入 3.4 未評估項目
SHOW_EF_SEVERITY     = False
# 3.4 未評估項目聲明預設不顯示：Hundley 2022 只要求「有做才報告」與列出使用的序列（Table 1、
# II.D「should be reported if the sequences are acquired」），沒有要求逐條列出未執行項目；研究限制屬於論文。
# 改成 True 可恢復。report.json 的 not_assessed 欄位不受影響（前端仍在使用）。
SHOW_NOT_ASSESSED    = False   # EF 輕/中/重度分級。目前沒有 SCMR 體系內的出處 → 先關閉
# 節段壁厚只列數值與參考範圍，不作「高於／低於參考」判定。
# 原因：KB2020 Table 26 的來源研究量法（人工／中心線法）與本系統（Laplace 流線、節段加權平均）的可比性
# 尚未驗證。判定程式保留，改成 True 可恢復。
SHOW_THICKNESS_VERDICT = False
THICKNESS_VERDICT_OFF_NOTE = ("節段壁厚僅列數值與參考範圍（KB2020 Table 26）；本系統的壁厚量法與該參考範圍來源研究的量法"
                              "之可比性尚未驗證，故不作高於／低於判定。")

# 本系統限 18 歲以上成人使用（民法第 12 條成年年齡）。
# 網頁在 app.py 驗證時就擋下；這裡是命令列模式的保險。
AGE_MIN = 18
AGE_MIN_MESSAGE = "本系統限 18 歲以上成人使用（依民法第 12 條成年年齡），未滿 18 歲不產生報告。"

# 量測慣例：乳頭肌算進「血池」還是「心肌」。會決定要對照 [KB] 的哪一張表。
#   "blood_pool" → [KB] Table 5（臨床最常見做法）
#   "myocardium" → [KB] Table 2（尚未填入，見 README）
PAPILLARY_CONVENTION = "blood_pool"
# 依據：ACDC 官方評估頁 "the papillary muscles are included into the left cavity"
# (https://www.creatis.insa-lyon.fr/Challenge/acdc/evaluation.html) → 血池，對應 KB2020 Table 5 / Table 10。
# 注意：U-Net 預測遮罩是用 GT 訓練的，推定沿用同一慣例（未另行驗證）。
PAPILLARY_CONFIRMED  = True

# 示範資料標記：設為 True 時，依賴身高、體重、心率算出的值（indexed、CO、CI）一律加註「示範值」。
FORCE_DEMO_FLAG     = False
DEMO_FIELDS_DEFAULT = {"height_cm", "weight_kg", "bsa_m2", "hr"}

REPORT_VERSION = "模組四 v3.9"


# ==============================================================================
# §2  參考範圍、受控詞彙、異常規則（單一事實來源）
# ==============================================================================
# 參考範圍 = [KB] 表中的 lower–upper limit（mean ± 2SD），成人、SSFP。
# depends：這個值依賴哪些輸入，用來判斷要不要掛「示範值」標記。

REFERENCE_RANGES = {
    # ---- 左心室（[KB] Table 5：乳頭肌計入血池）----
    "lv_edv":          {"M": (83, 207),  "F": (70, 155),  "unit": "mL",       "label": "左心室舒張末期容積 LVEDV",   "src": "KB2020 Table 5", "depends": []},
    "lv_edvi":         {"M": (47, 107),  "F": (45, 93),   "unit": "mL/m²",    "label": "LVEDV 指數 LVEDVI",          "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lv_esv":          {"M": (19, 88),   "F": (15, 64),   "unit": "mL",       "label": "左心室收縮末期容積 LVESV",   "src": "KB2020 Table 5", "depends": []},
    "lv_esvi":         {"M": (11, 47),   "F": (10, 38),   "unit": "mL/m²",    "label": "LVESV 指數 LVESVI",          "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lv_sv":           {"M": (55, 127),  "F": (47, 99),   "unit": "mL",       "label": "左心室每搏輸出量 LVSV",      "src": "KB2020 Table 5", "depends": []},
    # 機制保留：M/F 設為 None → 只列數值、狀態「未判讀」，不自行填數字（新指標還沒查核時使用）
    "lv_svi":          {"M": (30, 66),   "F": (30, 59),   "unit": "mL/m²",    "label": "LVSV 指數 LVSVI",            "src": "KB2020 Table 5", "depends": ["bsa"]},
    "lvef":            {"M": (51, 76),   "F": (52, 79),   "unit": "%",        "label": "左心室射出分率 LVEF",        "src": "KB2020 Table 5", "depends": []},
    # CO/CI：用 Table 5（乳頭肌計入血池），與本表其他列一致
    "co":              {"M": (3.9, 8.3), "F": (3.0, 6.9), "unit": "L/min",    "label": "左心室心輸出量 LVCO",        "src": "KB2020 Table 5", "depends": ["hr"]},
    "ci":              {"M": (2.1, 4.3), "F": (1.9, 4.0), "unit": "L/min/m²", "label": "心臟指數 LVCI",              "src": "KB2020 Table 5", "depends": ["hr", "bsa"]},
    "myocardial_mass": {"M": (57, 152),  "F": (43, 103),  "unit": "g",        "label": "左心室心肌質量 LVM",         "src": "KB2020 Table 5", "depends": []},
    "mass_index":      {"M": (36, 75),   "F": (30, 59),   "unit": "g/m²",     "label": "LVM 指數 LVMI",              "src": "KB2020 Table 5", "depends": ["bsa"]},
    # ---- 右心室（[KB] Table 10：乳頭肌計入血池）。模組三輸出 RV（已以 ACDC 100 例確認與原始 repo 數值一致）----
    "rv_edv":          {"M": (87, 244),  "F": (68, 176),  "unit": "mL",       "label": "右心室舒張末期容積 RVEDV",   "src": "KB2020 Table 10", "depends": []},
    "rv_edvi":         {"M": (53, 123),  "F": (48, 104),  "unit": "mL/m²",    "label": "RVEDV 指數 RVEDVI",          "src": "KB2020 Table 10", "depends": ["bsa"]},
    "rv_esv":          {"M": (29, 117),  "F": (20, 80),   "unit": "mL",       "label": "右心室收縮末期容積 RVESV",   "src": "KB2020 Table 10", "depends": []},
    "rv_esvi":         {"M": (17, 59),   "F": (13, 48),   "unit": "mL/m²",    "label": "RVESV 指數 RVESVI",          "src": "KB2020 Table 10", "depends": ["bsa"]},
    "rvef":            {"M": (42, 72),   "F": (46, 74),   "unit": "%",        "label": "右心室射出分率 RVEF",        "src": "KB2020 Table 10", "depends": []},
    "rv_sv":           {"M": (43, 146),  "F": (39, 109),  "unit": "mL",       "label": "右心室每搏輸出量 RVSV",      "src": "KB2020 Table 10", "depends": []},
    "rv_svi":          {"M": (28, 75),   "F": (29, 66),   "unit": "mL/m²",    "label": "RVSV 指數 RVSVI",            "src": "KB2020 Table 10", "depends": ["bsa"]},
}

LV_KEYS = ["lv_edv", "lv_edvi", "lv_esv", "lv_esvi", "lv_sv", "lv_svi", "lvef", "co", "ci", "myocardial_mass", "mass_index"]
RV_KEYS = ["rv_edv", "rv_edvi", "rv_esv", "rv_esvi", "rv_sv", "rv_svi", "rvef"]
DERIVED_KEYS = {"lv_edvi", "lv_esvi", "lv_sv", "co", "ci", "mass_index", "rv_edvi", "rv_esvi", "rvef", "lv_svi", "rv_sv", "rv_svi"}

# 節段舒張末期壁厚參考範圍（mm），[KB] Table 26，短軸、成人、排除乳頭肌與肌小樑
SEGMENT_THICKNESS_REF = {
    #  id: (男 lo, 男 hi, 女 lo, 女 hi)
    1: (5, 10, 4, 9),   2: (6, 12, 5, 10),  3: (6, 11, 5, 9),   4: (6, 10, 4, 8),
    5: (5, 10, 4, 9),   6: (5, 10, 4, 8),   7: (4, 9, 4, 8),    8: (5, 10, 4, 8),
    9: (6, 10, 5, 9),  10: (5, 9, 4, 8),   11: (4, 9, 3, 7),   12: (4, 9, 4, 8),
   13: (4, 9, 3, 9),   14: (4, 9, 4, 8),   15: (4, 8, 3, 7),   16: (4, 8, 4, 8),
}

SEGMENT_NAME_ZH = {
    "basal_anterior": "基底前壁", "basal_anteroseptal": "基底前中隔", "basal_inferoseptal": "基底下中隔",
    "basal_inferior": "基底下壁", "basal_inferolateral": "基底下側壁", "basal_anterolateral": "基底前側壁",
    "mid_anterior": "中段前壁", "mid_anteroseptal": "中段前中隔", "mid_inferoseptal": "中段下中隔",
    "mid_inferior": "中段下壁", "mid_inferolateral": "中段下側壁", "mid_anterolateral": "中段前側壁",
    "apical_anterior": "心尖前壁", "apical_septal": "心尖中隔", "apical_inferior": "心尖下壁",
    "apical_lateral": "心尖側壁", "apical_cap": "心尖頂",
}

# ---- SCMR 受控詞彙：報告只能從這些清單選值 ----
WALL_MOTION_TERMS = ("normal", "hyperkinetic", "hypokinetic", "akinetic", "dyskinetic",
                     "dyssynchronous", "not evaluable due to artifact", "not assessed")   # II.A.2.i
WALL_THICKNESS_TERMS = ("thin", "hypertrophied", "normal")                                  # II.A.1.v
HYPERTROPHY_PATTERNS = ("concentric", "eccentric", "asymmetric")                            # II.A.1.v
ANEURYSM_TERMS = ("true", "false")                                                          # II.A.2.iii
SEPTAL_CURVATURE_TERMS = ("normal (right convex)", "flat", "bowing into LV")               # II.B.3
# 以下本系統無法產生，先定義以備擴充 / RAG 詞彙
LGE_DISTRIBUTION = ("subepicardial", "intramural", "subendocardial", "transmural")
LGE_TRANSMURALITY = ("≤25%", "26–50%", "51–75%", "76–100%")
LGE_PATTERN = ("focal", "multifocal", "diffuse")
LGE_INTERPRETATION = ("ischemic injury", "nonischemic injury or infiltration")

# 「尚未判定」不是 SCMR 用詞，是本系統狀態：增厚率 → SCMR 用詞的閾值尚未定義
PENDING = "尚未判定"

# ---- 異常發現代碼表 ----
# 報告 3.1、3.2 表格下的說明行。
# 下面 6 條規則用的都是絕對值（lv_edv、lvef、rv_edv、rvef、myocardial_mass、co），沒有用指數化值。
FINDING_BASIS_NOTE = "異常發現依絕對值判定；體表面積指數化值的判定見上表。"
# 3.1、3.2 表格下的說明，一句一行。
TABLE_HINT_LINES = (
    "參考範圍：成人、依生理性別區分之 mean ± 2SD（Kawel-Boehm 2020）。",
    "「↑ 偏高／↓ 偏低」表示數值超出參考範圍。",
)


def _table_note_lines(ctx, section):
    """3.1（section＝LV）、3.2（RV）表格下的說明，一句一行：參考範圍、箭頭意思、判定依據，最後是缺值原因。"""
    lines = list(TABLE_HINT_LINES) if SHOW_TABLE_HINT else []
    lines.append(FINDING_BASIS_NOTE)
    lines += (ctx.get("missing_notes") or {}).get(section, [])
    return lines
# 17 節段算不出來時，報告 3.3 只寫固定句；report.json 的 regional_note 保留原因（除錯用）
REGIONAL_NA_TEXT = "17 節段無法計算（原因見審閱頁的分析狀態）。"
# 指標沒列出時寫出原因。
#   依實際缺什麼決定：有每搏輸出量卻沒有 CO → 沒有心率；有容積卻沒有 BSA → 沒有身高或體重。
#   網頁的心率是必填，「未提供心率」只會出現在命令列模式或舊資料。
NO_HR_NOTE = "未提供心率，未計算心輸出量（CO）與心臟指數（CI）。"
NO_BSA_NOTE_LV = "未提供身高或體重，未計算體表面積及指數化數值（含心臟指數）。"
NO_BSA_NOTE_RV = "未提供身高或體重，未計算體表面積及指數化數值。"

FINDING_RULES = [
    ("LV_DILATION",        "左心室擴大",         lambda d: d.get("lv_edv_status") == "high"),
    ("LV_SYS_DYSFUNCTION", "左心室收縮功能下降", lambda d: d.get("lvef_status") == "low"),
    ("RV_DILATION",        "右心室擴大",         lambda d: d.get("rv_edv_status") == "high"),
    ("RV_SYS_DYSFUNCTION", "右心室收縮功能下降", lambda d: d.get("rvef_status") == "low"),
    ("MYO_HYPERTROPHY",    "心肌質量增加",       lambda d: d.get("myocardial_mass_status") == "high"),
    ("LOW_CARDIAC_OUTPUT", "心輸出量偏低",       lambda d: d.get("co_status") == "low"),
]

# ---- 未評估項目（主動標註，不留白）----
# (SCMR 節次, 項目, 說明)
NOT_ACQUIRED = [
    ("II.D", "延遲釓劑增強（LGE）", "本次檢查未執行延遲釓劑增強（LGE）序列，故未評估心肌纖維化或疤痕。"),
    ("II.H", "組織特徵（T1 / T2 / T2* / ECV）", "本次檢查未執行 T1 / T2 / T2* mapping，故未評估心肌組織特徵（水腫、鐵沉積、瀰漫性纖維化）。"),
    ("II.E", "血管擴張劑壓力灌流", "本次檢查未執行灌流序列，故未評估心肌缺血。"),
    ("II.F", "壓力功能（dobutamine / 運動）", "本次檢查未執行壓力測試，故未評估可誘發之壁運動異常。"),
    ("II.G", "血流定量（phase contrast）", "本次檢查未執行速度編碼序列，故未評估血流、瓣膜逆流或壓力差。"),
    ("II.J–M", "心房、心包膜、腫塊與血栓、血管造影", "本系統未分析上述結構。"),
]
NOT_IMPLEMENTED = [
    # 模組三會計算右心室；只有「沒有遮罩，或遮罩裡沒有右心室」時才會走到這一條
    ("II.B", "右心室結構與功能", "本次沒有取得右心室容積（沒有分割遮罩，或遮罩中沒有右心室），故 RVEDV / RVESV / RVEF 及其指數化值未評估。"),
    ("II.B.3", "室間隔曲度", "尚未實作。"),
    ("II.A.2.i", "區域壁運動用詞", "已列出各節段增厚率，但增厚率轉換為 SCMR 用詞的閾值尚未定義，故用詞欄暫不判定。"),
    ("II.A.1.v", "壁厚分類與肥厚型態", "thin / hypertrophied / normal 之判準尚未定義，故暫不判定。"),
    ("II.A.2.iii", "心室瘤", "尚未實作。"),
    ("II.I", "應變（strain）", "本系統未分析（SCMR 列為可選）。"),
]

DISCLAIMER = "本報告由研究用原型系統自動產生，僅供學術研究與教學展示，非醫療器材，不得用於臨床診斷或治療決策。"
# 模組五（LLM）內容寫進報告「4.1」時固定的第一行。必須與 module5_adapter.DISCLAIMER 一致。
M5_DISCLAIMER = "由大型語言模型依指引產生之草稿，非診斷，請醫師複核"


def _m5_citations(m5o):
    """模組五的引用清單轉成文字清單（字串照用；其他型別轉成 JSON 文字）。"""
    cites = m5o.get("citations")
    if not isinstance(cites, list):
        return []
    return [c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) for c in cites]


# ==============================================================================
# §3  小工具函式
# ==============================================================================

def _load(src):
    """檔案路徑字串或 dict 都能吃，統一轉成 dict。"""
    if isinstance(src, str):
        with open(src, "r", encoding="utf-8") as f:
            return json.load(f)
    return src if isinstance(src, dict) else {}


def g(d, key, default="N/A"):
    if not isinstance(d, dict):
        return default
    v = d.get(key, default)
    return default if v in (None, "") else v


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _round(x, n=1):
    return None if x is None else round(x, n)


def _sex_key(patient):
    s = str(g(patient, "sex", "")).strip()
    return "F" if s in ("女", "F", "Female", "female") else "M"


def _vocab(term, allowed):
    """受控詞彙守門員：不在清單內的值直接報錯，防止自由生成形容詞。"""
    if term not in allowed and term != PENDING:
        raise ValueError(f"「{term}」不在 SCMR 受控詞彙清單內：{allowed}")
    return term


def _fmt(v, n=None):
    if v is None:
        return "—"
    if n is not None and isinstance(v, (int, float)):
        return f"{v:.{n}f}"
    if isinstance(v, float) and v.is_integer():
        return f"{v:.1f}"
    return str(v)


def _demo_fields(patient):
    fields = set()
    meta = patient.get("_meta") if isinstance(patient, dict) else None
    if isinstance(meta, dict):
        fields |= set(meta.get("demo_fields") or [])
    if FORCE_DEMO_FLAG:
        fields |= DEMO_FIELDS_DEFAULT
    return fields


# ==============================================================================
# §4  衍生指標計算
# ==============================================================================

def derive_metrics(metrics, patient):
    """由模組三的基礎指標 + 前端病患資料，推導 SV / CO / CI / indexed 值。"""
    out = dict(metrics)
    lv_edv, lv_esv = _num(metrics.get("lv_edv")), _num(metrics.get("lv_esv"))
    rv_edv, rv_esv = _num(metrics.get("rv_edv")), _num(metrics.get("rv_esv"))
    mass = _num(metrics.get("myocardial_mass"))
    hr = _num(g(patient, "hr", None))

    # BSA：前端有給就用；沒有就用身高體重。Mosteller，與原始 repo 的 portable_metrics 及前端一致
    bsa = _num(patient.get("bsa_m2") or patient.get("bsa"))
    if bsa is None:
        h = _num(patient.get("height_cm") or patient.get("height"))
        w = _num(patient.get("weight_kg") or patient.get("weight"))
        if h and w:
            bsa = (h * w / 3600.0) ** 0.5
    out["bsa"] = _round(bsa, 3)

    if lv_edv is not None and lv_esv is not None and lv_edv > 0:
        out["lv_sv"] = _round(lv_edv - lv_esv)
        out["lvef"] = _round(_num(metrics.get("ef")) if metrics.get("ef") is not None
                             else (lv_edv - lv_esv) / lv_edv * 100)
    if rv_edv is not None and rv_esv is not None and rv_edv > 0:
        out["rv_sv"] = _round(rv_edv - rv_esv)
        # 與 LVEF 一致，優先用模組三／portable_metrics 算好的 rv_ef（用未四捨五入的容積算），
        # 沒有才用容積重算
        out["rvef"] = _round(_num(metrics.get("rv_ef")) if metrics.get("rv_ef") is not None
                             else (rv_edv - rv_esv) / rv_edv * 100)
    if out.get("lv_sv") is not None and hr:
        out["co"] = _round(out["lv_sv"] * hr / 1000.0, 2)
    if bsa:
        for src, dst in (("lv_edv", "lv_edvi"), ("lv_esv", "lv_esvi"),
                         ("rv_edv", "rv_edvi"), ("rv_esv", "rv_esvi")):
            v = _num(metrics.get(src))
            if v is not None:
                out[dst] = _round(v / bsa)
        if mass is not None:
            out["mass_index"] = _round(mass / bsa)
        # SVi = SV / BSA（SCMR II.A.1.iv / II.B.1.iv）。用未四捨五入的容積計算
        if lv_edv is not None and lv_esv is not None and lv_edv > 0:
            out["lv_svi"] = _round((lv_edv - lv_esv) / bsa)
        if rv_edv is not None and rv_esv is not None and rv_edv > 0:
            out["rv_svi"] = _round((rv_edv - rv_esv) / bsa)
        if out.get("co") is not None:
            out["ci"] = _round(out["co"] / bsa, 2)
    return out


# ==============================================================================
# §5  全域指標判定（SCMR II.A.1.iii：每個數值附參考範圍與判讀方向）
# ==============================================================================

# ---- 模組三全域 QC ----
# 模組三的 qc：status = PASS／WARN／FAIL；app.py 在「沒有遮罩」時給 NOT_RUN（沒有任何指標）。
# FAIL 時哪些指標不可判讀：依 flag 代碼決定範圍；不認識的 FAIL 代碼一律全部不判讀（保守）。
_MASS_KEYS = ["myocardial_mass", "mass_index"]
_LV_ONLY_KEYS = [k for k in LV_KEYS if k not in _MASS_KEYS]
QC_FAIL_SCOPE = {
    "LV_ESV_GE_EDV": LV_KEYS,           # ED／ES 可能顛倒：LV 全部（含 ED 心肌質量）
    "RV_ESV_GE_EDV": RV_KEYS,
    "LV_EMPTY":      _LV_ONLY_KEYS,
    "MYO_EMPTY":     _MASS_KEYS,
    "RV_EMPTY":      RV_KEYS,
}
QC_BLOCK_MARK = "QC 未通過，不判讀"
# 哪些 FAIL 會讓「17 節段」也不可判讀。
#   LV_ESV_GE_EDV：ED／ES 可能顛倒 →「ED 壁厚」其實是 ES、增厚率為負
#   MYO_EMPTY／LV_EMPTY：心肌或左心室腔沒分割到 → 壁厚無從量起
#   不認識的 FAIL 代碼（不在 QC_FAIL_SCOPE 裡）→ 保守起見一律不判讀
# RV_ESV_GE_EDV、RV_EMPTY 只影響右心室，不擋 17 節段（右心室插入點的問題由模組二的節段分配 QC 另外提醒）。
QC_FAIL_REGIONAL = {"LV_ESV_GE_EDV", "MYO_EMPTY", "LV_EMPTY"}
# ED 與 ES 的像素間距或影像大小不同 → 整份不判讀。
#   依據：同一次 cine 掃描的 ED、ES 是同一組切片，幾何必定相同；不同就代表檔案配錯（例如不同病人）。
#   這是掃描原理，不是自訂門檻。模組三只給 WARN，由模組四在這裡升級成不可判讀。
#   限制：兩個不同病人的幾何剛好相同時察覺不到；NIfTI 沒有身分資料，系統無法驗證影像是不是同一個人。
QC_GEOMETRY_CODES = {"SPACING_MISMATCH", "SHAPE_MISMATCH"}


def qc_geometry_mismatch(qc):
    """模組三 qc（metrics["qc"]）有 ED／ES 幾何不同的代碼時回傳 True。app.py 也用它決定不做疾病分類。"""
    flags = (qc or {}).get("flags") if isinstance(qc, dict) else None
    return any(isinstance(f, dict) and f.get("code") in QC_GEOMETRY_CODES for f in (flags or []))


# 品質檢查訊息的白話對照（讀者是醫師，不是工程師）。
#   原始訊息（含英文縮寫、原始數值）留在 report.json 的 module3_qc.flags 與 metrics.json；
#   這裡只決定報告、審閱頁、module5_input 顯示的文字。代碼出自 module3_metrics.py 的 flag() 呼叫與
#   integration.py 的 CROSSCHECK_MISMATCH；不在表裡的代碼照原文（MYO_ED_ES_DIFF 原文已是中文）。
_QC_STRUCT_ZH = {"LV": "左心室腔", "RV": "右心室", "MYO": "心肌"}
QC_CODE_TEXT = {
    "SPACING_MISMATCH":    "ED 與 ES 影像的像素間距不同（可能不是同一次檢查的影像）",
    "SHAPE_MISMATCH":      "ED 與 ES 影像大小不同（可能不是同一次檢查的影像）",
    "LV_ESV_GE_EDV":       "左心室收縮末期容積大於或等於舒張末期容積（ED／ES 可能顛倒或分割錯誤）",
    "RV_ESV_GE_EDV":       "右心室收縮末期容積大於或等於舒張末期容積（ED／ES 可能顛倒或分割錯誤）",
    "CROSSCHECK_MISMATCH": "系統內部核對發現部分指標數值有差異，請複核數值",
    "NO_MASK":             "沒有可用的分割結果",
}


def _qc_flag_text(f):
    code, msg = f.get("code"), str(f.get("message") or "")
    if code in QC_CODE_TEXT:
        return QC_CODE_TEXT[code]
    if isinstance(code, str) and code.endswith("_EMPTY") and code[:-6] in _QC_STRUCT_ZH:
        # 原文例：「LV 在 ED 沒有任何體素，相關指標不輸出」→ 時相照原文
        phase = "舒張末期（ED）" if "在 ED" in msg else ("收縮末期（ES）" if "在 ES" in msg else "舒張末期或收縮末期")
        return f"{_QC_STRUCT_ZH[code[:-6]]}在{phase}沒有分割到任何區域，相關指標不輸出"
    return msg
# 區域資料沒有 thickness_unit="mm" → 是舊版計算（壁厚是體素單位），壁厚不可對照 mm 的參考範圍
UNIT_UNKNOWN_MARK = "單位未確認，不判讀"


def _missing_input_notes(m):
    """回傳 {"LV": [...], "RV": [...]}，3.1／3.2 表格下的缺值說明。"""
    lv, rv = [], []
    no_bsa = _num(m.get("bsa")) is None
    if _num(m.get("lv_sv")) is not None and _num(m.get("co")) is None:
        lv.append(NO_HR_NOTE)
    if no_bsa and any(_num(m.get(k)) is not None for k in ("lv_edv", "lv_esv", "myocardial_mass")):
        lv.append(NO_BSA_NOTE_LV)
    if no_bsa and any(_num(m.get(k)) is not None for k in ("rv_edv", "rv_esv")):
        rv.append(NO_BSA_NOTE_RV)
    return {"LV": lv, "RV": rv}


def evaluate_module3_qc(metrics_in):
    """
    回傳 dict 或 None（metrics 沒有 qc 欄位，例如舊版資料）：
      status, flags, blocked_keys（FAIL 時不判讀的指標）, no_mask, text（給報告用的一行說明）
    """
    qc = metrics_in.get("qc") if isinstance(metrics_in, dict) else None
    if not isinstance(qc, dict) or not qc.get("status"):
        return None
    status = raw_status = str(qc["status"])
    flags = [f for f in (qc.get("flags") or []) if isinstance(f, dict)]
    blocked = set()
    regional_blocked = False                     # 17 節段是否也不可判讀
    if status == "FAIL":
        for f in flags:
            if f.get("level") == "FAIL":
                code = f.get("code")
                blocked |= set(QC_FAIL_SCOPE.get(code, LV_KEYS + RV_KEYS))
                if code in QC_FAIL_REGIONAL or code not in QC_FAIL_SCOPE:
                    regional_blocked = True
    geometry = status != "NOT_RUN" and qc_geometry_mismatch(qc)
    if geometry:                                  # 幾何不同 → 全部指標與 17 節段都不判讀
        status = "FAIL"
        blocked = set(LV_KEYS + RV_KEYS)
        regional_blocked = True
    # 顯示用文字一律走白話對照；原始訊息留在 flags
    msgs = "；".join(t for t in (_qc_flag_text(f) for f in flags if f.get("code") != "NO_MASK") if t)
    if status == "NOT_RUN":
        text = "沒有分割遮罩，未計算任何指標"
    elif status == "FAIL":
        text = f"未通過：{msgs}。受影響的指標不予判讀，也不列入異常發現。"
    elif status == "WARN":
        text = f"有警示：{msgs}。請醫師複核分割結果。"
    else:
        text = "通過"
    return {"status": status, "raw_status": raw_status,          # raw_status＝模組三原本給的狀態
            "geometry_mismatch": geometry,
            "flags": flags, "blocked_keys": sorted(blocked),
            "regional_blocked": regional_blocked,
            "no_mask": status == "NOT_RUN", "messages": msgs, "text": text}


def evaluate_metrics(metrics, patient, qc=None):
    """回傳 (rows, status_map)。rows 另含 section / src / demo / qc_blocked 欄位。"""
    sex = _sex_key(patient)
    demo = _demo_fields(patient)
    demo_bsa = bool(demo & {"height_cm", "weight_kg", "bsa_m2"})
    demo_hr = "hr" in demo
    blocked = set((qc or {}).get("blocked_keys") or [])
    rows, status_map = [], {}

    for key in LV_KEYS + RV_KEYS:
        if key in DERIVED_KEYS and not SHOW_DERIVED_METRICS:
            continue
        spec = REFERENCE_RANGES[key]
        value = _num(metrics.get(key))
        if value is None:
            continue
        if spec[sex] is None:          # 參考範圍尚未查核：只列數值、不判讀
            lo = hi = None
            status, mark = "na", "未判讀（參考範圍待查核）"
        else:
            lo, hi = spec[sex]
        if key in blocked:             # 模組三 QC 未通過 → 只列數值，不判讀、不進異常發現
            status, mark = "na", QC_BLOCK_MARK
        elif lo is None:
            pass
        elif value < lo:
            status, mark = "low", "↓ 偏低"
        elif value > hi:
            status, mark = "high", "↑ 偏高"
        else:
            status, mark = "normal", "正常"

        notes = []
        if key == "lvef" and SHOW_EF_SEVERITY:
            pass  # 分級出處確定後再實作
        is_demo = ("bsa" in spec["depends"] and demo_bsa) or ("hr" in spec["depends"] and demo_hr)
        if "bsa" in spec["depends"] and demo_bsa:
            notes.append("BSA 為示範值")
        if "hr" in spec["depends"] and demo_hr:
            notes.append("心率為示範值")
        # 只有示範心率（命令列模式）才逐列標示。

        rows.append({
            "key": key, "label": spec["label"], "value": value, "unit": spec["unit"],
            "ref": "待查核" if lo is None else f"{lo}–{hi}", "status": status, "mark": mark, "note": "；".join(notes),
            "section": "LV" if key in LV_KEYS else "RV", "src": spec["src"], "demo": is_demo,
            "qc_blocked": key in blocked,
        })
        status_map[f"{key}_status"] = status
    return rows, status_map


def collect_findings(status_map):
    findings = []
    for code, label, rule in FINDING_RULES:
        try:
            if rule(status_map):
                findings.append({"code": code, "label": label})
        except Exception:
            pass
    return findings


# ==============================================================================
# §6  區域分析：AHA 17 節段（SCMR II.A.1.v 壁厚、II.A.2.i 壁運動）
# ==============================================================================

# 17 節段（模組二的 AHA 映射）QC 的白話說明。「失敗／警示」是節段分配 QC，不是分析失敗，也與模組三全域 QC 無關。
# 句子和審閱頁（result.html 的 REGIONAL_QC_CODES）逐字相同：
#   代碼 → 一句話範本（{n} 是件數），一個代碼一句、句末句號、不用分號；不認得的代碼不顯示英文原文，併到「其他」。
REGIONAL_QC_CODES = {
    "AHA_RVIP_NOT_FOUND":      "{n} 張切片看不到右心室與心肌的交界，不納入 17 節段計算。",
    "AHA_RVIP_LOW_CONFIDENCE": "{n} 張切片的右心室插入點較不確定，已參考相鄰切片校正方向。",
    # 代碼的意思依原始 repo 的 aha.py：
    #   ANGLE_JUMP：aha.py 第 316–345 行，門檻是程式設定（config.py 35 度，出處未求證）→ 不寫數字、不寫成臨床標準；之後一律做相鄰切片平滑。
    #   PHASE_SLICE_MISSING：aha.py 第 579–604 行，ED、ES 兩個時相都會檢查；措辭不寫時相。
    #   （讀碼推論：參考切片在 ED 已要求左心室腔與心肌面積都 ≥ 25 mm²，build_ed_reference 第 147–155 行，實際上只會在 ES 觸發。）
    #   與 result.html 的 REGIONAL_QC_CODES 必須一致。
    "AHA_RVIP_ANGLE_JUMP":     "相鄰切片的右心室插入點方向變化較大 {n} 處，已自動平滑。",
    "AHA_PHASE_SLICE_MISSING": "{n} 張切片找不到左心室腔或心肌，該層不計。",
}
REGIONAL_QC_OTHER = "其他節段定位提醒 {n} 項。"
REGIONAL_QC_NO_DETAIL = "節段定位有 {n} 項提醒（明細未記錄）。"
REGIONAL_QC_GLOBAL_OK = "全域指標不受影響。"   # 報告 3.3 在全域指標下方，不寫「上方」（審閱頁右欄才寫「上方」）


def _qc_int(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def regional_qc_text(qc):
    """
    回傳一句一行（以換行字元分隔）的節段定位提醒；沒有任何提醒回傳空字串。
    邏輯和 result.html 的 regionalQcText() 相同。
    """
    qc = qc or {}
    fails, warns = _qc_int(qc.get("qc_fail_count")), _qc_int(qc.get("qc_warn_count"))
    bd = [b for b in (qc.get("breakdown") or []) if isinstance(b, dict)]
    if not bd:
        return REGIONAL_QC_NO_DETAIL.format(n=fails + warns) if (fails or warns) else ""
    parts, other = [], 0
    for b in bd:
        tpl = REGIONAL_QC_CODES.get(b.get("code"))
        if tpl:
            parts.append(tpl.format(n=b.get("count")))
        else:
            other += _qc_int(b.get("count"))
    other += fails + warns - sum(_qc_int(b.get("count")) for b in bd)
    if other > 0:
        parts.append(REGIONAL_QC_OTHER.format(n=other))
    return "\n".join(parts)


def evaluate_regional(metrics, patient, qc=None):
    """
    qc = evaluate_module3_qc() 的結果。qc["regional_blocked"] 為真時，
    每個節段只列數值、判定寫「QC 未通過，不判讀」（壁運動用詞也不判定）。
    regional 沒有 thickness_unit="mm"（舊版計算，體素單位）時，壁厚判定寫「單位未確認，不判讀」。
    """
    if not SHOW_REGIONAL:
        return None
    reg = metrics.get("regional")
    if not isinstance(reg, dict) or not reg.get("segments"):
        return None
    sex = _sex_key(patient)
    blocked = bool((qc or {}).get("regional_blocked"))
    unit = reg.get("thickness_unit")
    unit_ok = unit == "mm"
    rows = []
    for s in sorted(reg["segments"], key=lambda x: x.get("segment_id", 0)):
        sid = s.get("segment_id")
        name = s.get("segment_name", "")
        ed = _num(s.get("thickness_ed_mean_mm"))
        es_mean = _num(s.get("thickness_es_mean_mm"))
        pct = _num(s.get("wall_thickening_pct"))
        passed = s.get("status") == "pass" and ed is not None

        ref_txt, t_status, t_mark = "—", "na", "—"
        if sid in SEGMENT_THICKNESS_REF and passed:
            mlo, mhi, flo, fhi = SEGMENT_THICKNESS_REF[sid]
            lo, hi = (flo, fhi) if sex == "F" else (mlo, mhi)
            ref_txt = f"{lo}–{hi}"
            if blocked:                       # 模組三 QC 未通過 → 只列數值
                t_status, t_mark = "na", QC_BLOCK_MARK
            elif not unit_ok:                 # 舊版計算（體素單位）→ 不對照 mm 的參考範圍
                t_status, t_mark = "na", UNIT_UNKNOWN_MARK
            elif not SHOW_THICKNESS_VERDICT:  # 量法可比性未驗證 → 只列數值與參考範圍
                t_status, t_mark = "na", "—"
            elif ed < lo:
                t_status, t_mark = "low", "↓ 低於參考"
            elif ed > hi:
                t_status, t_mark = "high", "↑ 高於參考"
            else:
                t_status, t_mark = "normal", "參考範圍內"

        if sid == 17:
            motion = _vocab("not assessed", WALL_MOTION_TERMS)
            reason = "短軸影像無法涵蓋心尖頂（[SM] 建議以長軸評估）"
        elif not passed:
            motion = _vocab("not evaluable due to artifact", WALL_MOTION_TERMS)
            reason = f"節段品管未通過（status = {s.get('status')}）"
        elif blocked:
            motion = _vocab(PENDING, WALL_MOTION_TERMS)
            reason = "分割品質檢查未通過，不判讀"
        else:
            motion = _vocab(PENDING, WALL_MOTION_TERMS)
            reason = "閾值尚未定義"

        rows.append({
            "qc_blocked": blocked,
            "segment_id": sid, "segment_name": name, "segment_name_zh": SEGMENT_NAME_ZH.get(name, name),
            "level": s.get("level"), "status": s.get("status"),
            "thickness_ed_mean_mm": ed, "thickness_es_mean_mm": es_mean,
            "wall_thickening_pct": pct, "thickness_ref": ref_txt,
            "thickness_status": t_status, "thickness_mark": t_mark,
            "wall_motion": motion, "wall_motion_reason": reason,
            # 節段內取樣點最大值（只當數值，不套任何門檻）
            "thickness_ed_max_mm": _num(s.get("thickness_ed_max_mm")),
        })

    src = reg.get("segmentation_source")
    src_txt = {"gt": "醫師標註遮罩（Ground Truth）", "pred": "U-Net 預測遮罩"}.get(src, "未標示")
    summary = reg.get("summary", {}) or {}
    return {
        "scheme": reg.get("scheme", "AHA 17-segment"),
        "segmentation_source": src,
        "segmentation_source_text": src_txt,
        "is_ground_truth": src == "gt",
        "summary": summary,
        "qc": reg.get("qc", {}) or {},
        "thickness_unit": unit,                  # "mm"＝在毫米格點上計算；None＝舊版計算（體素單位，不可信）
        "thickness_unit_ok": unit_ok,
        "geometry_policy": reg.get("geometry_policy"),
        "qc_blocked": blocked,                   # 模組三全域 QC 未通過 → 本節只列數值、不判讀
        "qc_block_text": (qc or {}).get("messages") if blocked else None,
        "thickness_verdict_enabled": SHOW_THICKNESS_VERDICT,   # False＝節段壁厚不判高低
        "wall_thickness_class": _vocab(PENDING, WALL_THICKNESS_TERMS),
        "rows": rows,
    }


# ==============================================================================
# §7  SCMR 覆蓋率：本系統可提供的建議欄位中，實際填入的比例
# ==============================================================================

def scmr_coverage(patient, metrics, regional, classification):
    def has(k):
        return _num(metrics.get(k)) is not None
    items = [
        ("I.B",      "病患識別碼",       g(patient, "id", None) is not None),
        ("I.B",      "年齡",             g(patient, "age", None) is not None),
        ("I.B",      "性別",             g(patient, "sex", None) is not None),
        ("I.D.4",    "檢查適應症",       g(patient, "indication", None) is not None),
        ("I.D.1",    "檢查日期",         g(patient, "exam_date", None) is not None),
        ("I.D.6",    "使用序列清單",     True),
        ("I.E",      "身高",             _num(patient.get("height_cm") or patient.get("height")) is not None),
        ("I.E",      "體重",             _num(patient.get("weight_kg") or patient.get("weight")) is not None),
        ("I.E",      "BSA",              has("bsa")),
        ("I.E",      "心率",             _num(g(patient, "hr", None)) is not None),
        ("I.E",      "血壓",             g(patient, "bp", None) is not None),
        ("II.A.1",   "LVEDV",            has("lv_edv")),
        ("II.A.1",   "LVESV",            has("lv_esv")),
        ("II.A.1",   "LVSV",             has("lv_sv")),
        ("II.A.1",   "LVEF",             has("lvef")),
        ("II.A.1",   "LVCO",             has("co")),
        ("II.A.1",   "LVM",              has("myocardial_mass")),
        ("II.A.1.iv", "LVEDVI",          has("lv_edvi")),
        ("II.A.1.iv", "LVESVI",          has("lv_esvi")),
        ("II.A.1.iv", "LVSVI",           has("lv_svi") and REFERENCE_RANGES["lv_svi"]["M"] is not None),   # 有值且參考範圍已查核才算填入
        ("II.A.1.iv", "LVCI",            has("ci")),
        ("II.A.1.iv", "LVMI",            has("mass_index")),
        ("II.A.1.v", "壁厚分類",         False),
        ("II.A.2.i", "區域壁運動（17 節段）", False),
        ("II.A.2.iii", "心室瘤",         False),
        ("II.B.1",   "RVEDV",            has("rv_edv")),
        ("II.B.1",   "RVESV",            has("rv_esv")),
        ("II.B.1",   "RVSV",             has("rv_sv")),
        ("II.B.1",   "RVEF",             has("rvef")),
        ("II.B.1.iv", "RVEDVI",          has("rv_edvi")),
        ("II.B.1.iv", "RVESVI",          has("rv_esvi")),
        ("II.B.3",   "室間隔曲度",       False),
        ("V",        "結論",             True),
    ]
    filled = sum(1 for *_x, ok in items if ok)
    return {
        "filled": filled, "total": len(items), "ratio": round(filled / len(items), 3),
        "definition": "本系統技術上可達成的 SCMR 建議欄位中，實際填入的比例",
        "items": [{"scmr": s, "item": n, "filled": ok} for s, n, ok in items],
    }


# ==============================================================================
# §8  文字生成（摘要、結論、給模組五的查詢字串）
# ==============================================================================

def _row(rows, key):
    return next((r for r in rows if r["key"] == key), None)


CLS_NOT_PRODUCED = "疾病分類：未產生研究候選（原因見審閱頁的分析狀態）。"


def _md_paragraphs(text):
    """多行文字轉成 Markdown 段落（每行之間空一行）。"""
    return "\n\n".join(x for x in str(text or "").split("\n") if x.strip())


def make_conclusion(rows, findings, classification, patient, qc=None):
    """
    SCMR V：結論要把發現連回臨床問題。這裡只做量化事實的彙整，不下診斷。
    - 定量結果每項一行（數值、範圍、判定、依據的性別）；沒填適應症不寫句子；
      研究候選那行寫成「…，非診斷。」；報告看得到的文字不出現 SCMR 字樣。
    - 先收集「句子清單」，每個語意單位一行，用 "\\n" 接起來（report.json 的 conclusion 是多行文字）。
    - 結論不寫「分類模型來源」；模型說明寫在「二、檢查方法」。
    - label＝「未分類」（分類失敗或未執行）時寫固定句，不把錯誤訊息（可能含本機路徑）印進報告；
      錯誤細節留在 pipeline.json 與 report.json 的 classification.source。
    """
    lines = []
    parts = []
    qc_status = (qc or {}).get("status")
    # 每一項一行，寫出數值、單位、參考範圍與判定（直接用 metric_rows 的 ref、mark，不另外算）。
    # 左心室射出分率一律列；舒張末期容積、收縮末期容積、心肌質量只有偏高或偏低時才列。
    ef = _row(rows, "lvef")
    if ef and not ef.get("qc_blocked"):
        parts.append(_conclusion_item("左心室射出分率", ef))
    for key, name in (("lv_edv", "左心室舒張末期容積"), ("lv_esv", "左心室收縮末期容積"), ("myocardial_mass", "左心室心肌質量")):
        r = _row(rows, key)
        if r and not r.get("qc_blocked") and r["status"] in ("high", "low"):
            parts.append(_conclusion_item(name, r))
    if qc_status == "NOT_RUN":
        lines.append("本次沒有分割遮罩，無法計算任何定量指標。")
    elif parts:
        lines.append(f"定量結果（參考範圍：{CONCLUSION_REF_SOURCE}，依輸入性別：{_conclusion_sex(patient)}）：")
        lines.extend(parts)
    else:
        lines.append("定量結果：無可用之定量結果。")
    if qc_status == "FAIL":
        # 報告本文用醫師看得懂的「分割品質檢查」，不寫模組名稱
        lines.append(f"分割品質檢查未通過（{qc['messages']}），故相關指標不予判讀。")
    elif qc_status == "WARN":
        lines.append(f"分割品質檢查有警示（{qc['messages']}）。")
    if findings:
        lines.append("系統標記之異常發現：" + "、".join(f["label"] for f in findings) + "。")
    label = g(classification, "label", "未分類")
    # 疾病分類是「研究候選，需人工審閱」。分類模組的決策政策對真實資料一律 validated=false，
    # 所以不會有「診斷」，只有第一候選與研究分數（不是機率）。
    cls_decision = g(classification, "decision_status", None)
    top_zh = g(classification, "top_candidate_zh", None)
    if label == "未分類":
        lines.append(CLS_NOT_PRODUCED)
    elif cls_decision in ("review_required", "predicted") and top_zh:
        ranking = g(classification, "candidate_ranking_zh", None) or []
        lines.append(f"疾病分類研究候選：{top_zh}，非診斷。")
        if ranking:
            lines.append(f"候選排序：{' > '.join(ranking)}。")
    else:
        # insufficient_data／out_of_scope 等：label 是 integration._convert_prediction() 的固定中文，不含錯誤訊息
        lines.append(f"疾病分類：{label}。")
    ind = _indication(patient)
    if ind is not None:                       # 有填適應症時寫出來（SCMR V）
        lines.append(f"檢查適應症：{ind}。")
    # 沒填適應症時不寫任何句子
    return "\n".join(lines)


CONCLUSION_REF_SOURCE = "Kawel-Boehm 2020"


def _conclusion_sex(patient):
    """結論第一行寫出參考範圍依哪個性別。網頁上性別必填；命令列沒填時照 _sex_key() 的實際做法寫明用男性範圍。"""
    s = str(g(patient, "sex", "")).strip()
    if s in ("女", "F", "Female", "female"):
        return "女"
    if s in ("男", "M", "Male", "male"):
        return "男"
    return "未提供（採男性範圍）"


def _conclusion_item(name, r):
    """例如「左心室舒張末期容積 161.1 mL（參考 70–155 mL，偏高）」；百分比不加空格。"""
    unit = r.get("unit") or ""
    sep = "" if unit in ("%", "") else " "
    verdict = str(r.get("mark") or "").replace("↓ ", "").replace("↑ ", "")
    return f"{name} {_fmt(r['value'])}{sep}{unit}（參考 {r['ref']}{sep}{unit}，{verdict}）"


def _indication(patient):
    """檢查適應症（選填，使用者輸入）。去頭尾空白；沒填回 None。"""
    v = g(patient, "indication", None)
    v = str(v).strip() if v is not None else ""
    return v or None


def make_query_summary(rows, classification, patient, findings):
    """
    給模組五（RAG 檢索）的查詢字串。
    不要求大型語言模型下診斷；疾病分類寫成「研究候選（研究分數，非診斷）」。
    「異常發現」清單會包含 LVEF 那一條；沒有就寫「無」。
    沒有研究候選時寫「疾病分類：未產生研究候選」（這時沒有研究分數）。
    有填適應症時，在年齡性別之後加「檢查適應症：X。」。
      **檢查日期（exam_date）不可出現在這裡**（個資最小化）。
    不可評估時頂層給空字串，在 generate_report() 處理。
    """
    age = g(patient, "age", "未知")
    sex = g(patient, "sex", None)
    sex_txt = f"{sex}性" if sex in ("男", "女") else "性別未提供"
    ef = _row(rows, "lvef")
    if ef is None or ef.get("value") is None:
        ef_txt = "無法計算"
    elif ef.get("qc_blocked"):
        ef_txt = f"{_fmt(ef['value'])}%，品質檢查未通過、不判讀"
    else:
        ef_txt = f"{_fmt(ef['value'])}%"
    ft = "、".join(f["label"] for f in findings) if findings else "無"
    top_zh = g(classification, "top_candidate_zh", None)
    cls_txt = (f"疾病分類研究候選：{top_zh}（研究分數，非診斷）。" if top_zh
               else "疾病分類：未產生研究候選。")
    ind = _indication(patient)
    ind_txt = f"檢查適應症：{ind}。" if ind else ""
    return (f"{age} 歲{sex_txt}。{ind_txt}研究用原型系統量測：LVEF {ef_txt}（異常發現：{ft}）。"
            f"{cls_txt}"
            f"請依 ESC／AHA 指引，整理與上述量測相關的指引內容及建議的後續檢查方向，供醫師參考；不作診斷。")


# ---- 給模組五的輸入 ----
MODULE5_INPUT_SCHEMA = "1"
MODULE5_NOT_DIAGNOSIS = "研究候選，非診斷；分數為研究分數（非機率）"
# 與 case.json（schema 2.0）的欄位對照。
CASE_JSON_MAP = {
    "clinical_metrics": "module5_input.metrics（全部指標）；module5_input.findings 只含偏高／偏低的指標；"
                        "完整列在 report.json 頂層 metric_rows",
    "aha17": "module5_input.regional",
    "disease_candidates": "module5_input.research_candidate",
    "qc": "report.json 頂層 module3_qc；module5_input.assessable／not_assessable_reasons／blocked_keys",
    "patient": "module5_input.patient（case.json 沒有年齡與性別，這是本欄位多出來的部分）",
    "note": "對照 case.json schema 2.0；模組五的輸入來源確認後調整。"
            "壁厚用節段平均值；HCM 看最大值（module5_input.regional 兩者都有，最大值不套門檻）。",
}
# 壁厚的量法說明與最大值的限制：
# ESC 2023 的 HCM 標準是臨床影像「任一節段 ≥15 mm」；我們的最大值是 Laplace 流線取樣點的最大值，
# training GT 試算 MINF 也有 7/20 例 ≥15 mm，所以只能當數值，不可以套 15 mm 門檻。
THICKNESS_BASIS = ("節段壁厚為節段平均值（Laplace 流線，切片加權）；最大值為節段內取樣點最大值；"
                   "增厚率以平均壁厚計算（ES 平均壁厚 − ED 平均壁厚）÷ ED 平均壁厚 × 100。")
MAX_THICKNESS_LIMITATION = ("最大壁厚為 Laplace 流線取樣點的最大值，與 ESC 2023 HCM 診斷標準（任一節段 ≥15 mm）的量法不同，"
                            "可比性未驗證；模組五不得據此套用 15 mm 門檻或推論肥厚型心肌病變。")


def build_module5_input(patient, m, rows, qc3, regional, cls_payload, findings, query, conclusion=None):
    """
    回傳 report.json 的 module5_input。只整理既有的計算結果，不新增任何判讀。
    assessable＝否 的條件：
      - 沒有分割遮罩（qc3["no_mask"]）；或
      - qc3["regional_blocked"]：左心室或心肌的 FAIL（QC_FAIL_REGIONAL，含 ED／ES 對調）或不認得的 FAIL 代碼。
    只擋右心室的 FAIL（RV_ESV_GE_EDV、RV_EMPTY）仍可評估：右心室的鍵放進 blocked_keys，limitations 寫明模組五不得引用。
    年齡已在 app.py 驗證與 generate_report 開頭擋掉，這裡不再判斷。
    """
    reasons = []
    if qc3 and qc3.get("no_mask"):
        reasons.append("沒有分割遮罩，無法計算指標")
    elif qc3 and qc3.get("regional_blocked"):
        # 這兩段文字會照抄到審閱頁（模組五 skipped 的說明）與給 LLM 的提示詞（blocked_reasons），不寫模組名稱。
        # ED／ES 幾何不同時全部指標都不可信，原因寫清楚
        scope = "所有指標都不可信" if qc3.get("geometry_mismatch") else "左心室或心肌的數值不可信"
        reasons.append(f"分割品質檢查未通過，{scope}（{qc3.get('messages')}）")
    assessable = not reasons

    # 被 QC 擋下或無法計算的指標（rows 只收有數值的指標，所以「無法計算」要對照完整的指標清單）
    blocked = {}
    for k in (qc3 or {}).get("blocked_keys") or []:
        blocked[k] = "分割品質檢查未通過，不判讀"
    for k in LV_KEYS + RV_KEYS:
        if k in DERIVED_KEYS and not SHOW_DERIVED_METRICS:
            continue
        if _num(m.get(k)) is None and k not in blocked:
            blocked[k] = "無法計算"

    sex = _sex_key(patient)
    def _metric_item(r):
        spec = REFERENCE_RANGES.get(r["key"], {})
        lo_hi = spec.get(sex) or (None, None)
        return {"key": r["key"], "label": r["label"], "value": r["value"], "unit": r["unit"],
                "ref_low": lo_hi[0], "ref_high": lo_hi[1], "status": r["status"], "mark": r["mark"],
                "ref_sex": sex, "source": r.get("src")}

    fnd = [_metric_item(r) for r in rows if r.get("status") in ("high", "low") and not r.get("qc_blocked")]
    # 全部指標（含正常值）交給模組五，LLM 才能寫「LVEF 60%，在參考範圍內」。
    # 排除 QC 擋下（qc_blocked）與已列在 blocked_keys 的指標——那些只在 blocked_keys／blocked_reasons 出現，不得引用。
    mets = [_metric_item(r) for r in rows if not r.get("qc_blocked") and r["key"] not in blocked]

    reg_out = None
    if regional:
        reg_out = {
            "thickness_verdict_enabled": regional.get("thickness_verdict_enabled"),
            "thickness_unit": regional.get("thickness_unit"),
            "segmentation_source": regional.get("segmentation_source"),
            "qc_blocked": regional.get("qc_blocked"),
            # 量法說明、全心摘要（平均值與最大值）、每節段最大值
            "thickness_basis": THICKNESS_BASIS,
            "summary": {k: _num((regional.get("summary") or {}).get(k))
                        for k in ("wall_thickness_ed_mean_mm", "wall_thickness_ed_max_mm",
                                  "wall_thickness_es_mean_mm", "wall_thickening_pct_mean")},
            "segments": [{"segment_id": s["segment_id"], "segment_name_zh": s["segment_name_zh"],
                          "status": s["status"], "thickness_ed_mean_mm": s["thickness_ed_mean_mm"],
                          "thickness_ed_max_mm": s.get("thickness_ed_max_mm"),
                          "wall_thickening_pct": s["wall_thickening_pct"], "thickness_ref": s["thickness_ref"],
                          "thickness_status": s["thickness_status"]} for s in regional.get("rows", [])],
        }

    cp = cls_payload or {}
    research = {k: cp.get(k) for k in ("label", "decision_status", "top_candidate", "top_candidate_zh",
                                       "candidate_ranking", "candidate_ranking_zh", "research_scores",
                                       "score_semantics")}
    # module5_input 不含人名。
    # - original_model：值與頂層 classification.original_model 相同。
    # - model_source：和「二、檢查方法」相同的中性說明（_cls_method_row）；沒有研究候選時為 None。
    #   完整來源只留在 report.json 頂層 classification.source／model，不交給模組五。
    research["original_model"] = cp.get("original_model")
    cls_row = _cls_method_row(cp)
    research["model_source"] = cls_row[1] if cls_row else None
    research["note"] = MODULE5_NOT_DIAGNOSIS

    limitations = [
        "研究用原型系統，非醫療器材，不得用於臨床診斷或治療決策。",
        "ACDC 資料集未提供年齡與性別；年齡與性別由使用者輸入，系統無法驗證。",
        "僅適用 18 歲以上成人（參考範圍為成人資料，Kawel-Boehm 2020）。",
        "乳頭肌依 ACDC 慣例計入左心室腔（血池）。",
        "疾病分類為" + MODULE5_NOT_DIAGNOSIS + "。",
        # blocked_keys 也含「無法計算」的鍵（blocked_reasons 逐鍵寫原因），所以一併寫出。
        "blocked_keys 內的指標未通過品質檢查或無法計算（原因見 blocked_reasons），模組五不得引用或解讀。",
        "適應症、病史、血壓、心率為使用者輸入的背景資料，模組五不得據此推論診斷，也不得用來改變量測值的判定。",
        MAX_THICKNESS_LIMITATION,
    ]
    if not SHOW_THICKNESS_VERDICT:
        limitations.insert(3, "節段壁厚未作高於／低於判定（量法可比性未驗證）。")

    h = patient.get("height_cm") or patient.get("height")
    w = patient.get("weight_kg") or patient.get("weight")
    return {
        "schema_version": MODULE5_INPUT_SCHEMA,
        "assessable": assessable,
        "not_assessable_reasons": reasons,
        "blocked_keys": sorted(blocked),
        "blocked_reasons": blocked,
        # indication、history、bp、hr 是使用者輸入的背景資料（見 limitations）。
        # **檢查日期 exam_date 不可放進 module5_input 的任何欄位**（資料最小化）。exam_date 只寫進報告「一、檢查資訊」與 patient.json。
        # 姓名 name、出生日期 birthdate 也**不可加進這裡**（年齡已由出生日期算好）。
        "patient": {"age": g(patient, "age", None), "sex": g(patient, "sex", None),
                    "height_cm": _num(h), "weight_kg": _num(w), "bsa": m.get("bsa"),
                    "indication": _indication(patient), "history": g(patient, "history", None),
                    "bp": g(patient, "bp", None), "hr": _num(g(patient, "hr", None))},
        "findings": fnd,
        "metrics": mets,
        # 系統結論（＝報告 4.2、report.json 的 conclusion，多行文字；只含適應症、不含檢查日期）
        # 與 FINDING_RULES 觸發的異常發現（＝頂層 abnormal_findings 的 code 與 label）。不可評估時照常提供。
        "system_conclusion": conclusion,
        "abnormal_findings": [{"code": f.get("code"), "label": f.get("label")} for f in (findings or [])],
        "regional": reg_out,
        "research_candidate": research,
        "limitations": limitations,
        "retrieval_query": query if assessable else "",
        "case_json_map": CASE_JSON_MAP,
    }


# 資料來源。app.py 依「是否使用內建／隨機示範影像」在後端寫入 patient["data_source"]：
# "acdc_demo"＝ACDC 示範影像（可以寫 ACDC、醫師標註）；其他或沒有（上傳、命令列模式）一律當成 "upload"（不宣稱來源）。
# 這個值只給模組四決定措辭，不放進 module5_input、不寫進 patient.json。
GT_TEXT_ACDC = "ACDC 醫師標註遮罩（Ground Truth）"
GT_TEXT_UPLOAD = "使用者上傳之標註遮罩（檔名標示為 GT，來源未驗證）"


def _is_acdc_demo(patient):
    return isinstance(patient, dict) and patient.get("data_source") == "acdc_demo"


def _gt_text(patient):
    return GT_TEXT_ACDC if _is_acdc_demo(patient) else GT_TEXT_UPLOAD


def _seg_code(seg_source):
    """模組三 _meta.segmentation_source（文字）→ none／gt／pred／None。判斷規則與 _exam_method 相同。"""
    s = str(seg_source or "")
    if "無遮罩" in s:
        return "none"
    if "GT" in s:
        return "gt"
    if "預測" in s or "pred" in s.lower():
        return "pred"
    return None


def _display_provenance(metrics, patient, regional):
    """
    報告最上方黃框只在特殊情況顯示對應的句子（report.json 的 data_provenance.notes 保留完整內容）：
      (a) 全域指標或區域壁厚用的是 GT 遮罩；(b) 有示範輸入值；(c) 全域與區域的遮罩來源不同。
    「全域指標：…」「參考範圍：…」兩句不顯示（與「二、檢查方法」重複）。
    """
    meta = metrics.get("_meta", {}) or {}
    g_code = _seg_code(meta.get("segmentation_source"))
    r_code = (regional or {}).get("segmentation_source")
    out = []
    parts = []
    if g_code == "gt":
        parts.append("全域指標")
    if regional and regional.get("is_ground_truth"):
        parts.append("區域壁厚（17 節段）")
    if parts:
        out.append(f"{'與'.join(parts)}以{_gt_text(patient)}計算，非本系統模型預測，僅供流程展示。")
    if _demo_fields(patient):
        out.append("病患生理資料（身高、體重、BSA、心率等）為示範輸入值，並非影像病患之真實資料；"
                   "依賴其計算之 indexed 值、CO、CI 僅供流程展示。")
    names = {"gt": "標註遮罩（GT）", "pred": "U-Net 預測遮罩"}
    if g_code in names and r_code in names and g_code != r_code:
        out.append(f"全域指標與區域壁厚的遮罩來源不同（全域：{names[g_code]}；區域：{names[r_code]}）。")
    return out


def _reg_src_display(reg, patient):
    """報告上顯示的區域壁厚遮罩來源。GT 時依資料來源措辭，不宣稱沒有證據的事。"""
    if reg.get("is_ground_truth"):
        return _gt_text(patient)
    return reg.get("segmentation_source_text") or "未標示"


def _seg_location_note(qc):
    """
    3.3 的節段定位提醒（白話，不列信心數值與 WARN 等英文狀態）。
    case_status 為 PASS 或沒有資料時回傳空字串（不顯示）。
    """
    qc = qc or {}
    if qc.get("case_status") in ("PASS", None):
        return ""
    # 一句一行、不用分號，最後一行說明全域指標不受影響（和審閱頁相同）
    txt = regional_qc_text(qc) or "節段定位有提醒（明細未記錄）。"
    return txt + "\n" + REGIONAL_QC_GLOBAL_OK


# 模組五失敗的原因可能是程式錯誤訊息（英文錯誤名稱、電腦路徑），
# 報告的讀者是醫師，看不懂這些 → 整句換成固定句。原始訊息留在 module5_output.json 與 pipeline.json。
# 判斷「技術訊息」的條件：英文錯誤名稱（…Error／…Exception／Traceback）、磁碟或檔案路徑、插座的格式錯誤與寫檔失敗。
_TECH_NOTE_RE = re.compile(r"[A-Za-z]\w*(Error|Exception)\b|Traceback|[A-Za-z]:[\\/]|/[\w.\-]+/[\w.\-]+|不合規格|寫入失敗")
M5_FAILED_PLAIN = "系統處理時發生問題；如持續發生請洽系統管理人員。"


def _plain_m5_note(note):
    note = str(note or "").strip()
    if not note:
        return "原因未記錄"
    return M5_FAILED_PLAIN if _TECH_NOTE_RE.search(note) else note


def _qc_banner_text(qc):
    """
    報告上方的分割品質檢查框（不出現「模組三」「QC」「FAIL／WARN」字樣）。
    通過或沒有 QC 資料時回傳空字串（通過改寫在「二、檢查方法」）。report.json 的 module3_qc 不改。
    """
    if not qc:
        return ""
    st = qc.get("status")
    if st == "FAIL":
        return f"⚠ 分割品質檢查未通過：{qc.get('messages')}。受影響的指標不予判讀，也不列入異常發現。"
    if st == "WARN":
        return f"⚠ 分割品質檢查有警示：{qc.get('messages')}。請複核分割結果。"
    if st == "NOT_RUN":
        return f"⚠ {qc.get('text')}"
    return ""


def data_provenance(metrics, patient, regional):
    meta = metrics.get("_meta", {}) or {}
    demo = sorted(_demo_fields(patient))
    notes = [
        f"全域指標（容積、EF、心肌質量）：{meta.get('segmentation_source', '未標示')}。",
    ]
    if regional:
        notes.append(f"區域壁厚（17 節段）：{regional['segmentation_source_text']}"
                     + ("——非本系統模型預測，僅供流程展示。" if regional["is_ground_truth"] else "。"))
    if demo:
        notes.append("病患生理資料（身高、體重、BSA、心率等）為示範輸入值，並非影像病患之真實資料；"
                     "依賴其計算之 indexed 值、CO、CI 僅供流程展示。")
    notes.append(f"參考範圍：Kawel-Boehm et al. 2020（乳頭肌計入{'血池' if PAPILLARY_CONVENTION == 'blood_pool' else '心肌'}）"
                 + "。")   # 乳頭肌慣例是否確認見 PAPILLARY_CONFIRMED（不顯示在報告上）
    return {"demo_fields": demo, "notes": notes,
            "display_notes": _display_provenance(metrics, patient, regional),   # 報告上顯示的句子
            "global_source": meta.get("segmentation_source"),
            "regional_source": regional["segmentation_source"] if regional else None,
            "papillary_convention": PAPILLARY_CONVENTION, "papillary_confirmed": PAPILLARY_CONFIRMED}


# ==============================================================================
# §9  共用：報告內容整理（Markdown 與 HTML 共用同一份內容）
# ==============================================================================

def _exam_info(patient, bsa):
    demo = _demo_fields(patient)
    tag = lambda f: "（示範值）" if f in demo else ""
    h = patient.get("height_cm") or patient.get("height")
    w = patient.get("weight_kg") or patient.get("weight")
    # 沒填的一律顯示「未提供」，不出現「N/A bpm / N/A mmHg」；有值時帶單位
    NA = "未提供"
    hr, bp = g(patient, "hr", None), g(patient, "bp", None)
    hr_txt = f"{hr} bpm{tag('hr')}" if hr is not None else NA
    bp_txt = f"{bp} mmHg" if bp is not None else NA
    age, sex = g(patient, "age", None), g(patient, "sex", None)
    # 姓名、出生日期只出現在報告「一、檢查資訊」（命令列模式或舊資料沒有時寫「未提供」）；
    # 不放進 module5_input、查詢字串、結論（身分資料不進大型語言模型）。網頁送出的病例，年齡由 app.py 依出生日期算出。
    birthdate = g(patient, "birthdate", None)
    age_txt = (f"{age} 歲（依出生日期計算）" if birthdate is not None else f"{age} 歲") if age is not None else NA
    return [
        ("病歷號", g(patient, "id", NA)),
        ("姓名", g(patient, "name", NA)),
        ("出生日期", birthdate if birthdate is not None else NA),
        ("年齡 / 性別", f"{age_txt} / {sex if sex is not None else NA}"),
        ("身高 / 體重", f"{f'{_fmt(_num(h))} cm' if _num(h) is not None else NA} / "
                        f"{f'{_fmt(_num(w))} kg' if _num(w) is not None else NA}{tag('height_cm')}"),
        ("體表面積 BSA", f"{_fmt(bsa)} m²（Mosteller）{tag('bsa_m2')}" if bsa is not None else NA),
        ("心率 / 血壓", f"{hr_txt} / {bp_txt}"),
        ("既往病史", g(patient, "history", NA)),
        ("檢查日期", g(patient, "exam_date", "未提供")),
        ("檢查適應症", g(patient, "indication", "未提供")),
        ("與先前檢查比較", "無先前檢查資料"),
    ]


# 「二、檢查方法」的疾病分類模型說明，用固定的中性文字（報告上不出現程式檔名、雜湊值）。
# 「隨機森林」對應目前接進前端的模型（model_config.json）。換成其他類型的模型時要跟著改。
# 完整來源（classification._meta.source、classification.model 的 SHA256 等）留在 report.json，供論文與比對使用。
CLS_MODEL_METHOD = "研究用隨機森林模型（以 ACDC 訓練資料之人工標註特徵訓練；未經外部驗證）"
CLS_MODEL_PRED_NOTE = "本例套用於自動分割結果，與訓練資料來源不同"


def _cls_method_row(classification):
    """有研究候選時回傳 ("疾病分類模型", 說明)；分類失敗、未執行或沒有候選時回傳 None。"""
    if not isinstance(classification, dict) or not g(classification, "top_candidate_zh", None):
        return None
    text = CLS_MODEL_METHOD
    if g(classification, "mask_source", None) == "pred":
        text += "；" + CLS_MODEL_PRED_NOTE
    return ("疾病分類模型", text)


def _exam_method(seg_source=None, classification=None, patient=None, qc=None):
    # 只寫「用了什麼」（SCMR Table 1：Listing of sequences used）。分析方法依實際遮罩來源，不寫沒發生的事
    # classification 不傳時只列影像、分析方法與參考範圍三列
    # patient.data_source＝"acdc_demo" 才寫 ACDC 與「醫師標註」；上傳或沒有標示時不宣稱來源
    # 分割品質檢查通過時加一列「分割品質檢查：通過」
    demo = _is_acdc_demo(patient)
    code = _seg_code(seg_source)
    if code == "none":
        method = "本次沒有分割遮罩，未計算臨床指標"
    elif code == "gt":
        method = ("醫師標註遮罩（ACDC Ground Truth）→ 臨床指標計算（本次未使用 U-Net 自動分割）" if demo
                  else "使用者上傳之標註遮罩（檔名標示為 GT，來源未驗證）→ 臨床指標計算")
    elif code == "pred":
        method = "深度學習（U-Net）自動分割 → 臨床指標計算"
    else:
        method = "分割遮罩 → 臨床指標計算（遮罩來源未標示）"
    seq = ("Cine SSFP 短軸電影序列（ACDC 公開資料集，Bernard et al., 2018；1.5T / 3.0T）" if demo
           else "短軸 cine MRI（使用者上傳；序列與掃描參數未提供）")
    rows = [
        ("使用序列", seq),
        ("分析方法", method),
        ("參考值來源", f"Kawel-Boehm et al., J Cardiovasc Magn Reson 2020;22:87（成人 SSFP；乳頭肌計入"
                       f"{'血池' if PAPILLARY_CONVENTION == 'blood_pool' else '心肌'}"
                       "）"),
    ]
    if (qc or {}).get("status") == "PASS":
        rows.append(("分割品質檢查", "通過"))
    cls_row = _cls_method_row(classification)
    if cls_row:
        rows.append(cls_row)
    return rows


# ==============================================================================
# §10  Markdown 報告
# ==============================================================================

def build_markdown(ctx):
    L = []
    add = L.append
    add("# 心臟 MRI 初步建議報告")
    add("")
    add(f"報告產生時間：{ctx['generated_at']}　｜　{REPORT_VERSION}（依 SCMR 2022 報告指引架構）" if SHOW_META_LINE
        else f"報告產生時間：{ctx['generated_at']}")
    add("")
    for n in ctx["provenance"]["display_notes"]:    # 只顯示特殊情況的句子
        add(f"> ⚠ {n}")
    qbox = _qc_banner_text(ctx.get("qc"))          # 通過時不顯示（寫在「二、檢查方法」）
    if qbox:
        add(f"> {qbox}")
    add("")

    add("## 一、檢查資訊")
    add("")
    for k, v in ctx["exam_info"]:
        add(f"- {k}：{v}")
    add("")

    add("## 二、檢查方法")
    add("")
    for k, v in ctx["exam_method"]:
        add(f"- {k}：{v}")
    add("")

    add("## 三、影像發現")
    add("")
    add("### 3.1 左心室結構與功能")
    add("")
    qc = ctx.get("qc")
    if not any(r["section"] == "LV" for r in ctx["rows"]):
        add("無法計算：沒有分割遮罩，未產生任何指標。" if (qc and qc["no_mask"]) else "未評估：沒有可用的左心室指標。")
    else:
        add("| 指標 | 數值 | 單位 | 參考範圍 | 判定 |")
        add("|------|------|------|---------|------|")
        for r in ctx["rows"]:
            if r["section"] != "LV":
                continue
            note = f"（{r['note']}）" if r["note"] else ""
            add(f"| {r['label']} | {_fmt(r['value'])} | {r['unit']} | {r['ref']} | {r['mark']}{note} |")
    add("")
    if any(r["section"] == "LV" for r in ctx["rows"]):   # 一句一行；沒有表格時不列
        for t in _table_note_lines(ctx, "LV"):
            add(f"> {t}")
            add("")

    add("### 3.2 右心室結構與功能")
    add("")
    rv_rows = [r for r in ctx["rows"] if r["section"] == "RV"]
    if rv_rows:
        add("| 指標 | 數值 | 單位 | 參考範圍 | 判定 |")
        add("|------|------|------|---------|------|")
        for r in rv_rows:
            add(f"| {r['label']} | {_fmt(r['value'])} | {r['unit']} | {r['ref']} | {r['mark']} |")
        add("")
        notes_rv = _table_note_lines(ctx, "RV")              # 和 3.1 相同的三行＋缺值原因
        for i, t in enumerate(notes_rv):
            add(f"> {t}")
            if i < len(notes_rv) - 1:
                add("")
    elif ctx.get("qc") and ctx["qc"]["no_mask"]:
        add("無法計算：沒有分割遮罩，未產生任何指標。")
    else:
        add("未評估：本次沒有取得右心室容積（遮罩中沒有右心室），故 RVEDV / RVESV / RVEF 及其指數化值、室間隔曲度均未評估。")
    add("")

    add("### 3.3 區域分析（AHA 17 節段）")
    add("")
    reg = ctx["regional"]
    if reg:
        qc = reg["qc"]
        show_verdict = reg.get("thickness_verdict_enabled", True)
        add(f"- 壁厚來源：{_reg_src_display(reg, ctx.get('patient'))}")
        if reg.get("qc_blocked"):
            add(f"- ⚠ 分割品質檢查未通過（{reg.get('qc_block_text')}）：本節只列數值，不判讀，也不列入異常發現。")
        if not reg.get("thickness_unit_ok"):  # 舊版計算
            add("- ⚠ 這份區域資料沒有標示壁厚單位（舊版計算，數值可能是體素單位而不是 mm）：壁厚只列數值，不判讀。")
        loc = _seg_location_note(qc)          # 白話，不列信心數值與 WARN 等英文狀態
        for t in (loc.split("\n") if loc else []):   # 一句一行，每句一個項目
            add(f"- {t}")
        # 壁厚分類、壁運動用詞不列在報告；report.json 保留欄位
        add(f"- 最大舒張末期壁厚：{_fmt(reg['summary'].get('wall_thickness_ed_max_mm'))} mm")
        add("")
        if show_verdict:
            add("| # | 節段 | ED 壁厚 (mm) | 參考 (mm) | 判定 | ES 壁厚 (mm) | 增厚率 (%) |")
            add("|---|------|------|------|------|------|------|")
        else:
            add("| # | 節段 | ED 壁厚 (mm) | 參考 (mm) | ES 壁厚 (mm) | 增厚率 (%) |")
            add("|---|------|------|------|------|------|")
        for s in reg["rows"]:
            verdict = f" {s['thickness_mark']} |" if show_verdict else ""
            add(f"| {s['segment_id']} | {s['segment_name_zh']} | {_fmt(s['thickness_ed_mean_mm'], 1)} | {s['thickness_ref']} |"
                f"{verdict} {_fmt(s['thickness_es_mean_mm'], 1)} | {_fmt(s['wall_thickening_pct'], 1)} |")
        add("")
        if not show_verdict:
            add(f"> {THICKNESS_VERDICT_OFF_NOTE}")
        add("> 節段壁厚參考範圍：Kawel-Boehm 2020 Table 26。")
    elif ctx.get("qc") and ctx["qc"]["no_mask"]:
        add("無法計算：沒有分割遮罩。")
    elif ctx.get("regional_note"):            # 即時計算失敗，不使用預存資料
        add(REGIONAL_NA_TEXT)                 # 原因可能是程式錯誤訊息，報告只寫固定句
    else:
        add("未評估：無區域分析資料。")
    add("")

    if SHOW_NOT_ASSESSED:
        add("### 3.4 未評估項目聲明")
        add("")
        for sec, item, text in ctx["not_assessed"]:
            add(f"- **{item}**（SCMR {sec}）：{text}")
        add("")

    add("## 四、結論")
    add("")
    # 模組五有產生內容（done）時分成 4.1 LLM 草稿＋4.2 系統自動摘要；
    # failed 時結論後加一行原因；skipped 或沒有傳入時只有系統自動摘要。LLM 文字放在引用區塊裡。
    m5o = ctx.get("module5_output") or {}
    if m5o.get("status") == "done":
        add("### 4.1 結論與建議（大型語言模型草稿）")
        add("")
        add(f"> **{M5_DISCLAIMER}**")
        add(">")
        for line in (str(m5o.get("text") or "").splitlines() or [""]):
            add(f"> {line}")
        add("")
        cites = _m5_citations(m5o)
        if cites:
            add("引用：")
            for c in cites:
                add(f"- {c}")
            add("")
        add(f"模型：{m5o.get('model') or '未標示'}")
        add("")
        add("### 4.2 系統自動摘要")
        add("")
        add(_md_paragraphs(ctx["conclusion"]))
    else:
        add(_md_paragraphs(ctx["conclusion"]))   # 每行一段，Markdown 才不會把換行合併
        if m5o.get("status") == "failed":
            add("")
            add(f"診斷建議（模組五）未產生：{_plain_m5_note(m5o.get('note'))}")
    add("")

    add("## 五、免責與簽核")
    add("")
    add(f"- 報告狀態：**初步報告（未經判讀醫師簽署）**")
    add(f"- {DISCLAIMER}")
    add("- 判讀醫師：＿＿＿＿＿＿＿＿　　簽署日期：＿＿＿＿＿＿＿＿")
    add("")
    return "\n".join(L)


# ==============================================================================
# §11  HTML 報告
# ==============================================================================

STATUS_CLASS = {"normal": "ok", "high": "bad", "low": "bad", "na": "na"}


def build_html(ctx):
    e = lambda x: _html.escape(str(x if x is not None else "—"))

    def metric_table(section):
        trs = []
        for r in ctx["rows"]:
            if r["section"] != section:
                continue
            # note 逐項決定樣式——「…為示範值」用示範值的顏色（.demo），
            # 其他說明（例如「心率為使用者輸入」）用一般說明的樣式（.rownote），不要看起來像示範值。
            note = "".join(f'<span class="{"demo" if t.endswith("為示範值") else "rownote"}">{e(t)}</span>'
                           for t in str(r["note"] or "").split("；") if t.strip())
            trs.append(f'<tr><td>{e(r["label"])}</td><td class="num"><b>{e(_fmt(r["value"]))}</b></td>'
                       f'<td class="unit">{e(r["unit"])}</td><td class="num ref">{e(r["ref"])}</td>'
                       f'<td><span class="pill {STATUS_CLASS[r["status"]]}">{e(r["mark"])}</span>{note}</td></tr>')
        return trs

    lv = metric_table("LV")
    rv = metric_table("RV")
    m3qc = ctx.get("qc")                       # 模組三全域 QC
    no_mask = bool(m3qc and m3qc["no_mask"])
    # 「分割品質檢查」的白話框；通過時不顯示（寫在「二、檢查方法」）
    qbox = _qc_banner_text(m3qc)
    qc_block = f'<div class="warn">{e(qbox)}</div>' if qbox else ""
    if lv:
        lv_html = ('<table><thead><tr><th>指標</th><th class="num">數值</th><th>單位</th>'
                   '<th class="num">參考範圍</th><th>判定</th></tr></thead><tbody>' + "".join(lv) + "</tbody></table>")
    else:
        lv_html = ('<div class="na-box"><b>無法計算</b>：沒有分割遮罩，未產生任何指標。</div>' if no_mask
                   else '<div class="na-box"><b>未評估</b>：沒有可用的左心室指標。</div>')
    # 四、結論。LLM 的文字與引用一律視為不可信內容，全部經過 e() 跳脫（不能插入 HTML 或指令碼）。
    m5o = ctx.get("module5_output") or {}
    # 結論是多行文字，用 pre-wrap 保留換行（內容仍經過 e() 跳脫）
    base_concl = f'<div class="concl" style="white-space:pre-wrap">{e(ctx["conclusion"])}</div>'
    if m5o.get("status") == "done":
        cites = _m5_citations(m5o)
        cite_html = ("<p class=\"hint\">引用：</p><ul class=\"na\">" + "".join(f"<li>{e(c)}</li>" for c in cites) + "</ul>") if cites else ""
        concl_html = (f'<h3>4.1 結論與建議（大型語言模型草稿）</h3>'
                      f'<div class="warn"><b>{e(M5_DISCLAIMER)}</b></div>'
                      f'<div class="concl" style="white-space:pre-wrap">{e(m5o.get("text") or "")}</div>'
                      f'{cite_html}<p class="hint">模型：{e(m5o.get("model") or "未標示")}</p>'
                      f'<h3>4.2 系統自動摘要</h3>{base_concl}')
    elif m5o.get("status") == "failed":
        concl_html = base_concl + f'<p class="hint">診斷建議（模組五）未產生：{e(_plain_m5_note(m5o.get("note")))}</p>'
    else:
        concl_html = base_concl
    # 3.1、3.2 表格下說明異常發現的判定依據
    # 表格下說明一句一行（參考範圍、箭頭意思、判定依據，最後是缺值原因）
    basis_lv = "".join(f'<p class="hint">{e(t)}</p>' for t in _table_note_lines(ctx, "LV")) if lv else ""
    basis_rv = "".join(f'<p class="hint">{e(t)}</p>' for t in _table_note_lines(ctx, "RV")) if rv else ""
    if rv:
        rv_html = ('<table><thead><tr><th>指標</th><th class="num">數值</th><th>單位</th>'
                   '<th class="num">參考範圍</th><th>判定</th></tr></thead><tbody>' + "".join(rv) + "</tbody></table>")
    elif no_mask:
        rv_html = '<div class="na-box"><b>無法計算</b>：沒有分割遮罩，未產生任何指標。</div>'
    else:
        rv_html = ('<div class="na-box"><b>未評估</b>：本次沒有取得右心室容積（遮罩中沒有右心室），故 RVEDV / RVESV / RVEF '
                   '及其指數化值、室間隔曲度均未評估。</div>')

    reg = ctx["regional"]
    if reg:
        qc = reg["qc"]
        # GT 的措辭依資料來源（上傳不宣稱「醫師標註」）
        warn_gt = (f'<div class="warn">⚠ 區域壁厚來自<b>{e(_gt_text(ctx.get("patient")))}</b>，非本系統模型預測，僅供流程展示。</div>'
                   if reg["is_ground_truth"] else "")
        warn_m3qc = (f'<div class="warn">⚠ 分割品質檢查<b>未通過</b>（{e(reg.get("qc_block_text"))}）：'
                     '本節只列數值，不判讀，也不列入異常發現。</div>' if reg.get("qc_blocked") else "")
        warn_unit = ('<div class="warn">⚠ 這份區域資料沒有標示壁厚單位（舊版計算，數值可能是體素單位而不是 mm）：'
                     '壁厚只列數值，不判讀。</div>' if not reg.get("thickness_unit_ok") else "")
        # 節段定位提醒用白話；不列壁厚分類、壁運動欄、英文程式名稱；判定關閉時不顯示判定欄
        show_verdict = reg.get("thickness_verdict_enabled", True)
        loc = _seg_location_note(qc)
        loc_html = (f'<div class="warn">{"<br>".join(e(t) for t in loc.split(chr(10)))}</div>'
                    if loc else "")                                   # 一句一行
        seg_trs = []
        for s in reg["rows"]:
            verdict_td = (f'<td><span class="pill {STATUS_CLASS[s["thickness_status"]]}">{e(s["thickness_mark"])}</span></td>'
                          if show_verdict else "")
            seg_trs.append(
                f'<tr><td class="num">{e(s["segment_id"])}</td><td>{e(s["segment_name_zh"])}</td>'
                f'<td class="num">{e(_fmt(s["thickness_ed_mean_mm"], 1))}</td><td class="num ref">{e(s["thickness_ref"])}</td>'
                f'{verdict_td}'
                f'<td class="num">{e(_fmt(s["thickness_es_mean_mm"], 1))}</td>'
                f'<td class="num">{e(_fmt(s["wall_thickening_pct"], 1))}</td></tr>')
        verdict_th = "<th>判定</th>" if show_verdict else ""
        # 「#」窄欄、「節段」緊接在後靠左、四個數字欄固定寬度
        seg_cols = ('<colgroup><col style="width:36px"><col><col style="width:88px"><col style="width:88px">'
                    + ('<col>' if show_verdict else '') + '<col style="width:88px"><col style="width:88px"></colgroup>')
        reg_html = f"""
      {warn_gt}
      {warn_m3qc}
      {warn_unit}
      {loc_html}
      <p class="kv1">最大舒張末期壁厚 <b>{e(_fmt(reg['summary'].get('wall_thickness_ed_max_mm')))} mm</b></p>
      <table class="seg">{seg_cols}<thead><tr><th class="num">#</th><th>節段</th><th class="num">ED 壁厚<br>(mm)</th>
        <th class="num">參考<br>(mm)</th>{verdict_th}<th class="num">ES 壁厚<br>(mm)</th><th class="num">增厚率<br>(%)</th>
        </tr></thead><tbody>{''.join(seg_trs)}</tbody></table>
      {('<p class="hint">' + e(THICKNESS_VERDICT_OFF_NOTE) + '</p>') if not show_verdict else ''}
      <p class="hint">節段壁厚參考範圍：Kawel-Boehm 2020 Table 26。</p>"""
    elif no_mask:
        reg_html = '<div class="na-box"><b>無法計算</b>：沒有分割遮罩。</div>'
    elif ctx.get("regional_note"):
        reg_html = f'<div class="na-box">{e(REGIONAL_NA_TEXT)}</div>'
    else:
        reg_html = '<div class="na-box"><b>未評估</b>：無區域分析資料。</div>'

    na_html = "".join(f'<li><b>{e(item)}</b><span class="sec">SCMR {e(sec)}</span><br>{e(text)}</li>'
                      for sec, item, text in ctx["not_assessed"])
    info_html = "".join(f'<div><span class="k">{e(k)}</span>{e(v)}</div>' for k, v in ctx["exam_info"])
    method_html = "".join(f'<div><span class="k">{e(k)}</span>{e(v)}</div>' for k, v in ctx["exam_method"])
    prov_notes = ctx["provenance"]["display_notes"]     # 只顯示特殊情況的句子
    prov_html = "".join(f"<li>{e(n)}</li>" for n in prov_notes)
    cov = ctx["coverage"]
    meta_line = (f'報告產生時間：{e(ctx["generated_at"])}　｜　{REPORT_VERSION}（依 SCMR 2022 報告指引架構）　｜　'
                 f'SCMR 可達欄位覆蓋率 {cov["filled"]}/{cov["total"]}') if SHOW_META_LINE else f'報告產生時間：{e(ctx["generated_at"])}'

    return f"""<!DOCTYPE html>
<html lang="zh-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>心臟 MRI 初步建議報告 - {e(g(ctx['patient'], 'id'))}</title>
<style>
  :root {{ --ink:#1c2430; --mute:#6b7684; --line:#dfe4ea; --bg:#f4f6f8; --card:#fff;
          --ok:#1f7a45; --okbg:#e8f5ec; --bad:#b3261e; --badbg:#fdecea; --amber:#8a5a00; --amberbg:#fff4d6;
          --na:#5b6573; --nabg:#eef1f4; --accent:#1f4e79; }}
  /* 字型和網頁相同：Inter＋Noto Sans TC（webapp/static/fonts/）。
     用相對路徑：報告在 static/cases/<病例>/report.html，../../fonts/ 就是 static/fonts/；
     網頁開啟（/static/cases/<病例>/report.html）與 Edge 直接開檔轉 PDF 都讀得到。
     不寫絕對路徑（會露出電腦路徑）、不把字型塞進 HTML（約 21 MB）。找不到字型時退回微軟正黑體。 */
  @font-face {{ font-family:"Inter"; src:url("../../fonts/Inter-Regular.woff2") format("woff2"); font-weight:400; font-style:normal; }}
  @font-face {{ font-family:"Inter"; src:url("../../fonts/Inter-Medium.woff2") format("woff2"); font-weight:500; font-style:normal; }}
  @font-face {{ font-family:"Inter"; src:url("../../fonts/Inter-SemiBold.woff2") format("woff2"); font-weight:600; font-style:normal; }}
  @font-face {{ font-family:"Noto Sans TC"; src:url("../../fonts/NotoSansTC-Regular.ttf") format("truetype"); font-weight:400; font-style:normal; }}
  @font-face {{ font-family:"Noto Sans TC"; src:url("../../fonts/NotoSansTC-Medium.ttf") format("truetype"); font-weight:500; font-style:normal; }}
  @font-face {{ font-family:"Noto Sans TC"; src:url("../../fonts/NotoSansTC-Bold.ttf") format("truetype"); font-weight:700; font-style:normal; }}
  * {{ box-sizing:border-box; }}
  @page {{ size:A4; margin:12mm 10mm;
          @bottom-center {{ content:"第 " counter(page) " 頁，共 " counter(pages) " 頁"; font-size:10px; color:#6b7785;
                            font-family:"Inter","Noto Sans TC","Microsoft JhengHei",sans-serif; }} }}   /* PDF 每頁頁碼 */
  html, body {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}   /* 列印時保留底色與顏色 */
  body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.65 "Inter","Noto Sans TC","Microsoft JhengHei","PingFang TC","Noto Sans CJK TC",sans-serif; }}
  .page {{ max-width:900px; margin:24px auto; background:var(--card); padding:36px 44px; border-radius:6px;
          box-shadow:0 1px 3px rgba(0,0,0,.08); }}
  header {{ border-bottom:3px solid var(--accent); padding-bottom:12px; margin-bottom:18px; }}
  h1 {{ margin:0; font-size:24px; color:var(--accent); letter-spacing:1px; }}
  .meta {{ color:var(--mute); font-size:12px; margin-top:4px; }}
  h2 {{ font-size:20px; color:var(--accent); border-left:4px solid var(--accent); padding-left:10px; margin:28px 0 10px; }}
  h3 {{ font-size:16px; margin:20px 0 8px; }}
  .prov {{ background:var(--amberbg); color:var(--amber); border:1px solid #f0d58a; border-radius:5px; padding:10px 14px 10px 30px; font-size:12.5px; margin:0 0 6px; }}
  .prov li {{ margin:2px 0; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:6px 24px; }}
  .grid div {{ padding:3px 0; border-bottom:1px dotted var(--line); }}
  .k {{ display:inline-block; min-width:108px; color:var(--mute); }}
  .grid1 div {{ padding:3px 0; border-bottom:1px dotted var(--line); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}   /* Inter 數字對齊 */
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:middle; }}
  th {{ background:#f0f3f6; font-weight:600; font-size:12px; color:#3a4654; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  table.seg {{ width:auto; }}   /* 節段表不撐滿頁寬，欄寬見 colgroup */
  td.ref, td.unit {{ color:var(--mute); }}
  .en {{ display:block; color:var(--mute); font-size:11px; }}
  .pill {{ display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; white-space:nowrap; }}
  .pill.ok {{ color:var(--ok); background:var(--okbg); }}
  .pill.bad {{ color:var(--bad); background:var(--badbg); font-weight:600; }}
  .pill.na {{ color:var(--na); background:var(--nabg); }}
  .pill.pending {{ color:var(--amber); background:var(--amberbg); }}
  .demo {{ margin-left:6px; font-size:11px; color:var(--amber); }}
  .rownote {{ margin-left:6px; font-size:11px; color:var(--mute); }}
  .hint {{ color:var(--mute); font-size:11.5px; margin:6px 0 0; }}
  .warn {{ background:var(--amberbg); color:var(--amber); border-radius:5px; padding:7px 12px; margin:6px 0; font-size:13px; }}
  .info {{ background:var(--nabg); border-radius:5px; padding:7px 12px; margin:6px 0; font-size:13px; }}
  .na-box {{ background:var(--nabg); color:var(--na); border-radius:5px; padding:10px 14px; }}
  .kv1 {{ margin:8px 0; }}
  ul.na {{ padding-left:18px; margin:0; }}
  ul.na li {{ margin:6px 0; }}
  .sec {{ margin-left:8px; font-size:11px; color:var(--mute); }}
  .concl {{ background:#f7f9fb; border:1px solid var(--line); border-radius:5px; padding:12px 16px; }}
  .sign {{ border:1px solid var(--line); border-radius:5px; padding:12px 16px; }}
  .sign .status {{ color:var(--bad); font-weight:600; }}
  .sigline {{ display:flex; gap:40px; margin-top:14px; }}
  .sigline span {{ flex:1; border-bottom:1px solid #9aa5b1; padding-bottom:2px; color:var(--mute); }}
  @media (max-width:640px) {{ .page {{ padding:20px 16px; margin:0; }} .grid {{ grid-template-columns:1fr; }} }}
  @media print {{ body {{ background:#fff; font-size:12.5px; }} .page {{ box-shadow:none; margin:0; max-width:none; padding:0; border-radius:0; }}
                 .prov, .warn, .info, .na-box, .concl, .sign {{ break-inside:avoid; }}
                 h2 {{ break-after:avoid; }} tr {{ break-inside:avoid; }} }}
</style></head>
<body><div class="page">
  <header>
    <h1>心臟 MRI 初步建議報告</h1>
    <div class="meta">{meta_line}</div>
  </header>
  {f'<ul class="prov">{prov_html}</ul>' if prov_notes else ''}
  {qc_block}

  <h2>一、檢查資訊</h2>
  <div class="grid">{info_html}</div>

  <h2>二、檢查方法</h2>
  <div class="grid1">{method_html}</div>

  <h2>三、影像發現</h2>
  <h3>3.1 左心室結構與功能</h3>
  {lv_html}
  {basis_lv}
  <h3>3.2 右心室結構與功能</h3>
  {rv_html}
  {basis_rv}
  <h3>3.3 區域分析（AHA 17 節段）</h3>
  {reg_html}
  {f'<h3>3.4 未評估項目聲明</h3><ul class="na">{na_html}</ul>' if SHOW_NOT_ASSESSED else ''}

  <h2>四、結論</h2>
  {concl_html}

  <h2>五、免責與簽核</h2>
  <div class="sign">
    <div>報告狀態：<span class="status">初步報告（未經判讀醫師簽署）</span></div>
    <div style="margin-top:6px">{e(DISCLAIMER)}</div>
    <div class="sigline"><span>判讀醫師：</span><span>簽署日期：</span></div>
  </div>
</div></body></html>"""


# ==============================================================================
# §12  PDF 產生
#   方案 1（最推薦）：用瀏覽器（Edge / Chrome）無頭模式把 report.html 直接印成 PDF
#          → 顏色、框線、字級與網頁上看到的完全一樣。Windows 內建 Edge，不需安裝任何套件。
#   方案 2：weasyprint（Windows 需額外 GTK，通常裝不起來）
#   方案 3：fpdf2 + 系統中文字型 → 純文字版
# ==============================================================================

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def _find_browser():
    env = os.environ.get("REPORT_PDF_BROWSER")          # 可用環境變數指定瀏覽器路徑
    if env and os.path.exists(env):
        return env
    for p in BROWSER_CANDIDATES:
        if os.path.exists(p):
            return p
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _pdf_via_browser(html_path, pdf_path):
    """用無頭瀏覽器列印 HTML → PDF。回傳 (成功與否, 訊息)。"""
    exe = _find_browser()
    if exe is None:
        return False, "找不到 Edge / Chrome"
    pdf_abs = str(Path(pdf_path).resolve())
    profile = tempfile.mkdtemp(prefix="m4pdf_")        # 獨立設定檔，避免跟已開啟的瀏覽器衝突
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           f"--user-data-dir={profile}", "--no-pdf-header-footer", "--print-to-pdf-no-header",
           f"--print-to-pdf={pdf_abs}", Path(html_path).resolve().as_uri()]
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--no-sandbox")                   # Linux 以 root 執行時 Chromium 必須加這個
    try:
        if os.path.exists(pdf_abs):
            os.remove(pdf_abs)
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as ex:
        return False, f"瀏覽器列印失敗（{ex}）"
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if os.path.exists(pdf_abs) and os.path.getsize(pdf_abs) > 0:
        return True, f"PDF 由瀏覽器列印產生（{os.path.basename(exe)}，版面與 HTML 一致）"
    return False, "瀏覽器未產生 PDF"


CJK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhl.ttc",
    r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\mingliu.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def _find_cjk_font():
    return next((p for p in CJK_FONT_CANDIDATES if os.path.exists(p)), None)


def build_pdf(md_text, html_text, pdf_path, html_path=None):
    if html_path and os.path.exists(html_path):
        ok, msg = _pdf_via_browser(html_path, pdf_path)
        if ok:
            return True, msg
    try:
        from weasyprint import HTML  # type: ignore[import-not-found]
        HTML(string=html_text).write_pdf(pdf_path)
        return True, "PDF 由 weasyprint 產生（版面與 HTML 一致）"
    except Exception:
        pass
    try:
        from fpdf import FPDF, XPos, YPos  # type: ignore[import-untyped]
        font_path = _find_cjk_font()
        if font_path is None:
            raise RuntimeError("找不到系統中文字型")
        class _PagedPDF(FPDF):
            """備用 PDF 每頁頁尾也印「第 N 頁，共 M 頁」（{nb} 在輸出時換成總頁數）。"""
            def footer(self):
                self.set_y(-12)
                self.set_font("cjk", size=8)
                self.cell(0, 6, f"第 {self.page_no()} 頁，共 {{nb}} 頁", align="C")

        pdf = _PagedPDF(format="A4")
        pdf.alias_nb_pages()
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.add_font("cjk", "", font_path)
        pdf.add_page()

        def line(text, size, h):
            pdf.set_font("cjk", size=size)
            pdf.multi_cell(0, h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        for s in md_text.split("\n"):
            s = s.rstrip()
            if s.startswith("# "):
                line(s[2:], 17, 10); pdf.ln(2)
            elif s.startswith("## "):
                pdf.ln(2); line(s[3:], 13, 8)
            elif s.startswith("### "):
                pdf.ln(1); line(s[4:], 11.5, 7)
            elif s.startswith("> "):
                line(s[2:], 8.5, 5)
            elif s.startswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if set("".join(cells)) <= set("-: "):
                    continue
                line("  ".join(cells), 8.5, 5)
            elif s:
                line(s.replace("**", "").lstrip("- "), 10, 6)
            else:
                pdf.ln(2)
        pdf.output(pdf_path)
        return True, f"PDF 由 fpdf2 產生（字型：{os.path.basename(font_path)}，純文字版）"
    except Exception as ex:
        return False, (f"PDF 未產生（{ex}）。解法擇一：① pip install fpdf2　② pip install weasyprint　"
                       "③ 用瀏覽器開啟 report.html，按 Ctrl+P 選「另存為 PDF」")


# ==============================================================================
# §13  對外主介面（模組六 app.py 直接 import 使用）
# ==============================================================================

def generate_report(classification, metrics, patient, out_dir="output", make_pdf=True, module5_output=None):
    """
    參數 module5_output（＝module5_adapter.run_module5() 的回傳值）：
      - None（不傳）：「四、結論」只有系統自動摘要。
      - status＝done：「四、結論」分成 4.1 大型語言模型草稿＋4.2 系統自動摘要。
      - status＝failed：結論最後加一行「診斷建議（模組五）未產生：原因」。
      - status＝skipped：報告內容和不傳時相同。
      report.json 另含 module5_output（照抄）；conclusion 欄位是系統自動摘要。
    """
    module5_output = module5_output if isinstance(module5_output, dict) else None
    classification = _load(classification)
    metrics_in = _load(metrics)
    patient = _load(patient)
    if "patient" in patient and isinstance(patient["patient"], dict):   # 前端整包 payload
        merged = dict(patient["patient"])
        merged.update(patient.get("anthropometrics", {}))
        patient = merged
    # 未滿 18 歲不產生報告。網頁已在 app.py 驗證時擋下，這裡防命令列模式。
    age_num = _num(patient.get("age"))
    if age_num is not None and age_num < AGE_MIN:
        raise ValueError(AGE_MIN_MESSAGE)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    m = derive_metrics(metrics_in, patient)
    qc3 = evaluate_module3_qc(metrics_in)        # 模組三全域 QC（沒有 qc 欄位時為 None）
    rows, status_map = evaluate_metrics(m, patient, qc3)
    findings = collect_findings(status_map)
    regional = evaluate_regional(m, patient, qc3)     # QC 未通過時 17 節段不判讀
    # 17 節段算不出來的原因（integration.attach_live_regional 寫在 _meta.regional_unavailable）
    regional_note = None
    if regional is None and not (qc3 and qc3["no_mask"]):
        why = (metrics_in.get("_meta") or {}).get("regional_unavailable")
        regional_note = f"17 節段即時計算失敗（{why}）；不使用預存資料。" if why else None
    coverage = scmr_coverage(patient, m, regional, classification)
    provenance = data_provenance(m, patient, regional)
    not_assessed = list(NOT_IMPLEMENTED) + list(NOT_ACQUIRED)
    if _num(m.get("rv_edv")) is not None and _num(m.get("rv_esv")) is not None:
        # 模組三提供右心室容積 → 右心室不列為「未評估」（室間隔曲度仍列）
        not_assessed = [x for x in not_assessed if x[0] != "II.B"]
    if not SHOW_REGIONAL:
        not_assessed.insert(1, ("II.A.2", "區域壁運動（AHA 17 節段）", "本次報告未納入區域分析。"))
    conclusion = make_conclusion(rows, findings, classification, patient, qc3)
    query = make_query_summary(rows, classification, patient, findings)

    ctx = {"patient": patient, "generated_at": generated_at, "rows": rows, "regional": regional, "qc": qc3,
           "module5_output": module5_output,
           "regional_note": regional_note,
           "missing_notes": _missing_input_notes(m),
           "not_assessed": not_assessed, "conclusion": conclusion, "coverage": coverage,
           "provenance": provenance, "exam_info": _exam_info(patient, m.get("bsa")),
           "exam_method": _exam_method((metrics_in.get("_meta") or {}).get("segmentation_source"), classification,
                                       patient, qc3)}
    md = build_markdown(ctx)
    html = build_html(ctx)

    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, f"report.{k}") for k in ("md", "html", "json")}
    with open(paths["md"], "w", encoding="utf-8") as f:
        f.write(md)
    with open(paths["html"], "w", encoding="utf-8") as f:
        f.write(html)
    files = {"md": paths["md"], "html": paths["html"]}

    pdf_message = "未嘗試產生 PDF"
    if make_pdf:
        pdf_path = os.path.join(out_dir, "report.pdf")
        ok, pdf_message = build_pdf(md, html, pdf_path, html_path=paths["html"])
        if ok:
            files["pdf"] = pdf_path

    payload = {
        "schema_version": "3.0",
        "generated_at": generated_at,
        "retrieval_query": query,
        "clinical_facts": {
            "diagnosis": g(classification, "label"),
            "confidence": g(classification, "confidence"),
            "age": g(patient, "age"), "sex": g(patient, "sex"),
            "history": g(patient, "history"),
            "bsa": m.get("bsa"),
            **{r["key"]: r["value"] for r in rows},
        },
        "metric_status": {r["key"]: r["status"] for r in rows},
        "abnormal_findings": findings,
        "metric_rows": rows,
        "module3_qc": qc3,                       # 模組三全域 QC（status／flags／blocked_keys／text）
        "regional": regional,
        "regional_note": regional_note,          # 17 節段無法計算的原因（有 regional 時為 null）
        # 疾病分類的研究資訊（label 之外的細節）。
        "classification": {
            "label": g(classification, "label"),
            "decision_status": g(classification, "decision_status", None),
            "top_candidate": g(classification, "top_candidate", None),
            "top_candidate_zh": g(classification, "top_candidate_zh", None),
            "candidate_ranking": g(classification, "candidate_ranking", None),
            "candidate_ranking_zh": g(classification, "candidate_ranking_zh", None),
            "research_scores": g(classification, "research_scores", None),
            "score_semantics": g(classification, "score_semantics", None),
            "review_reasons": g(classification, "review_reasons", None),
            "mask_source": g(classification, "mask_source", None),
            "original_model": g(classification, "original_model", None),
            "model": g(classification, "model", None),
            "source": ((g(classification, "_meta", None) or {}).get("source")
                       if isinstance(g(classification, "_meta", None), dict) else None),
        },
        "not_assessed": [{"scmr": s, "item": i, "text": t} for s, i, t in not_assessed],
        "conclusion": conclusion,
        "scmr_coverage": coverage,
        "data_provenance": provenance,
        "report_markdown": md,
    }
    # 給模組五的輸入
    payload["module5_input"] = build_module5_input(patient, m, rows, qc3, regional, payload["classification"],
                                                   findings, query, conclusion)
    # 不可評估時，頂層 retrieval_query 也給空字串（不論讀哪一份，都拿不到不可信的數值）
    if not payload["module5_input"]["assessable"]:
        payload["retrieval_query"] = ""
    if module5_output is not None:               # 模組五的輸出（照抄插座回傳值）
        payload["module5_output"] = json.loads(json.dumps(module5_output, ensure_ascii=False, default=str))
    with open(paths["json"], "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    files["json"] = paths["json"]
    return {"report_files": files, "pdf_message": pdf_message, **payload}


# ==============================================================================
# §14  命令列執行
# ==============================================================================

if __name__ == "__main__":
    # 用法：python module4_report.py <patient.json> [metrics.json] [classification.json] [輸出資料夾]
    #   - patient.json 一定要自己提供（本程式不會替病患捏造年齡、性別）。
    #   - metrics.json 預設用 mock\metrics.json（固定的 patient001 樁資料，只供命令列測試，報告內容不屬於任何真實病患）。
    #   - classification.json 預設用 mock\classification.json。
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    mock = os.path.join(here, "mock")
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print("用法：python module4_report.py <patient.json> [metrics.json] [classification.json] [輸出資料夾]\n"
              "  patient.json 必填（至少含 id、age、sex）；metrics／classification 省略時用 mock\\ 內的樁資料。")
        sys.exit(0 if argv else 1)
    patient_p = argv[0]
    metrics_p = argv[1] if len(argv) > 1 else os.path.join(mock, "metrics.json")
    class_p = argv[2] if len(argv) > 2 else os.path.join(mock, "classification.json")
    out_p = argv[3] if len(argv) > 3 else os.path.join(here, "output")
    for label, p in (("patient", patient_p), ("metrics", metrics_p), ("classification", class_p)):
        if not os.path.isfile(p):
            print(f"找不到 {label} 檔案：{p}")
            sys.exit(1)
    r = generate_report(classification=class_p, metrics=metrics_p, patient=patient_p, out_dir=out_p)
    print("=" * 62)
    print(f" {REPORT_VERSION} 執行完成")
    print("=" * 62)
    for k, p in r["report_files"].items():
        print(f"  {k:<5}: {p}")
    print(f"\n  {r['pdf_message']}")
    cov = r["scmr_coverage"]
    print(f"\n  SCMR 可達欄位覆蓋率：{cov['filled']}/{cov['total']}（{cov['ratio']:.0%}）")
    print(f"\n  異常發現 {len(r['abnormal_findings'])} 項：")
    for f in r["abnormal_findings"]:
        print(f"    - {f['label']}  ({f['code']})")
    print("\n  資料來源提醒：")
    for n in r["data_provenance"]["notes"]:
        print(f"    ⚠ {n}")
    print("=" * 62)
