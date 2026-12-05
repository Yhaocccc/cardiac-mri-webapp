# -*- coding: utf-8 -*-
"""
================================================================================
 模組六 後端 — Flask 整合層
================================================================================
 專題：基於 U-Net 與 RAG-LLM 之心臟 MRI 分割輔助診斷系統

 【這支程式在做什麼】
   它是「前端網頁」與「模組一～五」之間的橋：

   前端送來 → 驗證病患資料 → 存影像檔 → 模組一 U-Net 分割（integration.run_unet）
            → 模組三臨床指標與 17 節段（load_metrics）→ 模組二疾病分類（integration.run_classification）
            → 模組四產生報告 → 模組五診斷建議（module5_config.json 開啟時）→ 回傳結果

   可繼續處理的情況會在 pipeline.json 標示原因。指標計算或報告產生若發生例外，API 會回傳 JSON 錯誤。

 【怎麼啟動】
   python app.py
   瀏覽器打開 http://127.0.0.1:5000
================================================================================
"""

import json
import math
import os
import random
import re
import shutil
import sys
import uuid
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from module4_report import generate_report   # ← 模組四，直接 import 進來用
from module4_report import AGE_MIN, AGE_MIN_MESSAGE   # 年齡下限與拒絕訊息只定義在模組四一處
from module4_report import qc_geometry_mismatch       # ED／ES 幾何不同的判斷只定義在模組四一處
from module5_adapter import run_module5               # 模組五的插座
from slice_render import render_case_slices, SliceRenderError   # ← 切片 PNG

# 模組三：直接從 模組三_臨床指標 資料夾 import（只有一份程式，不另外複製）
_M3_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "..", "模組三_臨床指標"))
sys.path.insert(0, _M3_DIR)
import module3_metrics as m3                    # ← 模組三 v1.0
import integration as integ                     # ← 串接原始 repo（模組一～三）

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PAGES_DIR  = os.path.join(BASE_DIR, "pages")
MOCK_DIR   = os.path.join(BASE_DIR, "mock")
CASES_DIR  = os.path.join(BASE_DIR, "static", "cases")
UPLOAD_EXT = (".nii", ".nii.gz")

# 內建示範檔案（ACDC patient001，公開、去識別化資料）。
# 只接受這一組固定檔名；前端只能「選這份清單裡的名字」，不能指定任何路徑。
DEMO_DIR   = os.path.join(BASE_DIR, "demo_data", "patient001")
DEMO_LABEL = "內建示範檔案（ACDC patient001）"
DEMO_FILES = ("patient001_frame01.nii.gz", "patient001_frame01_gt.nii.gz",
              "patient001_frame12.nii.gz", "patient001_frame12_gt.nii.gz", "Info.cfg")
MAX_BYTES  = 200 * 1024 * 1024

# 示範影像從 ACDC 資料集「隨機抽一位病患」（只提供影像，不提供病歷號、性別、年齡）。
# 路徑以本檔為基準：..\..\資料集\ACDC\database → 這個資料夾不能搬動或改名。
ACDC_ROOT  = os.path.normpath(os.path.join(BASE_DIR, "..", "..", "資料集", "ACDC", "database"))
ACDC_SPLITS = ("training", "testing")
_PID_RE    = re.compile(r"^patient\d{3}$")


def _acdc_patient_dir(pid):
    """只接受 patient + 3 位數字；在 training / testing 找資料夾。回傳 (路徑, split) 或 (None, None)。"""
    if not isinstance(pid, str) or not _PID_RE.match(pid):
        return None, None
    for split in ACDC_SPLITS:
        d = os.path.join(ACDC_ROOT, split, pid)
        if os.path.isdir(d):
            return d, split
    return None, None


def _acdc_demo_files(pdir):
    """依 Info.cfg 的 ED/ES 幀號，回傳要複製的 5 個檔名（影像 2、GT 2、Info.cfg）。"""
    pid = os.path.basename(pdir)
    cfg = m3.read_info_cfg(os.path.join(pdir, "Info.cfg"))
    names = []
    for k in ("ED", "ES"):
        fr = f"{pid}_frame{int(cfg[k]):02d}"
        names += [fr + ".nii.gz", fr + "_gt.nii.gz"]
    names.append("Info.cfg")
    return names, cfg

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 1024 * 1024


# ==============================================================================
# §1  網頁路由（直接送靜態 HTML，不使用樣板引擎）
# ==============================================================================

@app.route("/")
def page_intake():
    return send_from_directory(PAGES_DIR, "intake.html")


@app.route("/result")
def page_result():
    return send_from_directory(PAGES_DIR, "result.html")


# ==============================================================================
# §2  後端驗證（規則必須與前端 RULES 一致）
# ==============================================================================

AGE_MAX = 120
NAME_MAX = 50


def _parse_date(v):
    """YYYY-MM-DD 而且是真實存在的日期 → date；其他（含 2026-02-30 這種）→ None。"""
    if not (isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)):
        return None
    try:
        return datetime.strptime(v, "%Y-%m-%d").date()
    except ValueError:
        return None


def _calc_age(birthdate, ref):
    """
    算到 ref 那天「滿幾歲」（生日還沒到要減 1）。
    2 月 29 日出生的人，平年要到 3 月 1 日才算滿歲（這是程式的算法；法律上怎麼算未求證）。
    """
    return ref.year - birthdate.year - ((ref.month, ref.day) < (birthdate.month, birthdate.day))


def _age_ref_date(patient, birthdate):
    """年齡算到哪一天：有合法的檢查日期（不晚於今天、不早於出生日期）就算到檢查日期，否則算到今天。"""
    today = datetime.now().date()
    exam = _parse_date(patient.get("exam_date"))
    if exam is not None and birthdate <= exam <= today:
        return exam
    return today


def derive_age(patient):
    """由出生日期算年齡（驗證通過後才呼叫）。前端送來的 age 一律不用。"""
    bd = _parse_date(patient.get("birthdate"))
    return _calc_age(bd, _age_ref_date(patient, bd)) if bd is not None else None


def _check_name(v):
    """姓名必填，去頭尾空白後 1–50 字；只有空白算沒填。"""
    if v is None or (isinstance(v, str) and not v.strip()):
        return False, "姓名為必填"
    if not isinstance(v, str) or len(v.strip()) > NAME_MAX:
        return False, f"姓名需為 1–{NAME_MAX} 字"
    return True, ""


def _check_birthdate(patient):
    """
    出生日期必填。
    算出的年齡須為 18–120；未滿 18 歲回拒絕訊息（本系統限成人使用）。
    """
    v = patient.get("birthdate")
    if v in (None, "") or (isinstance(v, str) and not v.strip()):
        return False, "出生日期為必填"
    bd = _parse_date(v)
    if bd is None or bd > datetime.now().date():
        return False, "出生日期格式需為 YYYY-MM-DD，且不可晚於今天"
    age = _calc_age(bd, _age_ref_date(patient, bd))
    if age < AGE_MIN:
        return False, AGE_MIN_MESSAGE
    if age > AGE_MAX:
        return False, f"依出生日期計算的年齡需為 {AGE_MIN}–{AGE_MAX} 歲"
    return True, ""


# 必填：病歷號、姓名、出生日期、性別（模組四的參考範圍依性別區分）、心率、血壓
# 心率用來算 CO、CI；心率與血壓都不是疾病分類的特徵。
#   前端 intake.html 的 RULES.hr／RULES.bp 要手動保持一致。
# 年齡由後端從「出生日期」計算（見 derive_age()）。
#   出生日期要和檢查日期一起看，所以寫在 validate_patient() 裡，不放在這張表。
#   姓名、出生日期只寫進報告「一、檢查資訊」、審閱頁與 patient.json，不交給模組五（身分資料不進大型語言模型）。
#   前端 intake.html 的 RULES.name／RULES.birthdate 要手動保持一致。
VALIDATORS = {
    "id":   lambda v: (isinstance(v, str) and len(v.strip()) > 0,  "病歷號為必填"),
    "name": lambda v: _check_name(v),
    "sex":  lambda v: (v in ("男", "女"),                           "請選擇生理性別"),
    "hr":   lambda v: _check_hr(v),
}


def _check_hr(v):
    """心率必填、整數、20–250 bpm。"""
    if v in (None, ""):
        return False, "心率為必填（20–250 bpm）"
    if not (isinstance(v, int) and not isinstance(v, bool) and 20 <= v <= 250):
        return False, "心率需為 20–250 bpm"
    return True, ""
def _in_range(v, lo, hi):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and lo <= v <= hi)


OPTIONAL_VALIDATORS = {
    # 範圍與前端 intake.html 的 RULES 一致。
    # 負數會讓 BSA（Mosteller）開根號變成複數而使報告 500；身高誤填公尺會讓指數化數值離譜。
    "height_cm": lambda v: (_in_range(v, 50, 250), "身高需介於 50–250 cm"),
    "weight_kg": lambda v: (_in_range(v, 10, 300), "體重需介於 10–300 kg"),
    "bsa_m2":    lambda v: (_in_range(v, 0.2, 4),  "體表面積需介於 0.2–4 m²"),
    # 檢查適應症、檢查日期（選填；SCMR 2022 I.D.4、I.D.1）。與前端 intake.html 的 RULES 一致。
    # 檢查日期只寫進報告「一、檢查資訊」與 patient.json，不進入模組五的輸入。
    "indication": lambda v: _check_indication(v),
    "exam_date":  lambda v: _check_exam_date(v),
    "history":    lambda v: _check_history(v),
}
INDICATION_MAX = 100
HISTORY_MAX = 300


def _check_indication(v):
    if not isinstance(v, str) or not (1 <= len(v.strip()) <= INDICATION_MAX):
        return False, f"檢查適應症需為 1–{INDICATION_MAX} 字的文字"
    return True, ""


def _check_history(v):
    if not isinstance(v, str) or len(v.strip()) > HISTORY_MAX:
        return False, f"既往病史最多 {HISTORY_MAX} 字，包含勾選項目與補充說明"
    return True, ""


def _check_exam_date(v):
    msg = "檢查日期格式需為 YYYY-MM-DD，且不可晚於今天"
    d = _parse_date(v)                           # 格式不對或不存在的日期（例如 2026-02-30）都是 None
    if d is None or d > datetime.now().date():
        return False, msg
    return True, ""


def _default_exam_date(patient):
    """
    輸入頁沒有「檢查日期」欄位，以按下送出的那一天當作檢查日期。
    送出時沒有帶檢查日期（None 或空字串）→ 填入伺服器收到送出的當天日期（本機時區，YYYY-MM-DD）；
    有帶的照常驗證（只有空白的字串不算沒帶，會被 _check_exam_date 擋下）。
    exam_date_source 只寫進 patient.json（submit_date＝送出當天自動填入；provided＝送出時就有帶），
    不顯示、不交給模組五。檢查日期本身也不進入模組五的輸入。
    """
    if patient.get("exam_date") in (None, ""):
        patient["exam_date"] = datetime.now().date().isoformat()
        patient["exam_date_source"] = "submit_date"
    else:
        patient["exam_date_source"] = "provided"
BP_SYS_RANGE = (60, 260)     # 收縮壓、舒張壓的合理範圍（mmHg）
BP_DIA_RANGE = (30, 160)


def validate_patient(patient):
    """回傳 {欄位: 錯誤訊息}；空 dict 代表全部通過。"""
    errors = {}
    for field, check in VALIDATORS.items():
        ok, msg = check(patient.get(field))
        if not ok:
            errors[field] = msg

    for field, check in OPTIONAL_VALIDATORS.items():
        v = patient.get(field)
        if v in (None, ""):
            continue
        ok, msg = check(v)
        if not ok:
            errors[field] = msg

    # 出生日期（必填）與年齡；有填檢查日期時，檢查日期不可早於出生日期
    ok, msg = _check_birthdate(patient)
    if not ok:
        errors["birthdate"] = msg
    bd, exam = _parse_date(patient.get("birthdate")), _parse_date(patient.get("exam_date"))
    if bd is not None and exam is not None and "exam_date" not in errors and exam < bd:
        errors["exam_date"] = "檢查日期不可早於出生日期"

    bp = patient.get("bp")
    if bp in (None, "") or (isinstance(bp, str) and not bp.strip()):     # 血壓必填
        errors["bp"] = "血壓為必填，格式為「收縮/舒張」，例如 138/85"
    else:
        if not (isinstance(bp, str) and re.fullmatch(r"\d{2,3}/\d{2,3}", bp)):
            errors["bp"] = "血壓格式需為「收縮/舒張」，例如 138/85"
        else:
            sys_, dia = (int(x) for x in bp.split("/"))
            if not (BP_SYS_RANGE[0] <= sys_ <= BP_SYS_RANGE[1] and BP_DIA_RANGE[0] <= dia <= BP_DIA_RANGE[1]):
                errors["bp"] = (f"血壓數值超出合理範圍（收縮壓 {BP_SYS_RANGE[0]}–{BP_SYS_RANGE[1]}、"
                                f"舒張壓 {BP_DIA_RANGE[0]}–{BP_DIA_RANGE[1]} mmHg）")
            elif sys_ <= dia:
                errors["bp"] = "收縮壓必須大於舒張壓"
    return errors


def err(code, message, http=400, fields=None):
    body = {"status": "error", "error": {"code": code, "message": message}}
    if fields:
        body["error"]["fields"] = fields
    return jsonify(body), http


# API 路徑一律回 JSON，前端才不會把 HTML 錯誤頁當 JSON 讀而顯示「Unexpected token '<'」。
@app.errorhandler(413)
def _too_large(_e):
    mb = MAX_BYTES // (1024 * 1024)
    return err("PAYLOAD_TOO_LARGE", f"上傳的檔案總大小超過 {mb} MB 上限，請減少檔案或只上傳 ED／ES 兩個時相。", 413)


@app.errorhandler(Exception)
def _api_errors(e):
    if not request.path.startswith("/api/"):
        if isinstance(e, HTTPException):
            return e                      # 非 API 路徑維持 Flask 原本的錯誤頁
        raise e
    if isinstance(e, HTTPException):
        return err(e.name.upper().replace(" ", "_"), e.description or e.name, e.code or 500)
    app.logger.exception("未處理的例外：%s", request.path)   # 完整堆疊印在執行 app.py 的視窗
    return err("INTERNAL_ERROR", f"伺服器內部錯誤：{type(e).__name__}: {e}", 500)


def _make_case_id(raw_id):
    """
    每次送出都建立「獨立」資料夾，不同次送出的檔案絕不混在一起。
      編號 = 消毒後病歷號（最多 20 字）＋ 時間戳 ＋ 4 碼亂數，總長 ≤ 39（讀取路由會截到 40）。
      消毒後若沒有任何英數字元（例如全是中文），改用「case」當前綴。
      使用者填的原始病歷號保存在 patient.json 的 id 欄位，審閱頁顯示的是原始病歷號。
    """
    base = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw_id)).strip("_-")
    if not re.search(r"[A-Za-z0-9]", base):
        base = "case"
    stamp = datetime.now().strftime("%y%m%d-%H%M%S")
    return f"{base[:20]}_{stamp}_{uuid.uuid4().hex[:4]}"


# ==============================================================================
# §3  模組二 / 模組三 的輔助函式
# ==============================================================================

def load_stub_classification(case_dir):
    """讀取 mock\\classification.json 的固定分類結果（網頁送件流程不使用；疾病分類見 integration.run_classification）。"""
    with open(os.path.join(MOCK_DIR, "classification.json"), encoding="utf-8") as f:
        return json.load(f)


def no_mask_metrics(reason):
    """
    沒有遮罩（只上傳影像、U-Net 也沒產生遮罩）時，
    回傳「沒有任何指標數值」的空結果，報告的指標欄會寫「無法計算」。
    qc.status = "NOT_RUN" 讓模組四與審閱頁知道這不是一般的 PASS／WARN／FAIL。
    """
    return {"_meta": {"source_module": "module3", "segmentation_source": "無遮罩，未計算",
                      "segmentation_source_code": "none", "note": reason},
            "qc": {"status": "NOT_RUN",
                   "flags": [{"level": "INFO", "code": "NO_MASK", "message": reason}]}}


def _quarantine_bad_info_cfg(img_dir):
    """
    使用者上傳的 Info.cfg 格式不對（例如 `Height:` 空白、`ED: 1,0`）時，
    模組三讀它會丟 ValueError → 整個送出失敗。這裡先試讀一次；讀不了就把它改名成 Info.cfg.invalid
    （不刪檔），讓後續流程當作「沒有 Info.cfg」，改用「LV 容積最大＝ED」判斷時相。
    回傳備註字串（有處理時）或 None。
    """
    p = os.path.join(img_dir, "Info.cfg")
    if not os.path.isfile(p):
        return None
    try:
        m3.read_info_cfg(p)
        return None
    except (ValueError, OverflowError, OSError) as e:
        try:
            os.replace(p, p + ".invalid")
        except OSError:
            return None        # 改名也失敗：維持原狀，後面會用 METRICS_FAILED 回 JSON 錯誤
        return f"Info.cfg 格式錯誤，已忽略（{type(e).__name__}: {e}）；時相改由 LV 容積判斷"


def load_metrics(case_dir):
    """
    模組三：
      有 ED/ES 遮罩（模組一輸出，或 ACDC 的 *_gt.nii.gz）→ 真實計算
      只有影像、沒有遮罩                                → 回傳「無法計算」，並在 pipeline 標示
    回傳 (metrics, 模組三條目, 模組二 AHA 備註, 分割來源代碼)：
      全域指標用原始 repo 的 portable_metrics（與 module3_metrics 交叉比對）；
      17 節段用原始 repo 的 aha_mapping 即時計算（先轉成毫米格點再算；失敗時寫「無法計算」）。
    """
    try:
        metrics = m3.compute(case_dir)                 # module3_metrics：找檔、Info.cfg、QC
        inputs = m3.find_case_inputs(case_dir)
        metrics, ref_note = integ.apply_ref_metrics(metrics, inputs)
        cid = inputs.get("acdc_id") or os.path.basename(case_dir)
        # 即時計算失敗時不退回 json輸出 的預存資料（m3.attach_regional）：
        # 那份資料只靠檔名裡的 patientNNN 對應（是 ACDC 同號病患的 GT 結果，不一定是這位病患），而且是體素單位。
        # 失敗就照實寫「17 節段無法計算（原因）」，原因在 metrics["_meta"]["regional_unavailable"]。
        metrics, aha_note, _aha_ok = integ.attach_live_regional(metrics, inputs, case_dir, cid)
        src = metrics["_meta"]["segmentation_source"]
        qc = metrics["qc"]["status"]
        return metrics, {"module": 3, "name": "臨床指標計算", "status": "done",
                         "note": f"{ref_note}（{src}；QC {qc}）"}, aha_note, inputs.get("source")
    except m3.Module3InputError as e:
        # 沒有遮罩：status 用 "skipped"（沒有執行），審閱頁顯示「無法計算」
        return no_mask_metrics(str(e)), {"module": 3, "name": "臨床指標計算",
                                         "status": "skipped", "note": f"無法計算：{e}"}, \
               "沒有遮罩，無法計算 17 節段", None


# ==============================================================================
# §3b  審閱頁需要的輔助資料（pipeline.json / patient.json）
# ==============================================================================

SOURCE_VALUES = ("info_cfg", "manual", "demo")


def _save_case_json(case_dir, name, data):
    """寫入失敗不可影響報告流程。"""
    try:
        with open(os.path.join(case_dir, name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def _load_case_json(case_dir, name):
    path = os.path.join(case_dir, name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def build_patient_summary(patient, meta):
    """
    審閱頁「病例資訊」要顯示的欄位（不含血壓、心率、病史）。
    含姓名、出生日期與後端算出的年齡：只給審閱頁與報告，不交給模組五。
    height_source / weight_source：info_cfg | manual | demo（由前端在 anthropometrics 裡帶來）；
    前端沒帶或值不合法時填 null，不猜測，審閱頁會顯示「來源未標示」。
    """
    anth = meta.get("anthropometrics") or {}

    def src(key):
        v = anth.get(key)
        return v if v in SOURCE_VALUES else None

    return {
        "id": patient.get("id"),
        "name": patient.get("name"),
        "birthdate": patient.get("birthdate"),
        "age": patient.get("age"),                 # 由出生日期算出
        "sex": patient.get("sex"),
        "height_cm": patient.get("height_cm"),
        "weight_kg": patient.get("weight_kg"),
        "bsa_m2": patient.get("bsa_m2"),
        "height_source": src("height_source"),
        "weight_source": src("weight_source"),
        # 檢查適應症、檢查日期（選填，沒填為 null）
        "indication": patient.get("indication") or None,
        "exam_date": patient.get("exam_date") or None,
        # 網頁送出時檢查日期＝送出當天（submit_date）；API 有帶日期時為 provided
        "exam_date_source": patient.get("exam_date_source"),
    }


def try_render_slices(case_dir, case_id):
    """回傳 (index dict 或 None, pipeline 條目)。任何失敗都只記在備註，不丟例外。"""
    try:
        idx = render_case_slices(case_dir, case_id)
        if idx.get("has_mask") is False:
            note = "僅原始影像"
        else:
            note = "已產生切片 PNG" + ("" if idx["has_image"] else "（找不到對應影像，只畫遮罩）")
        return idx, {"module": 6, "name": "切片影像", "status": "done", "note": note}
    except SliceRenderError as e:
        return None, {"module": 6, "name": "切片影像", "status": "skipped", "note": f"未產生：{e}"}
    except Exception as e:                      # noqa: BLE001 — 切片失敗不能拖垮報告
        return None, {"module": 6, "name": "切片影像", "status": "failed", "note": f"產生失敗：{e}"}


# ==============================================================================
# §4  主要 API：建立病例並產生報告
# ==============================================================================

@app.route("/api/v1/cases", methods=["POST"])
def create_case():
    # ---- 4-1 解析前端送來的 meta（JSON 字串）----
    raw_meta = request.form.get("meta")
    if not raw_meta:
        return err("MISSING_META", "缺少 meta 欄位")
    try:
        meta = json.loads(raw_meta)
    except json.JSONDecodeError:
        return err("BAD_JSON", "meta 不是合法的 JSON")

    if not meta.get("deidentified"):
        return err("DEID_NOT_CONFIRMED", "未確認去識別化聲明")

    # ---- 4-2 後端驗證病患資料 ----
    patient = dict(meta.get("patient", {}))
    patient.update(meta.get("anthropometrics", {}))   # 併入身高/體重/BSA
    _default_exam_date(patient)                       # 沒帶檢查日期就用送出當天

    errors = validate_patient(patient)
    if errors:
        return err("VALIDATION_FAILED", "病患資料不符合規格", 400, errors)
    if isinstance(patient.get("indication"), str):      # 去頭尾空白後再交給模組四
        patient["indication"] = patient["indication"].strip()
    if isinstance(patient.get("history"), str):
        patient["history"] = patient["history"].strip() or None
    # 年齡一律由出生日期計算（前端送來的 age 不用）；姓名去頭尾空白。
    # 模組四與它的 18 歲檢查讀 age。
    patient["age"] = derive_age(patient)
    patient["name"] = patient["name"].strip()

    # ---- 4-3 檢查並存下影像檔 ----
    # use_demo_files: true → 使用內建示範檔案；demo_file_names 只能是 DEMO_FILES 裡的名字
    use_demo = meta.get("use_demo_files") is True
    # 資料來源只由後端決定（覆蓋前端可能送來的值）。只給模組四決定報告措辭：
    # acdc_demo＝內建或隨機 ACDC 示範影像（可以寫 ACDC、醫師標註）；upload＝使用者上傳（不宣稱來源）。
    # 不放進 module5_input、不寫進 patient.json。
    patient["data_source"] = "acdc_demo" if use_demo else "upload"
    demo_names = []
    demo_src_dir = DEMO_DIR
    if use_demo:
        req_names = meta.get("demo_file_names")
        allowed = list(DEMO_FILES)
        demo_pid = meta.get("demo_patient")
        if demo_pid is not None:                   # 隨機 ACDC 病患（白名單：只認 patientNNN）
            pdir, _split = _acdc_patient_dir(demo_pid)
            if pdir is None:
                return err("DEMO_NOT_FOUND", f"找不到 ACDC 病患：{demo_pid}", 400)
            try:
                allowed, _cfg = _acdc_demo_files(pdir)
            except (OSError, ValueError, KeyError) as e:
                return err("DEMO_NOT_FOUND", f"ACDC 病患資料不完整：{e}", 500)
            demo_src_dir = pdir
        if not isinstance(req_names, list):
            req_names = list(allowed)
        demo_names = [n for n in allowed if n in req_names]          # 取交集：未知名稱一律忽略
        missing = [n for n in demo_names if not os.path.isfile(os.path.join(demo_src_dir, n))]
        if missing:
            return err("DEMO_NOT_FOUND", f"示範檔案缺少：{', '.join(missing)}", 500)
    demo_has_nii = any(n.lower().endswith(UPLOAD_EXT) for n in demo_names)

    images = request.files.getlist("images")
    # 影像（.nii / .nii.gz）＋可選的 Info.cfg（模組三會自動讀它的 ED/ES 幀號）
    valid = [f for f in images if f.filename.lower().endswith(UPLOAD_EXT)]
    cfg_files = [f for f in images if os.path.basename(f.filename).lower() == "info.cfg"]
    if not valid and not demo_has_nii:
        return err("UNSUPPORTED_FORMAT", "請上傳至少一份 .nii / .nii.gz 影像", 415)

    # 每次送出都用全新資料夾（見 _make_case_id）；萬一撞名就重抽，不沿用舊資料夾。
    case_id = case_dir = img_dir = None
    for _ in range(5):
        case_id  = _make_case_id(patient["id"])
        case_dir = os.path.join(CASES_DIR, case_id)
        img_dir  = os.path.join(case_dir, "images")
        try:
            os.makedirs(img_dir, exist_ok=False)
            break
        except FileExistsError:
            continue
        except OSError as e:
            return err("SAVE_FAILED", f"無法建立病例資料夾：{e}", 500)
    else:
        return err("SAVE_FAILED", "無法建立不重複的病例資料夾，請再送出一次", 500)

    # 複製／儲存檔案失敗 → 回 JSON 錯誤。
    # 失敗時留下的半成品資料夾沒有 report.json，不會出現在病例清單；不自動刪除。
    saved = []
    try:
        for n in demo_names:                      # 先放內建檔；使用者自己上傳的同名檔會覆蓋它
            shutil.copyfile(os.path.join(demo_src_dir, n), os.path.join(img_dir, n))
            saved.append(n)
        for f in valid:
            name = os.path.basename(f.filename)
            f.save(os.path.join(img_dir, name))
            saved.append(name)
        for f in cfg_files[:1]:
            f.save(os.path.join(img_dir, "Info.cfg"))     # 固定檔名，模組三以此比對
            saved.append("Info.cfg")
    except OSError as e:
        return err("SAVE_FAILED", f"儲存上傳檔案失敗：{type(e).__name__}: {e}", 500)

    cfg_note = _quarantine_bad_info_cfg(img_dir)     # 格式錯誤的 Info.cfg 先隔離，以免模組一／三讀取時出錯

    # ---- 4-4 取得模組一（U-Net）/ 模組三（有遮罩就真算）/ 模組二疾病分類的結果 ----
    try:
        m1_status = integ.run_unet(case_dir)      # 模組一：有權重就分割（存 *_pred），失敗不影響後續
    except Exception as e:                        # noqa: BLE001
        m1_status = {"module": 1, "name": "影像分割", "status": "failed",
                     "note": f"模組一執行失敗，改用 GT 遮罩（若有）：{type(e).__name__}: {e}"}
    try:
        metrics, m3_status, aha_note, seg_src = load_metrics(case_dir)
    except Exception as e:
        return err("METRICS_FAILED", f"模組三執行失敗：{e}", 500)
    if cfg_note:
        m3_status["note"] += f"；{cfg_note}"

    # ---- 4-4b 模組二疾病分類 ----
    # 要用模組三的遮罩，所以放在 load_metrics 之後。任何失敗都退回「未分類」並把原因寫進 pipeline，
    # 不可讓整個送出失敗。分割品質檢查未通過（例如 ED／ES 顛倒、ED／ES 幾何不同）時不分類，免得拿不可信的特徵出候選。
    q3 = (metrics.get("qc") or {}).get("status")
    try:
        if q3 == "NOT_RUN":
            cls_inputs = None
        elif q3 == "FAIL" or qc_geometry_mismatch(metrics.get("qc")):
            # ED／ES 幾何不同（例如不同病人的檔案）也視為未通過，不做分類
            cls_inputs = False
        else:
            cls_inputs = m3.find_case_inputs(case_dir)
        if cls_inputs is False:
            classification, cls_status, cls_note = integ.fallback_classification(
                "分割品質檢查未通過，不做疾病分類", "skipped")
        else:
            classification, cls_status, cls_note = integ.run_classification(case_dir, cls_inputs, patient)
    except Exception as e:                        # noqa: BLE001
        classification, cls_status, cls_note = integ.fallback_classification(
            f"疾病分類失敗：{type(e).__name__}: {e}")

    # ---- 4-5 呼叫模組四產生報告（分兩段）----
    # 第一段先產生報告（不產 PDF），拿到 module5_input 交給模組五；第二段把模組五的輸出寫進「四、結論」並產 PDF。
    # 模組五不是 done 時，第二段的報告內容和第一段相同（見 module4_report.generate_report 的說明）。
    report_kw = dict(classification=classification, metrics=metrics,
                     patient=patient,          # 已經是攤平後的 dict
                     out_dir=case_dir)
    try:
        result = generate_report(**report_kw, make_pdf=False)
    except Exception as e:
        return err("REPORT_FAILED", f"模組四執行失敗：{e}", 500)

    # ---- 4-5c 模組五（診斷建議）：只呼叫插座。run_module5 本身不丟例外；這裡再包一層，確保報告一定照常產生 ----
    try:
        module5 = run_module5(result.get("module5_input"), case_dir)
    except Exception:                             # noqa: BLE001
        app.logger.exception("模組五插座執行失敗")
        module5 = {"status": "failed", "note": "診斷建議功能執行失敗，報告仍會產生",
                   "text": None, "citations": [], "model": None}
        _save_case_json(case_dir, "module5_output.json", module5)

    # ---- 4-5d 第二段：模組五的輸出寫進報告第四節，並產 PDF。失敗時退回第一段的內容重新產生（含 PDF），不讓送出失敗 ----
    report_note = "真實執行"
    try:
        result = generate_report(**report_kw, make_pdf=True, module5_output=module5)
    except Exception as e:                        # noqa: BLE001
        report_note = f"真實執行；寫入模組五結論時失敗（{type(e).__name__}: {e}），已退回系統自動摘要"
        try:
            result = generate_report(**report_kw, make_pdf=True)
        except Exception as e2:                   # noqa: BLE001 — 連退回也失敗：保留第一段的報告（沒有 PDF）
            report_note += f"；補產 PDF 也失敗（{type(e2).__name__}: {e2}）"

    # ---- 4-6 組出回應（路徑轉成瀏覽器可以直接開的 URL）----
    base_url = f"/static/cases/{case_id}"
    files = {k: f"{base_url}/report.{k}" for k in result["report_files"]}

    # ---- 4-5b 產生切片影像（失敗不可影響報告）----
    slices, slice_status = try_render_slices(case_dir, case_id)

    pipeline = [
        m1_status,
        # status 依疾病分類實際結果 —— research（研究候選，需人工審閱）｜skipped｜failed。
        # 審閱頁不可把 research 顯示成完成診斷。
        {"module": 2, "name": "區域表型與疾病分類", "status": cls_status,
         "note": f"AHA 17 節段：{aha_note}；疾病分類：{cls_note}"},
        m3_status,
        {"module": 4, "name": "報告生成",     "status": "done",    "note": report_note},
        # 依插座的實際結果（done｜skipped｜failed）
        {"module": 5, "name": "診斷建議",     "status": module5.get("status"), "note": module5.get("note")},
        slice_status,
    ]
    # 審閱頁要靠這兩個檔案顯示「分析狀態」與「病例資訊」（GET /report 會讀回去）
    _save_case_json(case_dir, "pipeline.json", pipeline)
    _save_case_json(case_dir, "patient.json", build_patient_summary(patient, meta))

    return jsonify({
        "status":  "done",
        "case_id": case_id,
        "job_id":  "job_" + uuid.uuid4().hex[:8],
        "received": {"files": len(saved), "filenames": saved},
        "pipeline": pipeline,
        "slices": slices,
        "report_files":      files,
        "result_url":        f"/result?case={case_id}",
        "generated_at":      result["generated_at"],
        "abnormal_findings": result["abnormal_findings"],
        "metric_rows":       result["metric_rows"],
        "clinical_facts":    result["clinical_facts"],
        "retrieval_query":   result["retrieval_query"],
        "module3_qc":        metrics.get("qc"),
        "module5":           module5,
    }), 201


# ==============================================================================
# §5  查詢已產生的報告（結果頁會呼叫這支）
# ==============================================================================

@app.route("/api/v1/cases/<case_id>/report", methods=["GET"])
def get_report(case_id):
    case_id = re.sub(r"[^A-Za-z0-9_-]", "_", case_id)[:40]
    path = os.path.join(CASES_DIR, case_id, "report.json")
    if not os.path.exists(path):
        return err("CASE_NOT_FOUND", f"找不到病例 {case_id}", 404)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    base_url = f"/static/cases/{case_id}"
    data["case_id"] = case_id
    # 舊病例沒有這兩個檔案時為 null，前端不得自行推測補上
    data["pipeline"] = _load_case_json(os.path.join(CASES_DIR, case_id), "pipeline.json")
    data["patient"] = _load_case_json(os.path.join(CASES_DIR, case_id), "patient.json")
    # 模組五的輸出。舊病例沒有這個檔案時為 null，審閱頁顯示「沒有紀錄」
    data["module5"] = _load_case_json(os.path.join(CASES_DIR, case_id), "module5_output.json")
    data["report_files"] = {
        ext: f"{base_url}/report.{ext}"
        for ext in ("html", "md", "json", "pdf")
        if os.path.exists(os.path.join(CASES_DIR, case_id, f"report.{ext}"))
    }
    return jsonify(data)


@app.route("/api/v1/demo/random", methods=["GET"])
def get_random_demo():
    """隨機抽一位 ACDC 病患，回傳影像檔清單與 Info.cfg 的身高體重（真實資料）。不回傳、也不產生病歷號、性別、年齡。"""
    pool = []
    for split in ACDC_SPLITS:
        d = os.path.join(ACDC_ROOT, split)
        if os.path.isdir(d):
            pool += [(n, split) for n in sorted(os.listdir(d)) if _PID_RE.match(n)]
    if not pool:
        return err("DEMO_NOT_FOUND", f"找不到 ACDC 資料集：{ACDC_ROOT}", 404)
    pid, split = random.choice(pool)
    pdir = os.path.join(ACDC_ROOT, split, pid)
    try:
        names, cfg = _acdc_demo_files(pdir)
    except (OSError, ValueError, KeyError) as e:
        return err("DEMO_NOT_FOUND", f"{pid} 資料不完整：{e}", 500)
    files = []
    for n in names:
        p = os.path.join(pdir, n)
        if not os.path.isfile(p):
            return err("DEMO_NOT_FOUND", f"{pid} 缺少：{n}", 500)
        files.append({"name": n, "size": os.path.getsize(p)})
    info = {k: cfg[k] for k in ("Height", "Weight") if k in cfg}
    return jsonify({"patient": pid, "split": split, "label": f"ACDC {pid}（{split}）",
                    "files": files, "info": info})


@app.route("/api/v1/demo/patient001", methods=["GET"])
def get_demo_info():
    """內建示範檔案的清單與 Info.cfg 的身高體重（前端「填入示範資料」用）。"""
    files = []
    for n in DEMO_FILES:
        p = os.path.join(DEMO_DIR, n)
        if not os.path.isfile(p):
            return err("DEMO_NOT_FOUND", f"內建示範檔案缺少：{n}", 404)
        files.append({"name": n, "size": os.path.getsize(p)})
    info = {}
    try:
        cfg = m3.read_info_cfg(os.path.join(DEMO_DIR, "Info.cfg"))
        info = {k: cfg[k] for k in ("Height", "Weight") if k in cfg}
    except (OSError, ValueError):
        pass
    return jsonify({"label": DEMO_LABEL, "files": files, "info": info})


@app.route("/api/v1/cases/<case_id>/slices", methods=["GET"])
def get_slices(case_id):
    """切片索引（index.json）。沒有就嘗試即時產生；沒有遮罩回 404 NO_SLICES。"""
    case_id = re.sub(r"[^A-Za-z0-9_-]", "_", case_id)[:40]
    case_dir = os.path.join(CASES_DIR, case_id)
    if not os.path.isdir(case_dir):
        return err("CASE_NOT_FOUND", f"找不到病例 {case_id}", 404)
    idx = _load_case_json(os.path.join(case_dir, "slices"), "index.json")
    if idx is None:
        idx, status = try_render_slices(case_dir, case_id)
        if idx is None:
            return err("NO_SLICES", status["note"], 404)
    return jsonify(idx)


@app.route("/api/v1/cases", methods=["GET"])
def list_cases():
    """列出目前已產生的所有病例（給 demo 時方便回頭看）。"""
    if not os.path.isdir(CASES_DIR):
        return jsonify({"cases": []})
    items = []
    for name in sorted(os.listdir(CASES_DIR)):
        rp = os.path.join(CASES_DIR, name, "report.json")
        if os.path.exists(rp):
            items.append({"case_id": name,
                          "modified": datetime.fromtimestamp(
                              os.path.getmtime(rp)).strftime("%Y-%m-%d %H:%M")})
    return jsonify({"cases": items})


# ==============================================================================
# §6  啟動
# ==============================================================================

if __name__ == "__main__":
    os.makedirs(CASES_DIR, exist_ok=True)
    print("=" * 62)
    print(" 模組六 Flask 後端已啟動")
    print(" 請用瀏覽器打開： http://127.0.0.1:5000")
    print(" 停止伺服器：在這個視窗按 Ctrl + C")
    print("=" * 62)
    # 預設關閉 debug（debug 模式會在瀏覽器暴露可執行程式的除錯器）。
    # 開發時要開：先設環境變數 FLASK_DEBUG=1 再執行（PowerShell：$env:FLASK_DEBUG="1"）。
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5000)
