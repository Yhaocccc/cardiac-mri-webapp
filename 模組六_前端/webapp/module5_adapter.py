# -*- coding: utf-8 -*-
"""
================================================================================
 module5_adapter.py — 模組五（診斷建議）的插座
================================================================================
 【這個檔案是做什麼的】
   網頁（app.py）在模組四產生報告之後，只呼叫這裡的 run_module5()。
   module5_config.json 開啟後，由 _generate() 呼叫模組五測試包的預設入口。

 【輸入】report.json 的 module5_input（模組四 build_module5_input() 產生；schema_version "1"），重點：
   - assessable／not_assessable_reasons：false 時不可以產生任何建議（run_module5 已經先擋掉，不會呼叫 _generate）。
   - retrieval_query：給檢索用的查詢字串（已寫明「不作診斷」）。
   - findings：偏高／偏低的指標（含數字參考範圍與來源表號）。
   - blocked_keys／blocked_reasons：未通過品質檢查或無法計算的指標，**不得引用或解讀**。
   - patient：年齡、性別、身高、體重、BSA，以及使用者輸入的背景資料（適應症、病史、血壓、心率）。
     背景資料不得用來推論診斷，也不得用來改變量測值的判定（見 limitations）。
     依個資最小化原則，檢查日期**不會**出現在 module5_input。
   - regional：17 節段數值（壁厚不判高低，thickness_verdict_enabled＝False）。
   - research_candidate：疾病分類「研究候選，非診斷；分數為研究分數（非機率）」。
   - limitations：模組五的輸出必須遵守的限制清單。

 【輸出】dict，也寫到 <病例資料夾>\\module5_output.json：
   {"status": "done"|"skipped"|"failed", "note": str, "text": str|None, "citations": list, "model": str|None,
    "disclaimer": str, "schema_version": "1"}
   - 審閱頁在 status＝done 時顯示 text、citations、model，並固定加上 DISCLAIMER。

   - 技術錯誤記在伺服器日誌。病例檔只保留可顯示的說明。
================================================================================
"""
import json
import logging
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import Lock

SCHEMA_VERSION = "1"
OUTPUT_NAME = "module5_output.json"
DISCLAIMER = "由大型語言模型依指引產生之草稿，非診斷，請醫師複核"
NOT_CONNECTED_NOTE = "模組五尚未接上"
CONFIG_PATH = Path(__file__).resolve().with_name("module5_config.json")
logger = logging.getLogger(__name__)
_bytecode_lock = Lock()
_active_bytecode_guards = 0
_original_bytecode_setting = False


@contextmanager
def _without_bytecode():
    """重疊的模組五呼叫全部結束後，才還原程序的 bytecode 設定。"""
    global _active_bytecode_guards, _original_bytecode_setting
    with _bytecode_lock:
        if _active_bytecode_guards == 0:
            _original_bytecode_setting = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
        _active_bytecode_guards += 1
    try:
        yield
    finally:
        with _bytecode_lock:
            _active_bytecode_guards -= 1
            if _active_bytecode_guards == 0:
                sys.dont_write_bytecode = _original_bytecode_setting


def _generate(module5_input):
    """可評估且功能開啟時，使用測試包的預設參數產生草稿。"""
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        config = {"enabled": False}
    except (OSError, ValueError):
        logger.exception("無法讀取模組五設定檔")
        return {"status": "failed", "note": "診斷建議功能設定無法讀取"}

    if not isinstance(config, dict) or type(config.get("enabled")) is not bool:
        logger.error("模組五設定的 enabled 必須是布林值")
        return {"status": "failed", "note": "診斷建議功能設定有誤"}
    if not config["enabled"]:
        return {"status": "skipped", "note": NOT_CONNECTED_NOTE}

    with _without_bytecode():
        try:
            pack_dir = config["pack_dir"]
            if not isinstance(pack_dir, str) or not pack_dir.strip():
                raise ValueError("pack_dir 必須是非空白路徑")
            src = (CONFIG_PATH.parent / pack_dir / "src").resolve()
            if not (src / "cmr" / "module5" / "__init__.py").is_file():
                raise FileNotFoundError(f"找不到模組五套件：{src}")
            if "offline" in config and type(config["offline"]) is not bool:
                raise ValueError("offline 必須是布林值")
            if "hf_home" in config:
                hf_home = config["hf_home"]
                if not isinstance(hf_home, str) or not hf_home.strip():
                    raise ValueError("hf_home 必須是非空白路徑")
                cache = (CONFIG_PATH.parent / hf_home).resolve()
                # 這兩個變數在各自的套件中會優先於 HF_HOME 的預設快取。
                os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                                  SENTENCE_TRANSFORMERS_HOME=str(cache / "hub"))
            if "offline" in config:
                os.environ["HF_HUB_OFFLINE"] = "1" if config["offline"] else "0"
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            from cmr.module5 import generate
        except Exception:  # 套件初始化也可能因相依環境而失敗
            logger.exception("模組五程式無法載入")
            return {"status": "failed", "note": "模組五程式無法載入"}

        # generate() 內才會載入檢索與用戶端模組，這些匯入也需停寫 .pyc。
        out = generate(module5_input)
    if isinstance(out, dict) and out.get("status") == "failed":
        note = str(out.get("note") or "")
        logger.warning("模組五生成失敗：%s", note)
        if note.startswith(("LLM 呼叫失敗：", "LLM 用戶端無法建立：")):
            note = "診斷建議服務暫時無法使用"
        elif note.startswith(("檢索失敗：", "未檢索到相關指引段落")):
            note = "診斷建議功能無法取得相關指引"
        else:
            note = "診斷建議功能未能產生草稿"
        return {"status": "failed", "note": note}
    return out


def _normalize(out):
    """不論 _generate 回傳什麼，都整理成固定的欄位，避免審閱頁讀到缺欄位的資料。"""
    out = out if isinstance(out, dict) else {}
    status = out.get("status")
    if status not in ("done", "skipped", "failed"):
        logger.error("模組五回傳的 status 不合規格：%r", status)
        return {"status": "failed", "note": "診斷建議功能回傳的資料格式有誤",
                "text": None, "citations": [], "model": None}
    cites = out.get("citations")
    return {"status": status, "note": str(out.get("note") or ""),
            "text": out.get("text") if status == "done" else None,
            "citations": cites if isinstance(cites, list) else [],
            "model": out.get("model")}


def run_module5(module5_input, case_dir):
    """模組五的唯一入口。任何錯誤都回傳 status＝failed，不往外丟例外（不可以讓報告失敗）。"""
    try:
        if not isinstance(module5_input, dict):
            raise TypeError(f"module5_input 應為 dict，實際為 {type(module5_input).__name__}")
        if module5_input.get("assessable") is not True:
            reasons = module5_input.get("not_assessable_reasons") or []
            out = {"status": "skipped",
                   "note": "不可評估，未產生建議：" + ("；".join(str(x) for x in reasons) if reasons else "原因未記錄"),
                   "text": None, "citations": [], "model": None}
        else:
            out = _normalize(_generate(module5_input))
    except Exception:                            # noqa: BLE001 — 模組五失敗不能拖垮報告
        logger.exception("模組五執行失敗")
        out = {"status": "failed", "note": "診斷建議功能執行失敗",
               "text": None, "citations": [], "model": None}
    out["disclaimer"] = DISCLAIMER
    out["schema_version"] = SCHEMA_VERSION
    out["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        with open(os.path.join(case_dir, OUTPUT_NAME), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    except (OSError, TypeError, ValueError):
        logger.exception("模組五結果寫入失敗")
        out["note"] = (out.get("note") or "") + "（診斷建議結果無法儲存）"
    return out
