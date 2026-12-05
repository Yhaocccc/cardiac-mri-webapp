# -*- coding: utf-8 -*-
"""
================================================================================
 模組六 ↔ 原始 repo（Cardiac_MRI_Diagnosis）串接層  v0.2
================================================================================
 原始 repo 的程式都在 src/；U-Net 使用 v2 權重（weight/best.pth）。

 【原則】
   - 以原始 repo 的成果為優先；原始 repo 的檔案只 import、不修改、不複製（repo 內的雜湊驗證依原位置）。
   - 權重、模型不在時「優雅降級」：不丟例外拖垮報告，只在 pipeline 標示原因。
   - 任何一步失敗，都退回本系統原本的做法（模組三 module3_metrics 等），並寫明退回原因。

 【各模組狀態】
   模組一 U-Net    ：權重在 → 對 ED/ES 影像做推論，存成 *_pred.nii.gz（模組三 auto 會優先用預測）；
                    若同時有 GT 遮罩，計算各結構 Dice 供驗證。權重不在或推論失敗 → 退回 GT 遮罩並標示原因。
   模組二 AHA 17  ：呼叫原始 repo 的 aha_mapping.scripts.pipeline.analyze_case（幾何計算，不需模型）。
   模組二 疾病分類：run_classification()：用子程序呼叫原始 repo 的函式，載入「依原始訓練程式於本機重現」的模型
                    （模型位置與可信雜湊設定在 model_config.json）。結果一律是「研究候選，需人工審閱」，不是診斷。
   模組三 全域指標：數值用原始 repo 的 portable_metrics（mri_research.metrics.measure_global），
                    同時與本系統的 module3_metrics 交叉比對，不一致就標示 QC。
================================================================================
"""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REF_ROOT = (BASE_DIR / ".." / ".." / "Cardiac_MRI_Diagnosis").resolve()
REF_SRC = REF_ROOT / "src"                     # 新版 repo：四個程式包都在 src/
REF_PORTABLE = REF_SRC / "clinical_metrics" / "portable_metrics.py"
REF_AHA_DIR = REF_SRC / "aha_mapping"
UNET_WEIGHT = REF_ROOT / "weight" / "best.pth"
# 可信雜湊：v2 權重（epoch 41；架構雜湊 b617f3ec… 與 train.py 一致）。
# 原始程式預設的 662346b1… 是舊 v1（exp3）權重，所以這裡必須明確傳入。換權重時要同步更新這一行。
UNET_TRUSTED_SHA256 = "b9e1a7f599d735f29519cd71b3ac989cc576d9e32e153f0774cd8dc9c28200e6"
CROSSCHECK_TOL = 0.05          # 兩邊都四捨五入到 0.1 後比較；容許 0.05 的進位差

_ACDC_PLACEHOLDER = np.diag([-1.0, -1.0, 1.0, 1.0])
_ref_core = None


# ------------------------------------------------------------------------------
# 模組一
# ------------------------------------------------------------------------------
_predictor = None
_MASK_TAGS = ("_gt", "_pred", "_seg")


def _strip_ext(name):
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)], ext
    return None, None


def _frame_images(case_dir):
    """找出要分割的 3D 影像：*_frameNN.nii(.gz)、不是遮罩、不是 4D。有 Info.cfg 就只取 ED/ES 兩幀。"""
    import re
    imgs = []
    for d in (Path(case_dir), Path(case_dir) / "images"):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            stem, ext = _strip_ext(p.name)
            if stem and re.search(r"_frame\d+$", stem) and not stem.endswith(_MASK_TAGS):
                imgs.append(p)
    cfg = next((d / "Info.cfg" for d in (Path(case_dir) / "images", Path(case_dir)) if (d / "Info.cfg").is_file()), None)
    if cfg:
        info = {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in cfg.read_text().splitlines() if ":" in l)}
        want = {f"_frame{int(info['ED']):02d}", f"_frame{int(info['ES']):02d}"} if "ED" in info and "ES" in info else None
        if want:
            imgs = [p for p in imgs if _strip_ext(p.name)[0].endswith(tuple(want))]
    return imgs


def _get_predictor():
    """載入原始 repo 的 UNetPredictor（v2 權重 → 自動用 v2 前處理）。只載入一次。"""
    global _predictor
    if _predictor is None:
        if str(REF_SRC) not in sys.path:
            sys.path.insert(0, str(REF_SRC))
        from unet_segmentation.unet_inference import UNetPredictor   # 原始 repo（需要 torch）
        _predictor = UNetPredictor(UNET_WEIGHT, expected_sha256=UNET_TRUSTED_SHA256)
    return _predictor


def _dice(a, b, label):
    x, y = (a == label), (b == label)
    s = int(x.sum()) + int(y.sum())
    return None if s == 0 else round(2.0 * int((x & y).sum()) / s, 3)


def run_unet(case_dir):
    """
    模組一：有權重就對 ED/ES 影像分割並存 *_pred.nii.gz。
    回傳 pipeline 條目（不丟例外；失敗時模組三會自動改用上傳的 GT 遮罩）。
    """
    entry = {"module": 1, "name": "影像分割"}
    if not UNET_WEIGHT.is_file():
        return {**entry, "status": "skipped", "note": "權重未提供；若有上傳醫師標註遮罩（GT）則改用 GT"}
    imgs = _frame_images(case_dir)
    if not imgs:
        return {**entry, "status": "skipped", "note": "找不到可分割的 3D 影像（*_frameNN.nii.gz）"}
    try:
        import nibabel as nib
        pred = _get_predictor()
        dices = []
        for p in imgs:
            img = nib.load(p)
            data = np.asanyarray(img.dataobj).astype(np.float32)
            spacing = [float(z) for z in img.header.get_zooms()[:3]]     # ACDC 間距在 pixdim（affine 為佔位值）
            labels, _ = pred.predict(data, spacing)
            stem, ext = _strip_ext(p.name)
            hdr = img.header.copy()
            hdr.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(labels.astype(np.uint8), img.affine, hdr), p.with_name(stem + "_pred" + ext))
            gt = p.with_name(stem + "_gt" + ext)
            if gt.is_file():
                g = np.asanyarray(nib.load(gt).dataobj)
                dices.append({"frame": stem, "RV": _dice(labels, g, 1), "MYO": _dice(labels, g, 2), "LV": _dice(labels, g, 3)})
        note = f"U-Net v2 分割完成（{len(imgs)} 幀；權重 epoch {pred.metadata.get('epoch')}）"
        if dices:
            note += "；對照上傳的 GT，Dice " + "；".join(f"{d['frame'][-7:]} LV {d['LV']}／MYO {d['MYO']}／RV {d['RV']}" for d in dices)
        return {**entry, "status": "done", "note": note, "dice_vs_gt": dices}
    except Exception as e:                               # noqa: BLE001
        return {**entry, "status": "failed", "note": f"推論失敗，改用 GT 遮罩（若有）：{type(e).__name__}: {e}"}


# ------------------------------------------------------------------------------
# 模組三：原始 repo 的 measure_global
# ------------------------------------------------------------------------------
def _load_ref_core():
    """載入原始 repo 的單檔 portable_metrics.py（內嵌 mri_research.*）。只載入一次。"""
    global _ref_core
    if _ref_core is None:
        spec = importlib.util.spec_from_file_location("ref_portable_metrics", REF_PORTABLE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # 會在 sys.meta_path 註冊內嵌 mri_research
        from mri_research.metrics import measure_global
        _ref_core = measure_global
    return _ref_core


def _physical_affine(img):
    """
    依原始 repo real_patient_pipeline.normalize_acdc_grid 的規則：
      - 標頭單位為 mm 且 affine 與 pixdim 一致 → 直接用 affine
      - ACDC 佔位簽章（單位 unknown、sform=diag(-1,-1,1)）→ 用 pixdim 重建，不動體素
      - 其他 → 不猜測，丟例外
    """
    h = img.header
    zooms = np.array(h.get_zooms()[:3], dtype=float)
    unit = h.get_xyzt_units()[0]
    if unit == "mm" and np.allclose(np.linalg.norm(img.affine[:3, :3], axis=0), zooms, atol=1e-5):
        return img.affine, "explicit_NIfTI_header_mm"
    if unit == "unknown" and np.array_equal(img.affine, _ACDC_PLACEHOLDER):
        return np.diag([-zooms[0], -zooms[1], zooms[2], 1.0]), "ACDC_placeholder_sform_pixdim_v1"
    raise ValueError(f"無法確認物理幾何（單位={unit}）；不猜測")


def ref_global_metrics(ed_mask_path, es_mask_path):
    """回傳 (dict: 模組四鍵名 → 值, 幾何策略)。數值未四捨五入。"""
    import nibabel as nib
    measure_global = _load_ref_core()
    ed, es = nib.load(ed_mask_path), nib.load(es_mask_path)
    a_ed, policy = _physical_affine(ed)
    a_es, _ = _physical_affine(es)
    if ed.shape != es.shape or not np.allclose(a_ed, a_es, atol=1e-5):
        raise ValueError("ED/ES 遮罩格點不一致")
    f = measure_global(np.asanyarray(ed.dataobj), np.asanyarray(es.dataobj), a_ed, "mm",
                       coverage_complete=False)
    v = lambda k: f[k]["value"]
    myo_es = v("lv_myo_es_volume_ml")
    out = {
        "lv_edv": v("lv_edv_ml"), "lv_esv": v("lv_esv_ml"), "lv_sv": v("lv_sv_ml"), "ef": v("lv_ef_pct"),
        "rv_edv": v("rv_edv_ml"), "rv_esv": v("rv_esv_ml"), "rv_sv": v("rv_sv_ml"), "rv_ef": v("rv_ef_pct"),
        "myocardial_mass": v("lv_mass_ed_g"),
        "myocardial_mass_es": None if myo_es is None else myo_es * 1.05,
    }
    return out, policy


def apply_ref_metrics(metrics, inputs):
    """
    以原始 repo（portable_metrics）的數值覆蓋模組三 module3_metrics 的全域指標，並交叉比對。
    回傳 (metrics, 備註字串)。失敗時 metrics 不變，備註寫明退回原因。
    """
    try:
        ref, policy = ref_global_metrics(inputs["ed_path"], inputs["es_path"])
    except Exception as e:                               # noqa: BLE001
        metrics["_meta"]["global_engine"] = f"module3_metrics（portable_metrics 失敗：{e}）"
        return metrics, f"portable_metrics 計算失敗，退回 module3_metrics：{e}"
    diffs = {}
    for k, val in ref.items():
        mine = metrics.get(k)
        if val is not None and mine is not None and abs(round(val, 1) - mine) > CROSSCHECK_TOL:
            diffs[k] = (round(val, 1), mine)
        metrics[k] = None if val is None else round(val, 1)
    metrics["_meta"]["global_engine"] = "Cardiac_MRI_Diagnosis portable_metrics.py（measure_global）"
    metrics["_meta"]["geometry_policy"] = policy
    metrics["_meta"]["crosscheck_vs_module3"] = "一致" if not diffs else {k: {"portable_metrics": a, "module3_metrics": b} for k, (a, b) in diffs.items()}
    if diffs:
        metrics["qc"]["flags"].append({"level": "WARN", "code": "CROSSCHECK_MISMATCH",
                                       "message": f"兩套全域指標計算的數值不一致：{sorted(diffs)}"})
        if metrics["qc"]["status"] == "PASS":
            metrics["qc"]["status"] = "WARN"
    return metrics, "portable_metrics 計算；與 module3_metrics 交叉比對" + ("一致" if not diffs else f"不一致 {sorted(diffs)}")


# ------------------------------------------------------------------------------
# 模組二：AHA 17 節段（原始 repo 的 analyze_case）
# ------------------------------------------------------------------------------
def _image_for_mask(mask_path):
    p = Path(mask_path)
    for tag in ("_gt", "_pred", "_seg"):
        for ext in (".nii.gz", ".nii"):
            if p.name.endswith(tag + ext):
                cand = p.with_name(p.name[: -len(tag + ext)] + ext)
                if cand.is_file():
                    return cand
    raise FileNotFoundError(f"找不到遮罩 {p.name} 對應的影像檔")


def _r(x, n):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


PHYSICAL_INPUTS_DIRNAME = "_physical_inputs"


def _physical_copies(paths, out_dir):
    """
    原始 repo 的 AHA 程式（aha_mapping\\scripts\\io.py 的 load_nifti）用 NIfTI 的 affine 算距離。
    ACDC 的 affine 是佔位值 diag(-1,-1,1)（每個體素＝1 單位），直接交給它算出來的「壁厚」是體素數，不是 mm。
    原始 repo 自己的流程（real_patient_pipeline.normalize_acdc_grid）會先產生「pixdim 毫米格點」的副本再算 AHA；
    這裡照同一套規則（本檔的 _physical_affine）做同一件事：

      paths   = {"ed_image", "ed_mask", "es_image", "es_mask"} → 原檔路徑（使用者上傳的原檔絕不修改）
      out_dir = 副本要放的資料夾（病例資料夾內的 module2_aha\\_physical_inputs\\）
      回傳 (同樣四個鍵 → 要交給 analyze_case 的路徑, 幾何策略字串)

    - 四個檔案都已經是毫米且 affine 與 pixdim 一致 → 不需要副本，直接用原檔。
    - 四個檔案都是 ACDC 佔位值 → 各存一份「只改 affine 與單位、體素資料不變」的副本。
    - 其他情況（幾何無法確認、四個檔案的格點不一致）→ 丟 ValueError，不猜測（呼叫端會寫「無法計算」）。
    """
    import nibabel as nib
    images = {k: nib.load(p) for k, p in paths.items()}
    resolved = {k: _physical_affine(img) for k, img in images.items()}      # 無法確認幾何時在這裡丟 ValueError
    policies = {pol for _aff, pol in resolved.values()}
    if len(policies) != 1:
        raise ValueError("ED／ES 影像與遮罩的幾何標示方式不一致；不猜測")
    policy = policies.pop()
    first = images["ed_image"]
    zooms = np.array(first.header.get_zooms()[:3], dtype=float)
    for k, img in images.items():
        if len(img.shape) != 3:
            raise ValueError(f"{Path(paths[k]).name} 不是 3D 檔案")
        if img.shape != first.shape or not np.array_equal(np.array(img.header.get_zooms()[:3], dtype=float), zooms):
            raise ValueError("ED／ES 影像與遮罩的格點（尺寸或體素間距）不一致")
    if policy == "explicit_NIfTI_header_mm":
        return {k: Path(p) for k, p in paths.items()}, policy
    affine = resolved["ed_image"][0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    derived = {}
    for k, img in images.items():
        values = np.asanyarray(img.dataobj)
        header = img.header.copy()
        header.set_data_dtype(values.dtype)
        new = nib.Nifti1Image(values, affine, header)
        new.header.set_xyzt_units("mm")
        new.set_qform(None, code=0)
        new.set_sform(affine, code=2)
        dst = out_dir / Path(paths[k]).name
        nib.save(new, dst)
        if not np.array_equal(np.asanyarray(nib.load(dst).dataobj), values, equal_nan=True):
            raise ValueError("產生毫米格點副本時體素資料被改變")
        derived[k] = dst
    return derived, policy


def run_aha(inputs, case_dir, case_id):
    """
    回傳 regional dict。失敗丟例外（呼叫端寫「17 節段無法計算」，不退回預存資料）。
    先產生毫米格點副本再交給原始 repo 的 analyze_case，壁厚單位才是 mm；
    回傳值包含 thickness_unit="mm" 與 geometry_policy。
    """
    aha = str(REF_AHA_DIR)
    loaded = sys.modules.get("scripts")
    if loaded is not None and not str(getattr(loaded, "__file__", "")).startswith(aha):
        raise RuntimeError("已載入另一個名為 scripts 的套件；請重新啟動伺服器")
    if aha not in sys.path:
        sys.path.insert(0, aha)
    from scripts.pipeline import analyze_case                       # 原始 repo
    from run_acdc_batch import summarize_case, determine_case_status  # 原始 repo

    ed_mask, es_mask = inputs["ed_path"], inputs["es_path"]
    ed_img, es_img = _image_for_mask(ed_mask), _image_for_mask(es_mask)
    out = Path(case_dir) / "module2_aha"
    if out.exists():
        shutil.rmtree(out)                    # 只清掉本系統自己產生的輸出資料夾
    # 毫米格點副本（原檔不改）。幾何無法確認時丟 ValueError → 17 節段「無法計算」
    phys, geometry_policy = _physical_copies(
        {"ed_image": ed_img, "ed_mask": ed_mask, "es_image": es_img, "es_mask": es_mask},
        out / PHYSICAL_INPUTS_DIRNAME)
    # 遮罩來源是 unknown 時照實標示，不當成預測
    src = {"gt": "gt", "pred": "prediction"}.get(inputs.get("source"), "unknown")
    result = analyze_case(case_id, str(phys["ed_image"]), str(phys["ed_mask"]),
                          str(phys["es_image"]), str(phys["es_mask"]), str(out),
                          segmentation_source=src)
    summary = summarize_case(result, out / case_id)
    status = determine_case_status(summary)

    rows = sorted(result["rows"], key=lambda r: int(r["segment_id"]))
    segs, ok = [], []
    for s in rows:
        seg = {"segment_id": int(s["segment_id"]), "segment_name": s.get("segment_name"),
               "level": s.get("level"), "status": s.get("status"),
               "thickness_ed_mean_mm": _r(s.get("thickness_ED_mean_mm"), 2),
               "thickness_ed_max_mm": _r(s.get("thickness_ED_max_mm"), 2),
               "thickness_es_mean_mm": _r(s.get("thickness_ES_mean_mm"), 2),
               "wall_thickening_pct": _r(s.get("wall_thickening_pct"), 1)}
        segs.append(seg)
        if s.get("status") == "pass":
            ok.append(s)

    def mean(key):
        vals = [float(s[key]) for s in ok if _r(s.get(key), 6) is not None]
        return sum(vals) / len(vals) if vals else None

    smry = {
        "wall_thickness_ed_mean_mm": _r(mean("thickness_ED_mean_mm"), 2),
        "wall_thickness_ed_max_mm": _r(max((float(s["thickness_ED_max_mm"]) for s in ok), default=None), 2) if ok else None,
        "wall_thickness_es_mean_mm": _r(mean("thickness_ES_mean_mm"), 2),
        "wall_thickening_pct_mean": _r(mean("wall_thickening_pct"), 1),
        "segments_evaluated": len(ok), "segments_total": len(rows),
    }
    return {
        "scheme": "AHA 17-segment",
        "segmentation_source": {"gt": "gt", "prediction": "pred"}.get(src, "unknown"),
        # 壁厚是在毫米格點上算的。沒有這個欄位的病例是體素單位，審閱頁會提示
        "thickness_unit": "mm",
        "geometry_policy": geometry_policy,
        "summary": smry,
        "qc": {"case_status": status,
               "rvip_min_confidence": _r(summary.get("rvip_min_confidence"), 3),
               "rvip_mean_confidence": _r(summary.get("rvip_mean_confidence"), 3),
               "qc_fail_count": int(summary.get("qc_fail_count") or 0),
               "qc_warn_count": int(summary.get("qc_warn_count") or 0),
               # 依 QC 代碼分組的明細，讓畫面與報告能說明「失敗／警示」是什麼
               "breakdown": _qc_breakdown(out / case_id)},
        "segments": segs,
    }


def _qc_breakdown(case_out_dir):
    """
    讀原始 repo AHA 程式輸出的 qc.json（事件清單），依 (代碼, 嚴重度) 分組：
    [{"code", "severity"(fail|warn), "count", "slices": ["slice_8", ...], "phase"}]。
    讀不到或格式不符就回傳 []（畫面會退回只顯示「失敗 N、警示 M」）。只讀取，不修改原始 repo 的輸出。
    """
    try:
        with open(Path(case_out_dir) / "qc.json", encoding="utf-8") as f:
            events = json.load(f)
        groups = {}
        for ev in events:
            key = (str(ev.get("code")), str(ev.get("severity")))
            g = groups.setdefault(key, {"code": key[0], "severity": key[1], "count": 0,
                                        "slices": [], "phase": ev.get("phase")})
            g["count"] += 1
            if ev.get("slice_or_segment") is not None:
                g["slices"].append(str(ev["slice_or_segment"]))
        return sorted(groups.values(), key=lambda g: (g["severity"] != "fail", g["code"]))
    except Exception:                                        # noqa: BLE001
        return []


def attach_live_regional(metrics, inputs, case_dir, case_id):
    """即時計算 17 節段併入 metrics。回傳 (metrics, pipeline 備註, 是否成功)。"""
    try:
        reg = run_aha(inputs, case_dir, case_id)
    except Exception as e:                               # noqa: BLE001
        # 不退回 json輸出 的預存資料（那是 ACDC 同號病患的 GT 結果，而且是體素單位）。
        # 原因記在 _meta.regional_unavailable，模組四與審閱頁會寫「17 節段無法計算（原因）」。
        reason = f"{type(e).__name__}: {e}"[:300]
        metrics["_meta"]["regional_unavailable"] = reason
        return metrics, f"即時計算失敗，17 節段無法計算（{reason}）", False
    s = reg["summary"]
    for k in ("wall_thickness_ed_mean_mm", "wall_thickness_ed_max_mm",
              "wall_thickness_es_mean_mm", "wall_thickening_pct_mean"):
        metrics[k] = s[k]
    metrics["regional"] = reg
    metrics["_meta"]["regional_from"] = ("Cardiac_MRI_Diagnosis aha_mapping（即時計算；"
                                         + {"gt": "醫師標註遮罩 GT", "pred": "模型預測遮罩"}.get(reg["segmentation_source"], "遮罩來源未標示")
                                         + "）")
    return metrics, f"即時計算 17 節段（QC {reg['qc']['case_status']}）", True


def classification_status():
    return ("模型未提供（model.pkl 需經獨立管道取得 SHA256）；疾病分類使用樁資料")


# ------------------------------------------------------------------------------
# 模組二：疾病分類
#   用子程序呼叫原始 repo 的函式（見 classify_worker.py）；模型路徑與 SHA256 寫在 model_config.json。
#   分類模組的決策政策對真實資料一律 validated=false → 每例都是「需人工審閱」＋第一候選＋研究分數，不是診斷。
# ------------------------------------------------------------------------------
MODEL_CONFIG = BASE_DIR / "model_config.json"
CLASSIFY_WORKER = BASE_DIR / "classify_worker.py"
CLASSIFY_TIMEOUT_S = 240
# 類別的中文名稱（附英文縮寫）。MINF 是 ACDC 的「先前發生過心肌梗塞」組（Bernard 2018）。
#   審閱頁、報告結論、module5_input 都用這張表，用詞一致。
CLASS_ZH = {"NOR": "正常（NOR）", "MINF": "心肌梗塞（MINF）", "DCM": "擴張型心肌病變（DCM）",
            "HCM": "肥厚型心肌病變（HCM）", "RV": "右心室異常（RV）"}
_PRED_MASK_NOTE = "模型以醫師標註（GT）遮罩的特徵訓練，本例套用於 U-Net 預測遮罩（訓練與使用資料不同，未獨立驗證）"


def fallback_classification(reason, status="failed"):
    """分類做不到時的固定退回：「未分類」＋原因。回傳 (classification, pipeline 狀態, 備註)。"""
    return ({"label": "未分類", "confidence": None, "probabilities": None, "is_ground_truth": False,
             "_meta": {"source": reason}}, status, reason)


def _frame_no(path):
    import re
    m = re.search(r"_frame(\d+)", Path(path).name)
    return int(m.group(1)) if m else None


def run_classification(case_dir, inputs, patient):
    """
    疾病分類。inputs = m3.find_case_inputs() 的結果（沒有遮罩時為 None）；patient = 前端送來的攤平 dict。
    回傳 (classification dict, pipeline 狀態字串, 備註)；狀態：
      "research" 有第一候選（研究候選，需人工審閱）｜"skipped" 模型有跑但資料不足／超出範圍｜
      "failed" 任何失敗（模型不在、SHA 不符、子程序錯誤…），classification 退回「未分類」。
    絕不丟例外。
    """
    import subprocess
    import tempfile
    try:
        if not inputs:
            return fallback_classification("沒有分割遮罩，無法做疾病分類", "skipped")
        cfg = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
        model_dir = (BASE_DIR / cfg["model_dir"]).resolve()
        if not (model_dir / "model.pkl").is_file():
            return fallback_classification(f"疾病分類模型不在（{model_dir}）")
        ed_mask, es_mask = inputs["ed_path"], inputs["es_path"]
        ed_img, es_img = _image_for_mask(ed_mask), _image_for_mask(es_mask)
        ed_f, es_f = _frame_no(ed_mask), _frame_no(es_mask)
        if not ed_f or not es_f or ed_f == es_f:
            ed_f, es_f = 1, 2                                  # 只用於 provenance；檔案路徑才是真正的輸入
        mask_source = "pred" if inputs.get("source") == "pred" else "gt" if inputs.get("source") == "gt" else None
        if mask_source is None:
            return fallback_classification("遮罩來源未標示（既非 GT 也非預測），不做疾病分類", "skipped")
        req = {"case_id": "webapp_" + Path(case_dir).name[:40], "mask_source": mask_source,
               "ed_mask": str(ed_mask), "es_mask": str(es_mask), "ed_image": str(ed_img), "es_image": str(es_img),
               "ed_frame": ed_f, "es_frame": es_f,
               "height_cm": patient.get("height_cm"), "weight_kg": patient.get("weight_kg"),
               "model_dir": str(model_dir), "model_sha256": cfg["model_sha256"],
               "unet_sha256": UNET_TRUSTED_SHA256}
        work = Path(tempfile.mkdtemp(prefix="cls_req_"))
        try:
            req_p, out_p = work / "request.json", work / "result.json"
            req_p.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join([str(REF_SRC), str(REF_AHA_DIR)])
            env["PYTHONDONTWRITEBYTECODE"] = "1"              # 不在原始 repo 寫 .pyc
            env["MPLCONFIGDIR"] = str(work / "mpl")           # 不讓 matplotlib 暫存寫進原始 repo
            env["PYTHONIOENCODING"] = "utf-8"
            try:
                proc = subprocess.run([sys.executable, "-P", "-B", str(CLASSIFY_WORKER), str(req_p), str(out_p)],
                                      cwd=str(REF_ROOT), env=env, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace", timeout=CLASSIFY_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                return fallback_classification(f"疾病分類子程序逾時（>{CLASSIFY_TIMEOUT_S} 秒）")
            if not out_p.is_file():
                tail = (proc.stderr or proc.stdout or "").strip()[-300:]
                return fallback_classification(f"疾病分類子程序沒有輸出結果（exit {proc.returncode}）：{tail}")
            res = json.loads(out_p.read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(work, ignore_errors=True)           # 只刪自己建立的暫存資料夾
        if not res.get("ok"):
            return fallback_classification(f"疾病分類失敗：{res.get('error')}")
        return _convert_prediction(res, mask_source, cfg)
    except Exception as e:                                    # noqa: BLE001
        return fallback_classification(f"疾病分類失敗：{type(e).__name__}: {e}")


def _convert_prediction(res, mask_source, cfg):
    """把原始 repo predict_case 的結果轉成 webapp 格式。confidence／probabilities 維持 null（分數不是機率）。"""
    pred, model = res["prediction"], res["model"]
    decision = pred.get("decision_status")
    top = pred.get("top_candidate")
    zh = CLASS_ZH.get(top, top)
    ranking = list(pred.get("candidate_ranking") or [])
    if decision == "insufficient_data":
        label = "資料不足（無法分類）"
    elif decision == "out_of_scope":
        label = "超出範圍（無法分類）"
    elif decision == "predicted":
        label = f"研究候選：{zh}（需人工審閱）"
    else:
        label = f"需人工審閱（研究候選：{zh}）"
    source = cfg.get("source_text") or "疾病分類模型（來源未記錄）"
    if mask_source == "pred":
        source += "；" + _PRED_MASK_NOTE
    cls = {"label": label, "confidence": None, "probabilities": None, "is_ground_truth": False,
           "decision_status": decision, "top_candidate": top, "top_candidate_zh": zh if top else None,
           "candidate_ranking": ranking, "candidate_ranking_zh": [CLASS_ZH.get(c, c) for c in ranking],
           "research_scores": pred.get("class_scores") or {}, "score_semantics": "研究分數（非機率）",
           "review_reasons": pred.get("review_reasons") or [], "mask_source": mask_source,
           "original_model": bool(cfg.get("original")),
           "model": {"sha256": model.get("sha256"), "kind": model.get("kind"), "profile": model.get("profile"),
                     "sklearn_version": model.get("sklearn_version"), "origin": cfg.get("origin"), "date": cfg.get("date")},
           "feature_values": res["case"].get("features"),
           "_meta": {"source": source}}
    if not top:
        # 原始 repo 的 predict_case 在特徵不足時把原因放在 profile_failures（例如缺身高體重 → 無法算 BSA／指數化特徵）
        cls["profile_failures"] = pred.get("profile_failures") or []
        why = "；".join(str(x.get("reason")) for x in cls["profile_failures"][:2]) or ";".join(cls["review_reasons"])[:160]
        return cls, "skipped", f"{label}：{why[:240]}"
    return cls, "research", f"研究候選 {zh}（需人工審閱；研究分數非機率；{'U-Net 預測遮罩' if mask_source == 'pred' else 'GT 遮罩'}）"
