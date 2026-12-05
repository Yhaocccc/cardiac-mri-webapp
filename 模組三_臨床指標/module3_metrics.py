# -*- coding: utf-8 -*-
"""
================================================================================
 模組三 臨床指標計算  module3_metrics.py  v1.0
================================================================================
 專題：基於 U-Net 與 RAG-LLM 之心臟 MRI 分割輔助診斷系統

 【這支程式在做什麼】
   輸入 ED（舒張末期）與 ES（收縮末期）兩個時相的分割遮罩（NIfTI），
   依 voxel spacing 換算成實際體積，輸出模組四 generate_report() 吃得下的
   metrics dict。

   遮罩 + spacing ──► LV / RV 體積、SV、EF、心肌質量 ──► 模組四

 【標籤慣例（ACDC 官方）】
   0 = 背景、1 = 右心室腔 RV、2 = 心肌 MYO、3 = 左心室腔 LV
   ACDC 官方評估說明：乳頭肌計入左心室腔（"included into the left cavity"）。
   → 本模組直接數標籤體素，量測慣例完全繼承標註慣例：乳頭肌算在血池。
   → 對應模組四 PAPILLARY_CONVENTION = "blood_pool"（Kawel-Boehm 2020 Table 5）。

 【公式】
   體素體積 (mL) = sx × sy × sz (mm³) ÷ 1000
   結構體積 (mL) = 該標籤體素數 × 體素體積
   EDV / ESV     = ED / ES 時相之腔室體積
   SV            = EDV − ESV
   EF (%)        = SV ÷ EDV × 100
   心肌質量 (g)  = ED 時相心肌體積 × 1.05 g/mL
   ※ spacing 一律取「原始」NIfTI 標頭，不可用重採樣後的 spacing。

 【用法】
   (1) 給模組六呼叫（資料夾內放兩個遮罩即可）
         import module3_metrics as m3
         metrics = m3.compute(case_dir)

   (2) 指令列：單一 ACDC 病例
         python module3_metrics.py --acdc-root "path\\to\\ACDC\\training" --patient patient001

   (3) 指令列：整個資料集輸出 CSV
         python module3_metrics.py --acdc-root "...\\training" --all --csv 模組三_全資料集_GT指標.csv

   (4) 指令列：任意資料夾
         python module3_metrics.py --case-dir "某個資料夾"

   (5) 自我測試（不需要任何資料，用合成遮罩驗證公式）
         python module3_metrics.py --selftest

 【誠實性備註】
   1. 本模組只算「全域」指標。17 節段壁厚與增厚率屬模組二（AHA 17 映射），
      不在這裡計算；attach_regional() 只是暫時把模組二既有的輸出掛上來。
   2. 模組一尚未交付，目前可用 ACDC 醫師標註遮罩（_gt）跑通流程；
      輸出的 _meta.segmentation_source 會明確寫出遮罩來源，不得把 GT 結果當成系統預測。
   3. 沒有 Info.cfg 時，以「LV 容積最大者為 ED、最小者為 ES」判定時相，並在 _meta 標註。
================================================================================
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import tempfile

import numpy as np

try:
    import nibabel as nib
except ImportError:  # 讓 import 本檔不會因缺套件直接崩潰；真正用到時再報錯
    nib = None

VERSION = "1.0"

# ==============================================================================
# §1  設定
# ==============================================================================

LABEL = {"rv": 1, "myo": 2, "lv": 3}          # ACDC 標註慣例
MYO_DENSITY_G_PER_ML = 1.05                    # 心肌密度
MASS_PHASE = "ED"                              # 心肌質量取 ED 時相
# ES 相對 ED 的心肌體積變化 (%) 正常範圍。超出 → WARN
# 依據：ACDC 100 例醫師標註，ES 心肌體積平均比 ED 大 14.3%（SD 10.8，92/100 例 ES > ED；
#      短軸 2D 標註在收縮期壁增厚時邊界體素增加所致），mean ± 2SD ≈ −7% ~ +36%，取 −10% ~ +40%。
MYO_ES_VS_ED_RANGE_PCT = (-10.0, 40.0)
SPACING_TOL_MM = 1e-3

NII_EXT = (".nii", ".nii.gz")
MASK_NAME_RE = re.compile(r"_(gt|pred|seg|mask|label)\.nii(\.gz)?$", re.I)
FRAME_RE = re.compile(r"frame(\d+)", re.I)
ACDC_ID_RE = re.compile(r"(patient\d{3})", re.I)

SOURCE_TEXT = {
    "gt":      "醫師標註遮罩 (GT)",
    "pred":    "U-Net 預測遮罩",
    "unknown": "未標示來源之遮罩",
}

BASE = os.path.dirname(os.path.abspath(__file__))
# 模組二既有的 17 節段輸出（由 模組三_輸出轉接.py 產生的 JSON）可能放的位置
REGIONAL_JSON_DIRS = [
    os.path.join(BASE, "json輸出"),
    os.path.join(BASE, "..", "..", "模組三_臨床指標", "json輸出"),   # 從 webapp 呼叫時
    os.path.join(BASE, "..", "模組三_臨床指標", "json輸出"),
]


class Module3InputError(Exception):
    """輸入不足或格式不對（例如只有影像沒有遮罩）。模組六據此退回樁資料。"""


# ==============================================================================
# §2  讀檔
# ==============================================================================

def _require_nibabel():
    if nib is None:
        raise ImportError("需要 nibabel：pip install nibabel")


def read_info_cfg(path):
    """讀 ACDC Info.cfg → {'ED':1, 'ES':12, 'Height':184.0, 'Weight':95.0, 'Group':'DCM', 'NbFrame':30}"""
    info = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = (s.strip() for s in line.split(":", 1))
            if k in ("ED", "ES", "NbFrame"):
                info[k] = int(float(v))
            elif k in ("Height", "Weight"):
                info[k] = float(v)
            else:
                info[k] = v
    return info


def load_mask(path):
    """回傳 (label_map[int16, 3D], spacing_mm(tuple of 3))。"""
    _require_nibabel()
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise Module3InputError(f"{os.path.basename(path)} 不是 3D 遮罩（維度 {data.shape}）")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return np.rint(data).astype(np.int16), spacing


def _looks_like_label_map(path):
    """檔名沒有 _gt/_pred 時，用內容判斷：3D 且數值只有 0–3。"""
    _require_nibabel()
    try:
        img = nib.load(path)
        if len(img.shape) not in (3,) and not (len(img.shape) == 4 and img.shape[3] == 1):
            return False
        data = np.asanyarray(img.dataobj)
        if not np.allclose(data, np.rint(data)):
            return False
        vals = set(np.unique(np.rint(data)).astype(int).tolist())
        return vals <= {0, 1, 2, 3} and len(vals) >= 2
    except Exception:
        return False


def _mask_source(path):
    m = MASK_NAME_RE.search(os.path.basename(path))
    if not m:
        return "unknown"
    tag = m.group(1).lower()
    return "gt" if tag == "gt" else ("pred" if tag in ("pred", "seg") else "unknown")


def _frame_no(path):
    m = FRAME_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _acdc_id(paths):
    for p in paths:
        m = ACDC_ID_RE.search(os.path.basename(p))
        if m:
            return m.group(1).lower()
    return None


def find_case_inputs(case_dir, source="auto"):
    """
    在資料夾（含 images/ 子資料夾）中找出 ED / ES 遮罩。
    source: 'auto'（有預測就用預測，否則用 GT）| 'gt' | 'pred'
    回傳 dict：ed_path, es_path, source, phase_method, info, acdc_id
    """
    dirs = [case_dir, os.path.join(case_dir, "images")]
    files, info = [], None
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if name.lower() == "info.cfg" and info is None:
                info = read_info_cfg(p)
            elif name.lower().endswith(NII_EXT) and "_4d" not in name.lower():
                files.append(p)

    masks = [p for p in files if MASK_NAME_RE.search(os.path.basename(p))]
    if not masks:                                # 檔名看不出來 → 看內容
        masks = [p for p in files if _looks_like_label_map(p)]
    if not masks:
        raise Module3InputError("找不到分割遮罩（目前只有影像；需模組一輸出或 _gt 遮罩）")

    by_src = {}
    for p in masks:
        by_src.setdefault(_mask_source(p), []).append(p)
    if source == "auto":
        src = next(s for s in ("pred", "gt", "unknown") if s in by_src)
    else:
        if source not in by_src:
            raise Module3InputError(f"找不到來源為 {source} 的遮罩")
        src = source
    cand = by_src[src]
    if len(cand) < 2:
        raise Module3InputError("需要 ED 與 ES 兩個時相的遮罩，目前只有 1 個")

    ed = es = None
    method = None
    if info and "ED" in info and "ES" in info:
        fm = {_frame_no(p): p for p in cand}
        ed, es = fm.get(info["ED"]), fm.get(info["ES"])
        if ed and es:
            method = "Info.cfg"
    if not method:                               # 生理定義：LV 容積最大＝ED、最小＝ES
        vols = []
        for p in cand:
            m, sp = load_mask(p)
            vols.append((np.count_nonzero(m == LABEL["lv"]) * np.prod(sp), p))
        vols.sort()
        es, ed = vols[0][1], vols[-1][1]
        method = "LV 容積最大者為 ED、最小者為 ES（無 Info.cfg）"

    return {"ed_path": ed, "es_path": es, "source": src, "phase_method": method,
            "info": info, "acdc_id": _acdc_id(cand)}


# ==============================================================================
# §3  核心計算
# ==============================================================================

def phase_volumes(mask, spacing):
    """單一時相：各結構體素數與體積 (mL)。"""
    vox_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
    out = {"voxel_ml": vox_ml}
    for k, lab in LABEL.items():
        n = int(np.count_nonzero(mask == lab))
        out[f"{k}_voxels"] = n
        out[f"{k}_ml"] = n * vox_ml
    out["lv_slices"] = int(np.count_nonzero((mask == LABEL["lv"]).any(axis=(0, 1))))
    out["n_slices"] = int(mask.shape[2])
    return out


def _ef(edv, esv):
    if edv is None or esv is None or edv <= 0:
        return None, None
    sv = edv - esv
    return sv, sv / edv * 100.0


def compute_from_arrays(ed_mask, es_mask, ed_spacing, es_spacing, digits=1):
    """
    純計算（不碰檔案）。digits=None 時不四捨五入（驗證用）。
    回傳 (metrics_core, qc)
    """
    ed = phase_volumes(ed_mask, ed_spacing)
    es = phase_volumes(es_mask, es_spacing)

    def nz(v, n):            # 體素數為 0 → 該結構沒分割到 → None（不是 0 mL）
        return v if n > 0 else None

    lv_edv = nz(ed["lv_ml"], ed["lv_voxels"])
    lv_esv = nz(es["lv_ml"], es["lv_voxels"])
    rv_edv = nz(ed["rv_ml"], ed["rv_voxels"])
    rv_esv = nz(es["rv_ml"], es["rv_voxels"])
    myo_ed = nz(ed["myo_ml"], ed["myo_voxels"])
    myo_es = nz(es["myo_ml"], es["myo_voxels"])

    lv_sv, lv_ef = _ef(lv_edv, lv_esv)
    rv_sv, rv_ef = _ef(rv_edv, rv_esv)
    mass_ed = None if myo_ed is None else myo_ed * MYO_DENSITY_G_PER_ML
    mass_es = None if myo_es is None else myo_es * MYO_DENSITY_G_PER_ML

    r = (lambda x: x) if digits is None else (lambda x: None if x is None else round(x, digits))
    core = {
        "ef": r(lv_ef),
        "lv_edv": r(lv_edv), "lv_esv": r(lv_esv), "lv_sv": r(lv_sv),
        "rv_edv": r(rv_edv), "rv_esv": r(rv_esv), "rv_sv": r(rv_sv), "rv_ef": r(rv_ef),
        "myocardial_mass": r(mass_ed),
        "myocardial_mass_es": r(mass_es),
    }

    # ---- 品質檢查 ----
    flags = []
    def flag(level, code, msg):
        flags.append({"level": level, "code": code, "message": msg})

    if any(abs(a - b) > SPACING_TOL_MM for a, b in zip(ed_spacing, es_spacing)):
        flag("WARN", "SPACING_MISMATCH", f"ED/ES spacing 不同：{ed_spacing} vs {es_spacing}")
    if ed_mask.shape != es_mask.shape:
        flag("WARN", "SHAPE_MISMATCH", f"ED/ES 影像尺寸不同：{ed_mask.shape} vs {es_mask.shape}")
    for name, n_ed, n_es in (("LV", ed["lv_voxels"], es["lv_voxels"]),
                             ("RV", ed["rv_voxels"], es["rv_voxels"]),
                             ("MYO", ed["myo_voxels"], es["myo_voxels"])):
        if n_ed == 0 or n_es == 0:
            flag("FAIL", f"{name}_EMPTY", f"{name} 在 {'ED' if n_ed == 0 else 'ES'} 沒有任何體素，相關指標不輸出")
    if lv_edv and lv_esv and lv_esv >= lv_edv:
        flag("FAIL", "LV_ESV_GE_EDV", "LV ESV ≥ EDV，ED/ES 可能顛倒或分割錯誤")
    if rv_edv and rv_esv and rv_esv >= rv_edv:
        flag("FAIL", "RV_ESV_GE_EDV", "RV ESV ≥ EDV，ED/ES 可能顛倒或分割錯誤")
    myo_change = None
    if myo_ed and myo_es:
        myo_change = (myo_es - myo_ed) / myo_ed * 100.0
        lo, hi = MYO_ES_VS_ED_RANGE_PCT
        if not (lo <= myo_change <= hi):
            flag("WARN", "MYO_ED_ES_DIFF",
                 f"ES 心肌體積較 ED {myo_change:+.1f}%，超出 ACDC 標註的正常範圍 {lo:+.0f}%～{hi:+.0f}%，分割邊界可能不穩")

    status = "FAIL" if any(f["level"] == "FAIL" for f in flags) else \
             ("WARN" if flags else "PASS")
    qc = {
        "status": status,
        "flags": flags,
        "myo_es_vs_ed_pct": None if myo_change is None else round(myo_change, 1),
        "ed": {k: ed[k] for k in ("lv_voxels", "rv_voxels", "myo_voxels", "lv_slices", "n_slices")},
        "es": {k: es[k] for k in ("lv_voxels", "rv_voxels", "myo_voxels", "lv_slices", "n_slices")},
    }
    return core, qc


def compute_from_files(ed_path, es_path, source="unknown", phase_method="指定",
                       info=None, acdc_id=None, digits=1):
    ed_mask, ed_sp = load_mask(ed_path)
    es_mask, es_sp = load_mask(es_path)
    core, qc = compute_from_arrays(ed_mask, es_mask, ed_sp, es_sp, digits=digits)

    meta = {
        "source_module": "module3",
        "version": VERSION,
        "segmentation_source": SOURCE_TEXT.get(source, SOURCE_TEXT["unknown"]),
        "segmentation_source_code": source,
        "acdc_id": acdc_id,
        "ed_file": os.path.basename(ed_path),
        "es_file": os.path.basename(es_path),
        "ed_frame": _frame_no(ed_path),
        "es_frame": _frame_no(es_path),
        "phase_method": phase_method,
        "voxel_spacing_mm": [round(s, 4) for s in ed_sp],
        "voxel_volume_mm3": round(float(np.prod(ed_sp)), 4),
        "conventions": {
            "labels": "0=背景, 1=RV, 2=MYO, 3=LV（ACDC）",
            "papillary": "blood_pool（ACDC 標註：乳頭肌計入左心室腔）",
            "mass": f"{MASS_PHASE} 心肌體積 × {MYO_DENSITY_G_PER_ML} g/mL",
            "spacing": "原始 NIfTI 標頭（未重採樣）",
        },
        "note": "全域指標由本模組計算；17 節段壁厚屬模組二",
    }
    if info:
        # ACDC 附的真實身高體重（給模組六參考；Group 是資料集標註診斷，不得當作系統輸出）
        meta["acdc_info"] = {k: info.get(k) for k in ("Height", "Weight", "ED", "ES", "NbFrame")}

    metrics = {"_meta": meta, **core,
               "units": {"ef": "%", "volume": "ml", "mass": "g", "thickness": "mm"},
               "qc": qc}
    return metrics


def compute(case_dir, source="auto", digits=1):
    """★ 模組六呼叫入口：給一個資料夾，回傳 metrics dict。輸入不足時丟 Module3InputError。"""
    f = find_case_inputs(case_dir, source=source)
    return compute_from_files(f["ed_path"], f["es_path"], source=f["source"],
                              phase_method=f["phase_method"], info=f["info"],
                              acdc_id=f["acdc_id"], digits=digits)


def compute_acdc_patient(acdc_root, patient_id, source="gt", digits=1):
    """ACDC 標準資料夾結構：<root>/patient001/{Info.cfg, patient001_frame01_gt.nii.gz, ...}"""
    return compute(os.path.join(acdc_root, patient_id), source=source, digits=digits)


# ==============================================================================
# §4  併入既有的 17 節段輸出（json輸出 資料夾）
# ==============================================================================

REGIONAL_KEYS = ("wall_thickness_ed_mean_mm", "wall_thickness_ed_max_mm",
                 "wall_thickness_es_mean_mm", "wall_thickening_pct_mean", "regional")


def attach_regional(metrics, acdc_id=None):
    """依 ACDC 病例號，從 json輸出/<id>_metrics.json 取 regional 區塊併入。找不到就原樣回傳。"""
    pid = acdc_id or (metrics.get("_meta") or {}).get("acdc_id")
    if not pid:
        return metrics
    for d in REGIONAL_JSON_DIRS:
        fp = os.path.normpath(os.path.join(d, f"{pid}_metrics.json"))
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                old = json.load(f)
            for k in REGIONAL_KEYS:
                if k in old:
                    metrics[k] = old[k]
            metrics["_meta"]["regional_from"] = "模組二既有輸出（gt_regional_phenotypes.csv，醫師標註遮罩）"
            break
    return metrics


# ==============================================================================
# §5  自我測試（合成遮罩，答案可以手算）
# ==============================================================================

def selftest():
    _require_nibabel()
    sp = (1.5625, 1.5625, 10.0)                 # ACDC patient001 的 spacing
    vml = sp[0] * sp[1] * sp[2] / 1000.0        # 0.0244140625 mL

    def make(lv, myo, rv, shape=(80, 80, 10)):
        m = np.zeros(shape, np.int16).reshape(-1)
        i = 0
        for lab, n in ((3, lv), (2, myo), (1, rv)):
            m[i:i + n] = lab
            i += n
        return m.reshape(shape)

    ed = make(lv=12104, myo=6728, rv=5000)      # LV、MYO 體素數取自原始 repo 的 patient001 GT 反推
    es = make(lv=9241, myo=6700, rv=2500)
    exp = {
        "lv_edv": 12104 * vml, "lv_esv": 9241 * vml,
        "ef": (12104 - 9241) / 12104 * 100,
        "myocardial_mass": 6728 * vml * 1.05,
        "rv_edv": 5000 * vml, "rv_esv": 2500 * vml, "rv_ef": 50.0,
    }
    lee = {"lv_edv": 295.5078125, "lv_esv": 225.6103515625, "ef": 23.65333773959022,
           "myocardial_mass": 172.470703125}

    ok = True
    with tempfile.TemporaryDirectory() as td:
        aff = np.diag(list(sp) + [1.0])
        for frame, arr in ((1, ed), (12, es)):
            img = nib.Nifti1Image(arr, aff)
            img.header.set_zooms(sp)
            nib.save(img, os.path.join(td, f"patient001_frame{frame:02d}_gt.nii.gz"))
        # 1) 有 Info.cfg
        with open(os.path.join(td, "Info.cfg"), "w") as f:
            f.write("ED: 1\nES: 12\nGroup: DCM\nHeight: 184.0\nNbFrame: 30\nWeight: 95.0\n")
        m = compute(td, digits=None)
        print("[1] Info.cfg 判定時相：", m["_meta"]["phase_method"])
        for k, v in exp.items():
            good = abs(m[k] - v) < 1e-9
            ok &= good
            print(f"    {k:16s} 算得 {m[k]:10.4f}  應為 {v:10.4f}  {'OK' if good else '✗'}")
        for k, v in lee.items():
            good = abs(m[k] - v) < 1e-6
            ok &= good
            print(f"    對照原始 repo CSV {k:16s} {m[k]:.6f} vs {v:.6f}  {'OK' if good else '✗'}")
        # 2) 沒有 Info.cfg → 用 LV 容積判定
        os.remove(os.path.join(td, "Info.cfg"))
        m2 = compute(td, digits=None)
        good = m2["_meta"]["ed_frame"] == 1 and m2["_meta"]["es_frame"] == 12
        ok &= good
        print("[2] 無 Info.cfg：", m2["_meta"]["phase_method"], "→", "OK" if good else "✗")
        # 3) 只有影像 → 應丟 Module3InputError
        for p in glob.glob(os.path.join(td, "*_gt.nii.gz")):
            os.remove(p)
        img = nib.Nifti1Image(np.random.rand(80, 80, 10).astype(np.float32), aff)
        nib.save(img, os.path.join(td, "patient001_frame01.nii.gz"))
        try:
            compute(td)
            print("[3] 只有影像：沒有報錯 ✗"); ok = False
        except Module3InputError as e:
            print("[3] 只有影像 → Module3InputError：", e, "OK")
    print("\n自我測試", "全部通過 ✅" if ok else "有失敗 ❌")
    return ok


# ==============================================================================
# §6  指令列
# ==============================================================================

CSV_COLS = ["patient_id", "source", "ed_frame", "es_frame",
            "lv_edv", "lv_esv", "lv_sv", "ef",
            "rv_edv", "rv_esv", "rv_sv", "rv_ef",
            "myocardial_mass", "myocardial_mass_es", "qc_status", "qc_flags",
            "spacing_x", "spacing_y", "spacing_z"]


def _row(pid, m):
    meta, qc = m["_meta"], m["qc"]
    sp = meta["voxel_spacing_mm"]
    row = {"patient_id": pid, "source": meta["segmentation_source_code"],
           "ed_frame": meta["ed_frame"], "es_frame": meta["es_frame"],
           "qc_status": qc["status"], "qc_flags": ";".join(f["code"] for f in qc["flags"]),
           "spacing_x": sp[0], "spacing_y": sp[1], "spacing_z": sp[2]}
    for k in CSV_COLS:
        if k not in row:
            row[k] = m.get(k)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description="模組三 臨床指標計算")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--case-dir")
    ap.add_argument("--acdc-root")
    ap.add_argument("--patient")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", choices=["auto", "gt", "pred"], default="auto")
    ap.add_argument("--csv", help="--all 時輸出的 CSV 路徑")
    ap.add_argument("--json", help="單一病例時輸出的 JSON 路徑")
    ap.add_argument("--with-regional", action="store_true", help="掛上模組二既有的 17 節段輸出")
    a = ap.parse_args(argv)

    if a.selftest:
        sys.exit(0 if selftest() else 1)

    if a.case_dir or (a.acdc_root and a.patient):
        d = a.case_dir or os.path.join(a.acdc_root, a.patient)
        m = compute(d, source=a.source)
        if a.with_regional:
            attach_regional(m)
        text = json.dumps(m, ensure_ascii=False, indent=2)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                f.write(text)
            print("已輸出", a.json)
        else:
            print(text)
        return

    if a.acdc_root and a.all:
        pids = sorted(p for p in os.listdir(a.acdc_root)
                      if ACDC_ID_RE.fullmatch(p) and os.path.isdir(os.path.join(a.acdc_root, p)))
        rows = []
        for pid in pids:
            try:
                m = compute_acdc_patient(a.acdc_root, pid, source=a.source, digits=4)
                rows.append(_row(pid, m))
                print(f"  {pid}  EF {m['ef']:6.2f}%  RVEF {m['rv_ef'] if m['rv_ef'] is not None else float('nan'):6.2f}%  QC {m['qc']['status']}")
            except Exception as e:
                print(f"  {pid}  [略過] {e}")
        out = a.csv or "模組三_全資料集指標.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLS)
            w.writeheader()
            w.writerows(rows)
        print(f"\n完成 {len(rows)}/{len(pids)} 例 → {out}")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
