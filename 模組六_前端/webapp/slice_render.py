# -*- coding: utf-8 -*-
"""
================================================================================
 模組六 — 切片影像產生（slice_render.py）
================================================================================
 MRI 不在瀏覽器裡解析：後端用 Python 把每個時相（ED / ES）的每一層切片輸出成 PNG，
 前端只負責換圖。每層兩張：
     {ED|ES}_s{NN}_m.png   疊上分割遮罩
     {ED|ES}_s{NN}_n.png   純影像（前端「遮罩：隱藏」時用）
 同時寫出 index.json，前端靠它知道有幾層、幀號、遮罩來源。

 找檔案的方式與模組三一致：直接呼叫 m3.find_case_inputs()，所以
 「哪個是 ED、哪個是 ES、遮罩是 GT 還是預測」只有一份判斷邏輯。
 影像檔 = 遮罩檔名去掉 _gt / _pred / _seg 之後的同名檔。
================================================================================
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")                       # 沒有視窗環境也能畫（伺服器用）
import threading
import matplotlib.colors as mcolors
from matplotlib.figure import Figure        # 不用 pyplot，避免多執行緒共用全域狀態
import numpy as np

_RENDER_LOCK = threading.Lock()

_M3_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "..", "模組三_臨床指標"))
if _M3_DIR not in sys.path:
    sys.path.insert(0, _M3_DIR)
import module3_metrics as m3                # noqa: E402  只呼叫，不修改

import nibabel as nib                       # noqa: E402

COLORS = {1: "#f2c14e", 2: "#3fbf7f", 3: "#e5484d"}   # 1 右心室、2 心肌、3 左心室腔（與 theme.css 一致）
ALPHA = 0.28
SOURCE_TEXT = {"gt": "醫師標註 GT", "pred": "U-Net 預測", "unknown": "來源未標示"}


class SliceRenderError(Exception):
    pass


def _find_image_for_mask(mask_path, case_dir):
    """遮罩 patient001_frame01_gt.nii.gz → 影像 patient001_frame01.nii.gz；找不到回 None。"""
    name = os.path.basename(mask_path)
    m = m3.MASK_NAME_RE.search(name)
    if not m:
        return None
    stem = name[:m.start()]
    for d in (case_dir, os.path.join(case_dir, "images")):
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(d, stem + ext)
            if os.path.exists(p):
                return p
    return None


def _load(path):
    img = nib.load(path)
    return np.asanyarray(img.dataobj), img.header.get_zooms()


FOV_MM = 160.0        # 固定視野（mm）；與「左心室範圍 × 2.5」取較大者
LV_SCALE = 2.5


def _compute_crop(masks, spacing_xy, shape_xy):
    """
    以左心室（標籤 3）的 ED+ES 合併範圍決定「一個」裁切框，所有切片、兩個時相共用。
    座標用原始 NIfTI 的體素索引（第 0 軸 i、第 1 軸 j）。回傳 dict 或 None（沒有左心室就不裁切）。
    """
    lv = np.zeros(shape_xy, dtype=bool)
    for m in masks:
        lv |= (m == LABEL_LV).any(axis=2)
    if not lv.any():
        return None
    ii, jj = np.nonzero(lv)
    ci, cj = ii.mean(), jj.mean()                       # 重心
    extent = max(ii.max() - ii.min() + 1, jj.max() - jj.min() + 1)
    size = max(LV_SCALE * extent, FOV_MM / float(spacing_xy))
    size = int(round(min(size, shape_xy[0], shape_xy[1])))   # 不超過影像，不補黑邊
    i0 = int(round(ci - size / 2.0)); j0 = int(round(cj - size / 2.0))
    i0 = min(max(i0, 0), shape_xy[0] - size)            # 碰到邊界就往內收
    j0 = min(max(j0, 0), shape_xy[1] - size)
    return {"i0": i0, "i1": i0 + size, "j0": j0, "j1": j0 + size, "size_px": size}


LABEL_LV = 3


def _render_png(a, g, out_path, with_mask, crop=None):
    """
    a：影像（已轉置，2D，可為 None）；g：遮罩（已轉置，2D）。
    crop：_compute_crop 的結果；灰階視窗用「整層」的百分位數，裁切只影響取景。
    輸出 512x512 黑底、無座標軸、無白邊。
    """
    if a is not None:
        lo, hi = np.percentile(a, 1), np.percentile(a, 99.5)
        if hi <= lo:
            hi = lo + 1
    if crop:                                  # 轉置後：列＝j、欄＝i
        sl = (slice(crop["j0"], crop["j1"]), slice(crop["i0"], crop["i1"]))
        g = g[sl]
        a = a[sl] if a is not None else None
    # 用 Figure 物件（不經 pyplot 的全域狀態）＋鎖。
    # pyplot 的「目前圖」是全域共用的，Flask 開發伺服器預設多執行緒，兩個請求同時畫圖可能畫到對方的圖上。
    with _RENDER_LOCK:
        fig = Figure(figsize=(4, 4), dpi=128)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        if a is not None:
            ax.imshow(a, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        else:
            ax.imshow(np.zeros(g.shape), cmap="gray", vmin=0, vmax=1)
        if with_mask:
            for label, color in COLORS.items():
                m = (g == label).astype(float)
                if not m.any():
                    continue
                overlay = np.zeros(m.shape + (4,))
                overlay[..., :3] = mcolors.to_rgb(color)
                overlay[..., 3] = m * ALPHA
                ax.imshow(overlay, interpolation="nearest")
                ax.contour(m, levels=[0.5], colors=[color], linewidths=1.4)
        fig.savefig(out_path, facecolor="black")


def _list_nii(case_dir):
    """case_dir 與 case_dir\\images 內所有 .nii / .nii.gz（排除遮罩檔名）。"""
    out = []
    for d in (case_dir, os.path.join(case_dir, "images")):
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(m3.NII_EXT) and not m3.MASK_NAME_RE.search(name):
                out.append(os.path.join(d, name))
    return out


def _read_cfg(case_dir):
    for d in (case_dir, os.path.join(case_dir, "images")):
        p = os.path.join(d, "Info.cfg")
        if os.path.exists(p):
            try:
                return m3.read_info_cfg(p)
            except (OSError, ValueError):
                return None
    return None


def _load_volume(path, t=None):
    """讀 3D 影像（t=None）或 4D 影像的第 t 幀（0 起算），回傳 3D ndarray 與 zooms。"""
    try:
        img = nib.load(path)
        shape = img.shape
        if len(shape) == 4:
            idx = 0 if t is None else t
            if idx >= shape[3]:
                raise SliceRenderError(f"4D 影像只有 {shape[3]} 幀，沒有第 {idx + 1} 幀")
            vol = np.asanyarray(img.dataobj[..., idx])
        elif len(shape) == 3:
            vol = np.asanyarray(img.dataobj)
        else:
            raise SliceRenderError(f"影像維度不支援：{shape}")
        return vol.astype(float), img.header.get_zooms()
    except SliceRenderError:
        raise
    except Exception as e:                      # noqa: BLE001 — 檔案損毀、不是 NIfTI 等
        raise SliceRenderError(f"影像檔無法讀取或已損毀（{os.path.basename(path)}）")   # 不回傳例外全文，避免洩漏伺服器路徑


def _render_images_only(case_dir, case_id):
    """
    沒有遮罩時的備援：只輸出純影像切片 {phase}_sNN_n.png。
    影像來源優先順序：frameXX 的 3D 影像 → 4D 影像（*_4d.nii.gz）。
    時相：有 Info.cfg → ED / ES 兩個；沒有 → 只輸出第 1 幀，key 為 "F1"，不猜 ED / ES。
    不裁切（沒有左心室可以當中心），預設停在中間層。
    """
    files = _list_nii(case_dir)
    four_d = [p for p in files if "_4d" in os.path.basename(p).lower()]
    frames = sorted([p for p in files if p not in four_d],
                    key=lambda p: (m3._frame_no(p) is None, m3._frame_no(p) or 0, p))
    by_frame = {m3._frame_no(p): p for p in frames if m3._frame_no(p) is not None}
    if not frames and not four_d:
        raise SliceRenderError("找不到可顯示的影像")

    info = _read_cfg(case_dir)
    wanted = []                                  # [(phase_key, frame_no 或 None)]
    determined = bool(info and "ED" in info and "ES" in info)
    if determined:
        wanted = [("ED", info["ED"]), ("ES", info["ES"])]
    else:
        first = next(iter(sorted(k for k in by_frame)), None)
        wanted = [("F1", first if first is not None else 1)]

    volumes, image_source = {}, None
    for key, fno in wanted:
        if fno in by_frame:                      # 優先：該幀的 3D 影像
            vol, zooms = _load_volume(by_frame[fno]); image_source = image_source or "frame"
        elif four_d:                             # 退而求其次：4D 的第 fno 幀
            vol, zooms = _load_volume(four_d[0], t=fno - 1); image_source = image_source or "4d"
        elif not determined and frames:          # 沒有 Info.cfg、檔名看不出幀號：取第一個檔
            vol, zooms = _load_volume(frames[0]); image_source = "frame"
        else:
            continue
        volumes[key] = (fno, vol, zooms)
    if not volumes:
        raise SliceRenderError("找不到對應時相的影像")

    out_dir = os.path.join(case_dir, "slices")
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.png")):
        os.remove(old)

    phases, thickness = {}, None
    for key, (fno, vol, zooms) in volumes.items():
        n = vol.shape[2]
        for z in range(n):
            a = vol[:, :, z].T                       # 轉置：與有遮罩時一致
            _render_png(a, np.zeros(a.shape), os.path.join(out_dir, f"{key}_s{z + 1:02d}_n.png"),
                        with_mask=False, crop=None)
        phases[key] = {"frame": fno, "n_slices": int(n)}
        if len(zooms) > 2:
            thickness = float(zooms[2])

    n_first = next(iter(phases.values()))["n_slices"]
    index = {
        "mask_source": None,
        "mask_source_text": "未分割影像",
        "phases": phases,
        "phase_determined": determined,       # False：沒有 Info.cfg，只有第 1 幀，未判定 ED / ES
        "pattern": f"/static/cases/{case_id}/slices/{{phase}}_s{{nn}}_{{m|n}}.png",
        "has_image": True,
        "has_mask": False,                    # 只有 _n.png，沒有 _m.png
        "image_source": image_source,
        "slice_thickness_mm": round(thickness, 2) if thickness else None,
        "default_slice": (n_first + 1) // 2,  # ceil(N/2)
        "crop": None,
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index


def render_case_slices(case_dir, case_id=None):
    """
    產生整個病例的切片 PNG 與 index.json，回傳 index 的 dict。
    沒有遮罩 → 丟 SliceRenderError（呼叫端決定要不要當作失敗）。
    """
    case_id = case_id or os.path.basename(os.path.normpath(case_dir))
    try:
        found = m3.find_case_inputs(case_dir)
    except m3.Module3InputError:
        # 沒有遮罩：改用上傳的原始影像產生「純影像」切片（只有 _n.png）
        return _render_images_only(case_dir, case_id)

    out_dir = os.path.join(case_dir, "slices")
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "*.png")):      # 避免上一次的殘檔混進來
        os.remove(old)

    # 先把兩個時相的遮罩與影像都讀進來，才能算出共用的裁切框與預設切片
    loaded, has_image, thickness, spacing_xy = {}, True, None, 1.0
    for phase, mask_path in (("ED", found["ed_path"]), ("ES", found["es_path"])):
        mask, spacing = _load(mask_path)
        if mask.ndim == 4:
            mask = mask[..., 0]
        img_path = _find_image_for_mask(mask_path, case_dir)
        img = None
        if img_path:
            img, _ = _load(img_path)
            if img.ndim == 4:
                img = img[..., 0]
            if img.shape != mask.shape:      # 尺寸對不上就不要硬疊
                img = None
        if img is None:
            has_image = False
        else:
            img = img.astype(float)
        if len(spacing) > 2:
            thickness = float(spacing[2])
        spacing_xy = float(spacing[0]) or 1.0
        loaded[phase] = (mask_path, mask, img)

    ed_mask = loaded["ED"][1]
    shape_xy = ed_mask.shape[:2]
    if loaded["ES"][1].shape[:2] != shape_xy:
        raise SliceRenderError("ED 與 ES 遮罩尺寸不同")
    crop = _compute_crop([loaded["ED"][1], loaded["ES"][1]], spacing_xy, shape_xy)

    # 預設切片：ED 時相左心室腔面積最大的那一層（1 起算）；沒有左心室就取中間層
    n_ed = ed_mask.shape[2]
    lv_area = [int((ed_mask[:, :, z] == LABEL_LV).sum()) for z in range(n_ed)]
    default_slice = int(np.argmax(lv_area)) + 1 if max(lv_area) > 0 else (n_ed + 1) // 2

    phases = {}
    for phase, (mask_path, mask, img) in loaded.items():
        n = mask.shape[2]
        for z in range(n):
            g = mask[:, :, z].T                       # 轉置：右心室出現在畫面左側
            a = img[:, :, z].T if img is not None else None
            for with_mask in (False, True):
                name = f"{phase}_s{z + 1:02d}_{'m' if with_mask else 'n'}.png"
                _render_png(a, g, os.path.join(out_dir, name), with_mask, crop)
        phases[phase] = {"frame": m3._frame_no(mask_path), "n_slices": int(n)}

    index = {
        "mask_source": found["source"],
        "mask_source_text": SOURCE_TEXT.get(found["source"], "來源未標示"),
        "phases": phases,
        "pattern": f"/static/cases/{case_id}/slices/{{phase}}_s{{nn}}_{{m|n}}.png",
        "has_image": has_image,
        "has_mask": True,
        "slice_thickness_mm": round(thickness, 2) if thickness else None,
        "default_slice": default_slice,
        # 裁切框（原始 NIfTI 體素索引，i＝第 0 軸、j＝第 1 軸；半開區間）。沒有左心室遮罩時為 null
        "crop": crop,
    }
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index
