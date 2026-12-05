# -*- coding: utf-8 -*-
"""
疾病分類子程序
================================================================================
為什麼要用子程序：原始 repo 的 real_patient_pipeline.load_core() 規定「乾淨程序」——
同一個程序裡不能已經載入過別的 mri_research 實作，而 webapp 的 integration.py 已經載入
portable_metrics（也會註冊 mri_research）。所以每次分類另開一個全新的 Python 程序。

本檔只「呼叫」原始 repo 的函式，不自己組特徵：
  - 遮罩來源 GT   → rpp.measure_patient（和原始訓練流程同一條路，ACDC pixdim 毫米格點）
  - 遮罩來源 pred → rpp.normalize_acdc_grid ＋ unet_pipeline.measure_prediction_pair
  - 載入模型      → core.models.load_model(trusted=True, expected_sha256=…)
  - 預測          → core.inference.predict_case
原始 repo 一律不修改（由父程序設 PYTHONDONTWRITEBYTECODE=1、MPLCONFIGDIR 指向暫存區）。

用法（由 integration.run_classification 呼叫）：
    python -P -B classify_worker.py <request.json> <result.json>
任何失敗都寫成 {"ok": false, "error": "..."}，不丟到畫面上。
================================================================================
"""
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")


def _measure_gt(rpp, req, tmp):
    """GT 遮罩：在暫存資料夾組成 ACDC 病患結構，直接呼叫原始 repo 的 measure_patient。"""
    pid = req["case_id"]
    ed, es = int(req["ed_frame"]), int(req["es_frame"])
    d = tmp / "patients" / pid
    d.mkdir(parents=True)
    for phase, n in (("ed", ed), ("es", es)):
        shutil.copyfile(req[phase + "_image"], d / f"{pid}_frame{n:02d}.nii.gz")
        shutil.copyfile(req[phase + "_mask"], d / f"{pid}_frame{n:02d}_gt.nii.gz")
    lines = [f"ED: {ed}", f"ES: {es}", f"NbFrame: {max(ed, es)}"]
    if req.get("height_cm") is not None:
        lines.append(f"Height: {float(req['height_cm'])}")
    if req.get("weight_kg") is not None:
        lines.append(f"Weight: {float(req['weight_kg'])}")
    (d / "Info.cfg").write_text("\n".join(lines) + "\n", encoding="utf-8")
    case, _manifest = rpp.measure_patient(d, "webapp", aha_output=None, acdc_missing_units_mm=True,
                                          acdc_pixdim_grid=True, geometry_output=tmp / "geometry")
    return case


def _measure_pred(rpp, req, tmp):
    """U-Net 預測遮罩：照原始 repo unet_pipeline 的做法（毫米格點 → measure_prediction_pair）。"""
    from unet_segmentation.unet_pipeline import measure_prediction_pair      # 原始 repo（需要 torch）
    core = rpp.load_core()
    identity = rpp.code_identity()
    pid = req["case_id"]
    paths = {"ed_image": Path(req["ed_image"]), "ed_mask": Path(req["ed_mask"]),
             "es_image": Path(req["es_image"]), "es_mask": Path(req["es_mask"])}
    derived, _records, resolution = rpp.normalize_acdc_grid(SimpleNamespace(name=pid), paths, tmp / "geometry")
    masks_sha = {k: rpp.sha256(paths[k]) for k in ("ed_mask", "es_mask")}
    # 原始 repo 的 inverse_transform_id 是它自己的 U-Net 轉換紀錄的雜湊；網頁版的推論由 UNetPredictor.predict
    # 直接還原到原格點，沒有保留同格式紀錄，所以這裡改記「checkpoint 雜湊＋兩個預測遮罩雜湊」，並在 provenance 標明。
    transform_id = core.contracts.digest({"producer": "webapp_integration_UNetPredictor.predict_restores_original_grid",
                                          "checkpoint_sha256": req["unet_sha256"], "mask_sha256": masks_sha})
    context = {"case_id": pid, "phase_policy": "dataset_shared_ED_ES",
               "ed_frame": int(req["ed_frame"]), "es_frame": int(req["es_frame"]),
               "height_cm": req.get("height_cm"), "weight_kg": req.get("weight_kg"),
               "core_version": identity["core_version"], "feature_config_hash": identity["feature_config_hash"],
               "source_split": "webapp", "physical_grid_resolution": resolution}
    case = measure_prediction_pair(
        context, {"ed": derived["ed_image"], "es": derived["es_image"]},
        {"ed": derived["ed_mask"], "es": derived["es_mask"]},
        inverse_transform_id=transform_id, checkpoint_sha256=req["unet_sha256"],
        model_label="unet_v2", cohort_verified=False, aha_output=None)
    return case


def main():
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = sys.argv[2]
    tmp = Path(tempfile.mkdtemp(prefix="cls_worker_"))
    try:
        import clinical_metrics.real_patient_pipeline as rpp          # 原始 repo
        core = rpp.load_core()                                         # 必須是第一個載入 mri_research 的程序
        case = _measure_pred(rpp, req, tmp) if req["mask_source"] == "pred" else _measure_gt(rpp, req, tmp)
        model = core.models.load_model(req["model_dir"], trusted=True, expected_sha256=req["model_sha256"])
        pred = core.inference.predict_case(case, [model])
        wanted = model.metadata.get("feature_names", [])
        _write(out, {
            "ok": True, "prediction": pred,
            "case": {"qc": case["qc"], "provenance_source": case["provenance"]["source"],
                     "features": {n: (case["features"].get(n) or {}).get("value") for n in wanted}},
            "model": {k: model.metadata.get(k) for k in
                      ("model_id", "profile", "kind", "seed", "sklearn_version", "python_version",
                       "feature_config_hash", "core_version", "calibration_status")} | {"sha256": req["model_sha256"]},
        })
    except BaseException as e:                                          # noqa: BLE001
        _write(out, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
        sys.exit(0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)                          # 只刪本程序自己建立的暫存資料夾


if __name__ == "__main__":
    main()
