"""Latih ulang model XGBoost persis seperti notebook (sel 16 dan 49), lalu simpan artefak inferensi.

Jalankan dari folder "Final Version":
    py -3.12 -m src.karhutla_model.latih

Keluaran di folder models/:
    xgb_titik_panas.json  booster XGBoost yang dipangkas ke iterasi terbaik (early stopping)
    model_card.json       kontrak fitur, parameter, metrik uji, rentang fitur, checksum, versi pustaka
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .fitur import cari_periode_kosong, kena_periode_kosong
from .model import sha256
from .skema import BERKAS_KARTU, BERKAS_MODEL, FITUR, FOLDER_MODEL, ROOT, TARGET

AKHIR_LATIH = pd.Timestamp("2023-12-31")
AKHIR_VALIDASI = pd.Timestamp("2024-12-31")
PARAMETER = dict(objective="reg:tweedie", tweedie_variance_power=1.3, n_estimators=3000, learning_rate=0.03,
                 max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                 eval_metric="rmse", early_stopping_rounds=150, n_jobs=-1, random_state=42)


def metrik(y, p) -> dict:
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def latih(berkas_mingguan: Path, berkas_deteksi: Path, folder_keluar: Path) -> dict:
    manifest = json.loads((berkas_mingguan.parent / "ml_final_dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["feature_columns"] != FITUR or manifest["target_column"] != TARGET:
        raise ValueError("Manifest dataset tidak sesuai skema paket.")

    wk = pd.read_csv(berkas_mingguan, encoding="utf-8-sig", parse_dates=["week_start", "target_week_start"])
    deteksi = pd.read_csv(berkas_deteksi, encoding="utf-8-sig", usecols=["Tanggal"])
    periode_kosong = cari_periode_kosong(deteksi, "2019-01-01", "2025-12-31", kolom_tanggal="Tanggal")
    kena = kena_periode_kosong(wk, periode_kosong)
    wk = wk.loc[~kena].reset_index(drop=True)
    print(f"Periode kosong: {periode_kosong}; baris dikeluarkan: {int(kena.sum())}")

    tr = wk[wk["target_week_start"] <= AKHIR_LATIH]
    va = wk[(wk["target_week_start"] > AKHIR_LATIH) & (wk["target_week_start"] <= AKHIR_VALIDASI)]
    te = wk[wk["target_week_start"] > AKHIR_VALIDASI]
    print(f"Latih {len(tr)} | Validasi {len(va)} | Uji {len(te)} baris")

    model = xgb.XGBRegressor(**PARAMETER)
    model.fit(tr[FITUR], tr[TARGET], eval_set=[(va[FITUR], va[TARGET])], verbose=False)
    n_pohon = model.best_iteration + 1
    # Simpan hanya pohon sampai iterasi terbaik agar artefak tidak bergantung pada atribut early stopping.
    booster = model.get_booster()[:n_pohon]
    booster.feature_names = FITUR

    prediksi = np.clip(booster.predict(xgb.DMatrix(te[FITUR], feature_names=FITUR)), 0, None)
    acuan = te["hotspot_count_week"].to_numpy()
    nasional = te.assign(prediksi=prediksi).groupby("target_week_start")[[TARGET, "prediksi", "hotspot_count_week"]].sum()
    metrik_uji = {
        "XGBoost": {**metrik(te[TARGET], prediksi), "r_total_nasional_mingguan": float(nasional[TARGET].corr(nasional["prediksi"]))},
        "acuan_persistensi": {**metrik(te[TARGET], acuan),
                              "r_total_nasional_mingguan": float(nasional[TARGET].corr(nasional["hotspot_count_week"]))},
    }

    folder_keluar.mkdir(parents=True, exist_ok=True)
    berkas_model = folder_keluar / BERKAS_MODEL
    booster.save_model(berkas_model)

    kartu = {
        "nama": "Prakiraan titik panas karhutla per grid NASA POWER, satu minggu ke depan",
        "dibuat_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artefak": {"berkas": BERKAS_MODEL, "format": "XGBoost JSON (Booster)", "sha256": sha256(berkas_model)},
        "tugas": {
            "unit": "1 grid NASA POWER (MERRA-2, 0,5 x 0,625 derajat) x 1 minggu Senin-Minggu (tanggal UTC)",
            "target": TARGET,
            "arti_target": "jumlah deteksi titik panas SiPongi (MODIS dan VIIRS) pada minggu tepat setelah minggu fitur",
            "keluaran": "nilai harapan jumlah deteksi (>= 0, bilangan real)",
        },
        "fitur": FITUR,
        "pelatihan": {
            "algoritma": f"xgboost.XGBRegressor {xgb.__version__}",
            "parameter": {k: v for k, v in PARAMETER.items()},
            "jumlah_pohon": int(n_pohon),
            "split_berdasarkan": "target_week_start",
            "latih_sampai": str(AKHIR_LATIH.date()), "validasi_sampai": str(AKHIR_VALIDASI.date()),
            "baris": {"latih": len(tr), "validasi": len(va), "uji": len(te)},
            "baris_dikeluarkan_periode_kosong": int(kena.sum()),
            "data": {"berkas": berkas_mingguan.name, "sha256": sha256(berkas_mingguan)},
        },
        "metrik_uji_2025": metrik_uji,
        "rentang_fitur_latih": {k: {"min": float(tr[k].min()), "max": float(tr[k].max())} for k in FITUR},
        "grid_dikenal": sorted(wk["POWER_Grid_ID"].astype(str).unique().tolist()),
        "periode_kosong": periode_kosong,
        "batasan": [
            "Titik panas bukan kejadian kebakaran atau luas area terbakar.",
            "Model meremehkan lonjakan mendadak (22 Sep 2025: prediksi 3.677, aktual 13.762); gunakan untuk mengurutkan grid prioritas.",
            "Sejak Februari 2022 target mencakup VIIRS; prediksi tidak dapat dibandingkan langsung dengan masa MODIS saja.",
            "Baris yang jendela datanya menyentuh periode data kosong tidak dapat diandalkan (kolom data_tidak_lengkap).",
        ],
        "lingkungan": {"python": platform.python_version(), "xgboost": xgb.__version__, "pandas": pd.__version__,
                       "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (folder_keluar / BERKAS_KARTU).write_text(json.dumps(kartu, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model tersimpan: {berkas_model} ({n_pohon} pohon)")
    print(json.dumps(metrik_uji, indent=2))
    return kartu


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mingguan", type=Path, default=ROOT / "data" / "raw" / "ml_dataset_grid_weekly_final.csv")
    ap.add_argument("--deteksi", type=Path, default=ROOT / "data" / "raw" / "sipongi_hotspots_with_nasa_power_clean.csv")
    ap.add_argument("--keluar", type=Path, default=FOLDER_MODEL)
    a = ap.parse_args(argv)
    latih(a.mingguan, a.deteksi, a.keluar)
    return 0


if __name__ == "__main__":
    sys.exit(main())
