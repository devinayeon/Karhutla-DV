"""Inferensi model prakiraan titik panas dari baris komando.

Jalankan dari folder "Final Version". Dua cara memberi input:

1) Tabel fitur grid-mingguan yang sudah jadi (18 kolom fitur; POWER_Grid_ID, week_start,
   target_week_start opsional tetapi disarankan):
    py -3.12 -m src.karhutla_model.prediksi --fitur fitur.csv --keluaran prediksi.csv

2) Data harian mentah: cuaca NASA POWER per grid dan deteksi SiPongi yang sudah memiliki
   POWER_Grid_ID dan NASA_Date_UTC. Fitur dibangun otomatis, lalu model memprakirakan minggu
   setelah minggu fitur terakhir yang lengkap (atau minggu yang dipilih):
    py -3.12 -m src.karhutla_model.prediksi --cuaca-harian nasa.csv --deteksi sipongi.csv \
        [--minggu-fitur 2025-12-22] --keluaran prakiraan.csv
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from .fitur import bangun_fitur_mingguan, cari_periode_kosong, kena_periode_kosong
from .model import ModelTitikPanas, PeringatanInput
from .skema import FOLDER_MODEL, KOLOM_CUACA_HARIAN, KOLOM_DETEKSI


def prakiraan_dari_harian(model: ModelTitikPanas, cuaca_harian: pd.DataFrame, deteksi: pd.DataFrame,
                          minggu_fitur: str | None = None) -> pd.DataFrame:
    """Bangun fitur dari data harian, lalu prakirakan minggu setelah minggu fitur yang dipilih.

    Bila minggu_fitur kosong, dipakai minggu fitur lengkap terakhir pada data.
    """
    fitur = bangun_fitur_mingguan(cuaca_harian, deteksi)
    if fitur.empty:
        raise ValueError("Tidak ada minggu fitur yang lengkap. Butuh minimal 5 minggu data harian berturut-turut.")
    minggu = pd.Timestamp(minggu_fitur) if minggu_fitur else fitur["week_start"].max()
    if minggu.weekday() != 0:
        raise ValueError(f"--minggu-fitur harus hari Senin, bukan {minggu.date()} ({minggu.day_name()}).")
    pilih = fitur[fitur["week_start"].eq(minggu)].reset_index(drop=True)
    if pilih.empty:
        tersedia = fitur["week_start"].drop_duplicates().sort_values()
        raise ValueError(f"Minggu fitur {minggu.date()} tidak tersedia. Rentang: {tersedia.min().date()} s.d. {tersedia.max().date()}")

    hasil = model.prediksi_tabel(pilih)
    # Periode kosong pada data baru ikut ditandai, selain periode yang tercatat di kartu model.
    tanggal = pd.to_datetime(deteksi["NASA_Date_UTC"])
    baru = cari_periode_kosong(deteksi, str(pd.to_datetime(cuaca_harian["NASA_Date_UTC"]).min().date()),
                               str(tanggal.max().date())) if len(deteksi) else []
    hasil["data_tidak_lengkap"] |= kena_periode_kosong(pilih, baru)
    if "target_hotspot_next_week" in pilih and pilih["target_hotspot_next_week"].notna().any():
        hasil["aktual_titik_panas"] = pilih["target_hotspot_next_week"]
    return hasil.sort_values("peringkat_prioritas").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sumber = ap.add_mutually_exclusive_group(required=True)
    sumber.add_argument("--fitur", type=Path, help="CSV fitur grid-mingguan")
    sumber.add_argument("--cuaca-harian", type=Path, help="CSV harian NASA POWER per grid")
    ap.add_argument("--deteksi", type=Path, help="CSV deteksi SiPongi dengan POWER_Grid_ID dan NASA_Date_UTC")
    ap.add_argument("--minggu-fitur", help="Senin minggu fitur (YYYY-MM-DD); bawaan: minggu lengkap terakhir")
    ap.add_argument("--model", type=Path, default=FOLDER_MODEL, help="Folder artefak model")
    ap.add_argument("--keluaran", type=Path, required=True, help="CSV hasil prediksi")
    a = ap.parse_args(argv)

    model = ModelTitikPanas.muat(a.model)
    with warnings.catch_warnings(record=True) as catatan:
        warnings.simplefilter("always", PeringatanInput)
        if a.fitur:
            fitur = pd.read_csv(a.fitur, encoding="utf-8-sig")
            hasil = model.prediksi_tabel(fitur)
        else:
            if not a.deteksi:
                ap.error("--cuaca-harian membutuhkan --deteksi")
            cuaca = pd.read_csv(a.cuaca_harian, encoding="utf-8-sig", usecols=KOLOM_CUACA_HARIAN)
            deteksi = pd.read_csv(a.deteksi, encoding="utf-8-sig", usecols=KOLOM_DETEKSI)
            hasil = prakiraan_dari_harian(model, cuaca, deteksi, a.minggu_fitur)
    for c in catatan:
        print(f"PERINGATAN: {c.message}", file=sys.stderr)

    a.keluaran.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(a.keluaran, index=False, encoding="utf-8-sig")
    print(f"{len(hasil)} baris diprediksi -> {a.keluaran}")
    if "target_week_start" in hasil:
        print("Minggu target:", ", ".join(sorted(pd.to_datetime(hasil["target_week_start"]).dt.date.astype(str).unique())[:5]))
    print(f"Total prakiraan: {hasil['prediksi_titik_panas'].sum():,.0f} deteksi | "
          f"grid waspada hujan: {int(hasil['grid_waspada_hujan'].sum())} | "
          f"baris data tidak lengkap: {int(hasil['data_tidak_lengkap'].sum())}")
    print(hasil.sort_values("prediksi_titik_panas", ascending=False).head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
