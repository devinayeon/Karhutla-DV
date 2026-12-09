"""Uji kesiapan inferensi model titik panas.

Jalankan dari folder "Final Version":
    py -3.12 -m unittest discover -s tests -t . -v

Uji yang membutuhkan berkas data besar (di-.gitignore) dilewati bila berkasnya tidak ada.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.karhutla_model import FITUR, TARGET, ModelTitikPanas, PeringatanInput, bangun_fitur_mingguan
from src.karhutla_model.fitur import cari_periode_kosong, kena_periode_kosong
from src.karhutla_model.model import sha256
from src.karhutla_model.skema import BERKAS_KARTU, BERKAS_MODEL, FOLDER_MODEL, ROOT

MINGGUAN = ROOT / "data" / "raw" / "ml_dataset_grid_weekly_final.csv"
DETEKSI = ROOT / "data" / "raw" / "sipongi_hotspots_with_nasa_power_clean.csv"
EKSPOR_NOTEBOOK = ROOT / "data" / "processed" / "prediksi_grid_mingguan_2025.csv"
CUACA_HARIAN = (ROOT.parent / "KarthulaEarlierNotifier" / "project-karhutla-datsci" / "data-buat-project-datsci-uas"
                / "processed" / "cleaned" / "nasa_power_daily_by_grid_clean.csv")


def baca_uji_2025() -> pd.DataFrame:
    wk = pd.read_csv(MINGGUAN, encoding="utf-8-sig", parse_dates=["week_start", "target_week_start"])
    return wk[wk["target_week_start"] > "2024-12-31"].reset_index(drop=True)


class UjiArtefak(unittest.TestCase):
    def test_artefak_dan_kartu_konsisten(self):
        kartu = json.loads((FOLDER_MODEL / BERKAS_KARTU).read_text(encoding="utf-8"))
        self.assertEqual(kartu["fitur"], FITUR)
        self.assertEqual(kartu["artefak"]["sha256"], sha256(FOLDER_MODEL / BERKAS_MODEL))
        model = ModelTitikPanas.muat()
        self.assertEqual(model.booster.num_boosted_rounds(), 93)

    def test_artefak_rusak_ditolak(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(FOLDER_MODEL / BERKAS_KARTU, tmp)
            data = (FOLDER_MODEL / BERKAS_MODEL).read_bytes()
            (Path(tmp) / BERKAS_MODEL).write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                ModelTitikPanas.muat(tmp)


@unittest.skipUnless(MINGGUAN.exists() and EKSPOR_NOTEBOOK.exists(), "data latih/ekspor notebook tidak ada")
class UjiParitasNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ModelTitikPanas.muat()
        cls.uji = baca_uji_2025()

    def test_prediksi_sama_dengan_ekspor_notebook(self):
        ekspor = pd.read_csv(EKSPOR_NOTEBOOK, encoding="utf-8-sig", parse_dates=["target_week_start"])
        gabung = self.uji.merge(ekspor[["POWER_Grid_ID", "target_week_start", "prediksi"]],
                                on=["POWER_Grid_ID", "target_week_start"], validate="one_to_one")
        self.assertEqual(len(gabung), len(ekspor))
        selisih = np.abs(self.model.prediksi(gabung) - gabung["prediksi"].to_numpy())
        self.assertLess(selisih.max(), 1e-4, f"selisih maksimum {selisih.max()}")

    def test_metrik_sama_dengan_laporan(self):
        p = self.model.prediksi(self.uji)
        y = self.uji[TARGET].to_numpy()
        self.assertEqual(round(np.abs(y - p).mean(), 2), 2.33)
        self.assertEqual(round(float(np.sqrt(((y - p) ** 2).mean())), 2), 12.58)
        nasional = self.uji.assign(p=p).groupby("target_week_start")[[TARGET, "p"]].sum()
        self.assertEqual(round(nasional[TARGET].corr(nasional["p"]), 2), 0.69)

    def test_urutan_kolom_dan_kolom_tambahan_tidak_berpengaruh(self):
        sampel = self.uji.head(500)
        acak = sampel[list(reversed(sampel.columns))].assign(kolom_lain="x")
        np.testing.assert_allclose(self.model.prediksi(acak), self.model.prediksi(sampel))


class UjiValidasi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ModelTitikPanas.muat()
        kartu = cls.model.kartu
        # Satu baris sah: nilai tengah rentang latih, hitungan bulat, musim konsisten dengan tanggal.
        baris = {k: (r["min"] + r["max"]) / 2 for k, r in kartu["rentang_fitur_latih"].items()}
        for k in ["hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w"]:
            baris[k] = 3
        sudut = 2 * np.pi * (pd.Timestamp("2025-09-22").isocalendar().week - 1) / 52.1775
        baris.update(target_week_sin=np.sin(sudut), target_week_cos=np.cos(sudut),
                     POWER_Grid_ID=kartu["grid_dikenal"][0], week_start="2025-09-15", target_week_start="2025-09-22")
        cls.sah = pd.DataFrame([baris])

    def test_input_sah_diprediksi(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", PeringatanInput)
            p = self.model.prediksi(self.sah)
        self.assertEqual(p.shape, (1,))
        self.assertGreaterEqual(p[0], 0)

    def test_kolom_hilang_ditolak(self):
        with self.assertRaisesRegex(ValueError, "tidak ditemukan"):
            self.model.prediksi(self.sah.drop(columns="rainfall_sum_week"))

    def test_nan_ditolak(self):
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.model.prediksi(self.sah.assign(humidity_mean_week=np.nan))

    def test_teks_ditolak(self):
        with self.assertRaisesRegex(ValueError, "bukan angka"):
            self.model.prediksi(self.sah.assign(temperature_mean_week="panas"))

    def test_hitungan_negatif_dan_pecahan_ditolak(self):
        with self.assertRaisesRegex(ValueError, "negatif"):
            self.model.prediksi(self.sah.assign(hotspot_lag_1w=-1))
        with self.assertRaisesRegex(ValueError, "bilangan bulat"):
            self.model.prediksi(self.sah.assign(hotspot_count_week=2.5))

    def test_musim_tidak_konsisten_ditolak(self):
        with self.assertRaisesRegex(ValueError, "target_week_start"):
            self.model.prediksi(self.sah.assign(target_week_start="2025-03-03"))

    def test_input_kosong_ditolak(self):
        with self.assertRaisesRegex(ValueError, "kosong"):
            self.model.prediksi(self.sah.iloc[0:0])

    def test_di_luar_rentang_dan_grid_asing_diberi_peringatan(self):
        with self.assertWarns(PeringatanInput):
            self.model.prediksi(self.sah.assign(grid_latitude=40.0))
        with self.assertWarns(PeringatanInput):
            self.model.prediksi(self.sah.assign(POWER_Grid_ID="GRID_BARU"))

    def test_tabel_keputusan(self):
        dua = pd.concat([self.sah, self.sah.assign(hotspot_count_week=200, hotspot_lag_1w=150,
                                                   rainfall_sum_4w_including_current=20.0)], ignore_index=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PeringatanInput)
            t = self.model.prediksi_tabel(dua)
        self.assertEqual(t.loc[1, "peringkat_prioritas"], 1)
        self.assertTrue(t.loc[1, "grid_waspada_hujan"])
        self.assertFalse(t["data_tidak_lengkap"].any())


class UjiPeriodeKosong(unittest.TestCase):
    def test_deteksi_dan_penandaan(self):
        tgl = pd.date_range("2021-01-01", "2021-12-31")
        tgl = tgl[(tgl < "2021-07-08") | (tgl > "2021-09-16")]
        periode = cari_periode_kosong(pd.DataFrame({"NASA_Date_UTC": tgl}), "2021-01-01", "2021-12-31")
        self.assertEqual(periode, [{"mulai": "2021-07-08", "selesai": "2021-09-16", "hari": 71}])
        # Jendela 4 minggu sebelum week_start s.d. akhir minggu target (week_start + 13 hari).
        # 21 Jun: target berakhir 4 Jul (sebelum gap). 28 Jun: target 5-11 Jul (menyentuh gap).
        # 11 Okt: riwayat mulai 13 Sep (menyentuh gap). 18 Okt: riwayat mulai 20 Sep (setelah gap).
        df = pd.DataFrame({"week_start": pd.to_datetime(["2021-06-21", "2021-06-28", "2021-10-11", "2021-10-18"])})
        self.assertEqual(kena_periode_kosong(df, periode).tolist(), [False, True, True, False])


@unittest.skipUnless(CUACA_HARIAN.exists() and DETEKSI.exists() and MINGGUAN.exists(), "data harian tidak ada")
class UjiFiturDariHarian(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        acuan = pd.read_csv(MINGGUAN, encoding="utf-8-sig", parse_dates=["week_start", "target_week_start"])
        cls.grid = sorted(acuan["POWER_Grid_ID"].unique())[::60]          # 15 grid tersebar
        cls.acuan = acuan[acuan["POWER_Grid_ID"].isin(cls.grid)]
        cuaca = pd.read_csv(CUACA_HARIAN, encoding="utf-8-sig")
        cls.cuaca = cuaca[cuaca["POWER_Grid_ID"].isin(cls.grid)]
        deteksi = pd.read_csv(DETEKSI, encoding="utf-8-sig", usecols=["POWER_Grid_ID", "NASA_Date_UTC"])
        cls.deteksi = deteksi[deteksi["POWER_Grid_ID"].isin(cls.grid)]
        cls.fitur = bangun_fitur_mingguan(cls.cuaca, cls.deteksi)

    def test_fitur_identik_dengan_dataset_latih(self):
        kunci = ["POWER_Grid_ID", "week_start"]
        gabung = self.acuan.merge(self.fitur, on=kunci, suffixes=("_acuan", ""), validate="one_to_one")
        self.assertEqual(len(gabung), len(self.acuan), "ada baris dataset latih yang tidak terbentuk ulang")
        for k in FITUR + [TARGET]:
            np.testing.assert_allclose(gabung[k], gabung[f"{k}_acuan"], rtol=1e-9, atol=1e-9, err_msg=k)

    def test_baris_tambahan_hanya_minggu_tanpa_target(self):
        kunci = ["POWER_Grid_ID", "week_start"]
        ekstra = self.fitur.merge(self.acuan[kunci], on=kunci, how="left", indicator=True)
        ekstra = ekstra[ekstra["_merge"].eq("left_only")]
        self.assertTrue(ekstra[TARGET].isna().all(), "baris tambahan seharusnya hanya minggu terakhir tanpa target")
        self.assertEqual(ekstra["week_start"].nunique(), 1)

    def test_cli_prakiraan_dari_harian(self):
        with tempfile.TemporaryDirectory() as tmp:
            nasa, sip, out = Path(tmp) / "nasa.csv", Path(tmp) / "sip.csv", Path(tmp) / "out.csv"
            self.cuaca.to_csv(nasa, index=False)
            self.deteksi.to_csv(sip, index=False)
            r = subprocess.run([sys.executable, "-m", "src.karhutla_model.prediksi", "--cuaca-harian", str(nasa),
                                "--deteksi", str(sip), "--keluaran", str(out)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            hasil = pd.read_csv(out)
            self.assertEqual(len(hasil), len(self.grid))
            self.assertEqual(sorted(hasil["peringkat_prioritas"]), list(range(1, len(self.grid) + 1)))
            self.assertTrue((hasil["prediksi_titik_panas"] >= 0).all())


@unittest.skipUnless(MINGGUAN.exists(), "data latih tidak ada")
class UjiCliFitur(unittest.TestCase):
    def test_cli_dari_tabel_fitur(self):
        with tempfile.TemporaryDirectory() as tmp:
            masuk, keluar = Path(tmp) / "fitur.csv", Path(tmp) / "pred.csv"
            baca_uji_2025().head(200).to_csv(masuk, index=False)
            r = subprocess.run([sys.executable, "-m", "src.karhutla_model.prediksi", "--fitur", str(masuk),
                                "--keluaran", str(keluar)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(len(pd.read_csv(keluar)), 200)

    def test_cli_input_salah_keluar_dengan_galat(self):
        with tempfile.TemporaryDirectory() as tmp:
            masuk = Path(tmp) / "fitur.csv"
            baca_uji_2025().head(5).drop(columns="rainfall_sum_week").to_csv(masuk, index=False)
            r = subprocess.run([sys.executable, "-m", "src.karhutla_model.prediksi", "--fitur", str(masuk),
                                "--keluaran", str(Path(tmp) / "x.csv")], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("rainfall_sum_week", r.stderr)


if __name__ == "__main__":
    unittest.main()
