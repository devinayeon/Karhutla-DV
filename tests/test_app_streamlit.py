"""Uji app_streamlit.py dengan streamlit.testing. Dilewati bila streamlit belum terpasang."""
import importlib.util
import unittest

import pandas as pd

from src.karhutla_model import ModelTitikPanas
from src.karhutla_model.skema import ROOT

ADA_STREAMLIT = importlib.util.find_spec("streamlit") is not None
APP = ROOT / "app_streamlit.py"
CONTOH = ROOT / "data" / "sample" / "fitur_contoh_2025-09-15.csv"


@unittest.skipUnless(ADA_STREAMLIT, "streamlit belum terpasang")
class TestAppStreamlit(unittest.TestCase):
    def jalankan(self):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(APP), default_timeout=120).run()

    def test_mode_contoh_tanpa_galat(self):
        at = self.jalankan()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])

    def test_kpi_sama_dengan_paket_model(self):
        at = self.jalankan()
        fitur = pd.read_csv(CONTOH)
        total = ModelTitikPanas.muat().prediksi(fitur).sum()
        teks = "".join(m.value for m in at.markdown)
        pil = '<div class="kpi-title">{}</div><div class="kpi-value">{}</div>'
        self.assertIn(pil.format("Total Prakiraan", f"{total:,.0f}".replace(",", ".")), teks)
        aktual = f"{fitur['target_hotspot_next_week'].sum():,.0f}".replace(",", ".")
        self.assertIn(pil.format("Total Aktual", aktual), teks)
        self.assertIn('class="dashboard-header-box"', teks)

    def test_tabel_urut_peringkat_dan_ikut_slider(self):
        at = self.jalankan()
        tabel = at.dataframe[0].value
        self.assertEqual(len(tabel), 20)
        self.assertEqual(tabel["peringkat_prioritas"].tolist(), list(range(1, 21)))
        at.slider[0].set_value(50).run()
        self.assertEqual(len(at.dataframe[0].value), 50)

    def test_mode_unggah_tanpa_berkas_memberi_petunjuk(self):
        at = self.jalankan()
        at.radio[0].set_value("Unggah CSV fitur mingguan").run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("Unggah CSV fitur mingguan", at.info[0].value)
        at.radio[0].set_value("Unggah data harian NASA POWER + SiPongi").run()
        self.assertIn("Unggah dua berkas", at.info[0].value)


if __name__ == "__main__":
    unittest.main()
