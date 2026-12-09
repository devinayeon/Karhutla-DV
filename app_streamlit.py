"""Aplikasi Streamlit untuk inferensi model prakiraan titik panas.

Jalankan dari folder root proyek:
    pip install -r requirements.txt
    streamlit run app_streamlit.py

Aplikasi ini hanya memanggil paket src/karhutla_model. Logika fitur, validasi, dan
prediksi tidak disalin ke sini, sehingga hasilnya sama dengan CLI dan notebook.
Gaya tampilan (warna, kartu, pil KPI, grafik D3) mengikuti style-works/visualization.py
agar sama dengan dasbor tim.
"""
from __future__ import annotations

import html
import json
import re
import warnings

import pandas as pd
import streamlit as st

from src.karhutla_model import ModelTitikPanas, PeringatanInput, TARGET
from src.karhutla_model.prediksi import prakiraan_dari_harian
from src.karhutla_model.skema import AMBANG_HUJAN_WASPADA_MM, FITUR, KOLOM_CUACA_HARIAN, KOLOM_DETEKSI, ROOT

CONTOH_FITUR = ROOT / "data" / "sample" / "fitur_contoh_2025-09-15.csv"
SUMBER_CONTOH = "Contoh: minggu 15 September 2025"
SUMBER_FITUR = "Unggah CSV fitur mingguan"
SUMBER_HARIAN = "Unggah data harian NASA POWER + SiPongi"
POLA_GRID = re.compile(r"LAT_([mp])(\d+)d(\d+)_LON_([mp])(\d+)d(\d+)")
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# Token gaya dari style-works/visualization.py.
WARNA = {
    "latar": "#FAF3EB", "kartu": "#FFFDF9", "garis": "#2C2C2C", "teks": "#1E1E1E", "redup": "#555555",
    "grid": "#E5DFD7", "konteks": "#D8D0C5", "rendah": "#F4A261", "tinggi": "#B5171E",
}

GAYA = f"""<style>
    .block-container {{
        padding-top: 3.4rem !important; padding-bottom: 1.2rem;
        padding-left: 1.5rem; padding-right: 1.5rem; background-color: {WARNA['latar']};
    }}
    .stApp {{ background-color: {WARNA['latar']}; }}
    .dashboard-header-box {{
        background-color: {WARNA['kartu']}; border: 2px solid {WARNA['garis']}; border-radius: 14px;
        padding: 12px 20px; margin-bottom: 0.75rem; box-shadow: 2px 2px 0px rgba(44,44,44,0.1); text-align: center;
    }}
    .main-dashboard-title {{
        font-size: 1.65rem; font-weight: 800; color: {WARNA['teks']}; margin: 0; line-height: 1.25; letter-spacing: -0.3px;
    }}
    .main-dashboard-subtitle {{ font-size: 0.85rem; font-weight: 500; color: {WARNA['redup']}; margin-top: 3px; }}
    /* Streamlit < 1.5x memakai stVerticalBlockBorderWrapper; versi baru memberi class st-key-<key>. */
    [data-testid="stVerticalBlockBorderWrapper"], div[class*="st-key-kartu"] {{
        background-color: {WARNA['kartu']}; border: 2px solid {WARNA['garis']} !important;
        border-radius: 14px !important; padding: 12px 14px !important; box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }}
    .kpi-pill {{
        background-color: {WARNA['latar']}; border: 1.8px solid {WARNA['garis']}; border-radius: 10px;
        padding: 9px 12px; margin-bottom: 10px; text-align: center;
    }}
    .kpi-pill:last-child {{ margin-bottom: 0px; }}
    .kpi-title {{ font-size: 0.82rem; font-weight: 600; color: {WARNA['redup']}; margin-bottom: 2px; }}
    .kpi-value {{ font-size: 1.3rem; font-weight: 800; color: {WARNA['teks']}; }}
    .kpi-note {{ font-size: 0.75rem; color: {WARNA['redup']}; margin-top: 2px; }}
    /* Markdown Streamlit memberi margin bawah -1rem; padding ini mencegah pil terakhir terpotong kartu. */
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding-bottom: 1rem; }}
    .kpi-grid .kpi-pill {{ margin-bottom: 0; }}
    .kpi-grid .kpi-wide {{ grid-column: 1 / -1; }}
    .section-header {{
        font-size: 0.95rem; font-weight: 700; color: {WARNA['garis']}; text-align: center; margin-bottom: 6px;
    }}
    div[data-testid="stRadio"] > div {{
        justify-content: center; background-color: {WARNA['kartu']}; border: 2px solid {WARNA['garis']};
        border-radius: 12px; padding: 6px 14px; box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }}
    /* Warna sintaks bawaan Streamlit hanya 2,9-3,7:1 di latar krem; ganti ke nada gelap (semua >= 6:1). */
    [data-testid="stCode"] .token.keyword, [data-testid="stCode"] .token.function {{ color: #2B5B84; }}
    [data-testid="stCode"] .token.operator, [data-testid="stCode"] .token.decorator {{ color: #9C3D1F; }}
    [data-testid="stCode"] .token.punctuation, [data-testid="stCode"] .token.comment {{ color: #5E5A55; }}
    [data-testid="stCode"] .token.string {{ color: #2E6B3A; }}
    /* Ikon bantuan bawaan Streamlit hanya 16 px; perluas area klik tanpa menggeser tata letak. */
    button[aria-label^="Help for"] {{ padding: 4px; margin: -4px; }}
    @media (max-width: 640px) {{ button[aria-label^="Help for"] {{ padding: 14px; margin: -14px; }} }}
</style>"""


@st.cache_resource
def muat_model() -> ModelTitikPanas:
    return ModelTitikPanas.muat()


@st.cache_data
def baca_csv(sumber) -> pd.DataFrame:
    return pd.read_csv(sumber)


def koordinat(grid_id: str) -> tuple[float, float]:
    """LAT_m008d25_LON_p112d8125 -> (-8.25, 112.8125)."""
    m = POLA_GRID.fullmatch(str(grid_id))
    if not m:
        return float("nan"), float("nan")
    lat = float(f"{m[2]}.{m[3]}") * (-1 if m[1] == "m" else 1)
    lon = float(f"{m[5]}.{m[6]}") * (-1 if m[4] == "m" else 1)
    return lat, lon


def jalankan(fungsi, *args):
    """Panggil fungsi model; kumpulkan PeringatanInput agar tampil di halaman, bukan di konsol."""
    with warnings.catch_warnings(record=True) as tercatat:
        warnings.simplefilter("always", PeringatanInput)
        hasil = fungsi(*args)
    pesan = [str(w.message) for w in tercatat if issubclass(w.category, PeringatanInput)]
    return hasil, pesan


def prakiraan_dari_fitur(model: ModelTitikPanas, fitur: pd.DataFrame) -> pd.DataFrame:
    hasil = model.prediksi_tabel(fitur)
    if TARGET in fitur and fitur[TARGET].notna().any():
        hasil["aktual_titik_panas"] = fitur[TARGET].to_numpy()
    urut = [k for k in ["target_week_start", "peringkat_prioritas"] if k in hasil]
    return hasil.sort_values(urut).reset_index(drop=True)


def tanggal(t: pd.Timestamp) -> str:
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"


def rentang_minggu(awal: pd.Timestamp) -> str:
    """22 Sep 2025 -> '22–28 Sep 2025'; lintas bulan/tahun ditulis lengkap di sisi yang berbeda."""
    akhir = awal + pd.Timedelta(days=6)
    if (awal.year, awal.month) == (akhir.year, akhir.month):
        return f"{awal.day}–{tanggal(akhir)}"
    if awal.year == akhir.year:
        return f"{awal.day} {BULAN[awal.month - 1]} – {tanggal(akhir)}"
    return f"{tanggal(awal)} – {tanggal(akhir)}"


def angka(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def lokasi(lat: float, lon: float) -> str:
    """-2.75, 121.5625 -> '2,75° LS, 121,56° BT' (koordinat pusat grid)."""
    if pd.isna(lat) or pd.isna(lon):
        return "-"
    ns = "LS" if lat < 0 else "LU"
    ew = "BB" if lon < 0 else "BT"
    return f"{abs(lat):.2f}° {ns}, {abs(lon):.2f}° {ew}".replace(".", ",")


def catatan(baris) -> str:
    isi = []
    if baris["grid_waspada_hujan"]:
        isi.append("Kering")
    if baris["data_tidak_lengkap"]:
        isi.append("Data tidak lengkap")
    return ", ".join(isi)


def judul_bagian(teks: str) -> None:
    st.markdown(f'<div class="section-header">{html.escape(teks)}</div>', unsafe_allow_html=True)


def pil_kpi(judul: str, nilai: str, catatan_kecil: str = "", lebar: bool = False) -> str:
    catatan_html = f'<div class="kpi-note">{html.escape(catatan_kecil)}</div>' if catatan_kecil else ""
    kelas = "kpi-pill kpi-wide" if lebar else "kpi-pill"
    return (f'<div class="{kelas}"><div class="kpi-title">{html.escape(judul)}</div>'
            f'<div class="kpi-value">{html.escape(nilai)}</div>{catatan_html}</div>')


def json_aman(rekaman: list[dict]) -> str:
    """JSON untuk disisipkan ke <script>: '<' di-escape agar teks tidak bisa menutup tag script."""
    return json.dumps(rekaman, ensure_ascii=False).replace("<", "\\u003c")


def render_d3_peta_prioritas(prioritas_json: str, konteks_json: str, tinggi: int = 400) -> None:
    """Peta sebar lon/lat bergaya dasbor tim: grid lain abu-abu, grid prioritas berukuran & berwarna menurut prakiraan."""
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #map-box {{ width: 100%; height: {tinggi}px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 7px 10px; border-radius: 6px; font-size: 11px; line-height: 1.45;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="map-box" role="img" aria-label="Peta lokasi grid prioritas. Rincian tiap grid ada di tabel Grid Prioritas."></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const prioritas = {prioritas_json};
            const konteks = {konteks_json};
            const fmt = v => Math.round(v).toLocaleString("id-ID");

            function draw() {{
                const container = document.getElementById("map-box");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = {tinggi};
                const margin = {{top: 34, right: 15, bottom: 25, left: 42}};

                d3.select("#map-box").selectAll("*").remove();
                const svg = d3.select("#map-box").append("svg").attr("width", width).attr("height", height);
                const tooltip = d3.select("#tooltip");

                const semua = konteks.concat(prioritas);
                const x = d3.scaleLinear().domain([d3.min(semua, d => d.lon) - 1.5, d3.max(semua, d => d.lon) + 1.5])
                    .range([margin.left, width - margin.right]);
                const y = d3.scaleLinear().domain([d3.min(semua, d => d.lat) - 1.2, d3.max(semua, d => d.lat) + 1.2])
                    .range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right))
                        .tickFormat(d => d < 0 ? `${{-d}}°LS` : (d > 0 ? `${{d}}°LU` : "0°")))
                    .call(g => g.selectAll("line").attr("stroke", "{WARNA['grid']}").attr("stroke-dasharray", "3,3"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x).ticks(6).tickFormat(d => d.toFixed(0) + "°BT"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.selectAll(".domain").attr("stroke", "#CCC");

                svg.append("g").selectAll("circle").data(konteks).enter().append("circle")
                    .attr("cx", d => x(d.lon)).attr("cy", d => y(d.lat)).attr("r", 1.8)
                    .attr("fill", "{WARNA['konteks']}");

                const maks = d3.max(prioritas, d => d.prakiraan) || 1;
                const r = d3.scaleSqrt().domain([0, maks]).range([3.5, 15]);
                const warna = d3.scaleLinear().domain([0, maks]).range(["{WARNA['rendah']}", "{WARNA['tinggi']}"]);

                svg.append("g").selectAll("circle")
                    .data(prioritas.slice().sort((a, b) => b.prakiraan - a.prakiraan))
                    .enter().append("circle")
                    .attr("cx", d => x(d.lon)).attr("cy", d => y(d.lat)).attr("r", d => r(d.prakiraan))
                    .attr("fill", d => warna(d.prakiraan)).attr("fill-opacity", 0.9)
                    .attr("stroke", "{WARNA['garis']}").attr("stroke-width", 0.8)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("stroke-width", 2);
                        const aktual = d.aktual === null ? "" : `<br/>Aktual: ${{fmt(d.aktual)}}`;
                        tooltip.style("opacity", 1)
                            .html(`<strong>Peringkat ${{d.peringkat}}</strong><br/>${{d.lokasi}}<br/>Prakiraan: ${{fmt(d.prakiraan)}}${{aktual}}<br/>Hujan 4 mgg: ${{fmt(d.hujan)}} mm`)
                            .style("left", Math.min(event.pageX + 10, width - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 60) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("stroke-width", 0.8);
                        tooltip.style("opacity", 0);
                    }});

                const legenda = svg.append("g").attr("transform", `translate(${{margin.left + 4}},14)`);
                const contoh = [maks * 0.1, maks * 0.5, maks];
                let posisi = 0;
                contoh.forEach(v => {{
                    legenda.append("circle").attr("cx", posisi + r(v)).attr("cy", 0).attr("r", r(v) * 0.6)
                        .attr("fill", warna(v)).attr("stroke", "{WARNA['garis']}").attr("stroke-width", 0.8);
                    legenda.append("text").attr("x", posisi + r(v) * 1.8 + 3).attr("y", 3.5)
                        .style("font-size", "10.5px").style("font-weight", "600").style("fill", "{WARNA['garis']}").text(fmt(v));
                    posisi += r(v) * 1.8 + 34;
                }});
                legenda.append("text").attr("x", posisi + 4).attr("y", 3.5)
                    .style("font-size", "10.5px").style("fill", "#666").text("prakiraan · abu-abu: grid lain");
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("map-box"));
        </script>
    </body>
    </html>
    """
    # tab_index=-1: peta tidak punya isi yang bisa difokus; tabel di bawahnya adalah versi yang bisa dibaca keyboard.
    st.iframe(html_code, height=tinggi + 4, tab_index=-1)


# ---------------------------------------------------------------- halaman
st.set_page_config(page_title="Prakiraan titik panas per grid", layout="wide", initial_sidebar_state="collapsed")
st.markdown(GAYA, unsafe_allow_html=True)
st.markdown("""
<div class="dashboard-header-box">
    <div class="main-dashboard-title">Prakiraan Titik Panas per Grid</div>
    <div class="main-dashboard-subtitle">Urutan grid prioritas patroli minggu depan. Angka prakiraan bukan jumlah pasti.</div>
</div>
""", unsafe_allow_html=True)

try:
    model = muat_model()
except (OSError, ValueError, KeyError) as e:
    st.error(f"Model gagal dimuat: {e}. Pastikan folder models/ berisi xgb_titik_panas.json dan model_card.json.")
    st.stop()

col_input, col_ringkas, col_peta = st.columns([1.05, 1.25, 2.3], gap="medium")

with col_input:
    kartu_input = st.container(border=True, key="kartu_input")
with kartu_input:
    judul_bagian("Data Masukan")
    sumber = st.radio("Sumber data", [SUMBER_CONTOH, SUMBER_FITUR, SUMBER_HARIAN])
    if sumber == SUMBER_FITUR:
        berkas_fitur = st.file_uploader("CSV fitur mingguan", type="csv")
        st.caption("Satu baris per grid per minggu, dengan 18 kolom fitur model.")
    elif sumber == SUMBER_HARIAN:
        berkas_cuaca = st.file_uploader("CSV cuaca harian NASA POWER", type="csv")
        berkas_deteksi = st.file_uploader("CSV deteksi titik panas SiPongi", type="csv")
        minggu_fitur = st.date_input("Minggu fitur (hari Senin)", value=None,
                                     help="Kosongkan untuk memakai minggu lengkap terakhir pada data.")
        st.caption("Butuh minimal 5 minggu data harian berturut-turut.")
    top_n = st.slider("Grid prioritas ditampilkan", 10, 100, 20, step=10)

with col_ringkas:
    kartu_ringkas = st.container(border=True, key="kartu_ringkas")
with col_peta:
    kartu_peta = st.container(border=True, key="kartu_peta")

# ---------------------------------------------------------------- inferensi
try:
    if sumber == SUMBER_CONTOH:
        hasil, peringatan = jalankan(prakiraan_dari_fitur, model, baca_csv(CONTOH_FITUR))
    elif sumber == SUMBER_FITUR:
        if berkas_fitur is None:
            with kartu_peta:
                st.info("Unggah CSV fitur mingguan di kartu Data Masukan. Kolom fitur yang dibutuhkan:")
                st.code(", ".join(FITUR), language=None)
            st.stop()
        hasil, peringatan = jalankan(prakiraan_dari_fitur, model, baca_csv(berkas_fitur))
    else:
        if berkas_cuaca is None or berkas_deteksi is None:
            with kartu_peta:
                st.info("Unggah dua berkas di kartu Data Masukan: cuaca harian NASA POWER dan deteksi titik panas SiPongi.")
                st.markdown(f"**Kolom cuaca harian:** `{', '.join(KOLOM_CUACA_HARIAN)}`  \n"
                            f"**Kolom deteksi:** `{', '.join(KOLOM_DETEKSI)}` (satu baris per deteksi)")
            st.stop()
        minggu = str(minggu_fitur) if minggu_fitur else None
        hasil, peringatan = jalankan(prakiraan_dari_harian, model, baca_csv(berkas_cuaca),
                                     baca_csv(berkas_deteksi), minggu)
except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
    with kartu_peta:
        st.error(f"Berkas bukan CSV yang terbaca: {e}")
    st.stop()
except (ValueError, TypeError, KeyError) as e:
    with kartu_peta:
        st.error(f"Data tidak bisa diprakirakan: {e}")
    st.stop()

minggu_target = sorted(pd.to_datetime(hasil["target_week_start"]).dt.date.unique()) \
    if "target_week_start" in hasil else []
if len(minggu_target) > 1:
    with kartu_input:
        pilih = st.selectbox("Minggu target", minggu_target, index=len(minggu_target) - 1,
                             format_func=lambda d: tanggal(pd.Timestamp(d)))
    hasil = hasil[pd.to_datetime(hasil["target_week_start"]).dt.date == pilih].reset_index(drop=True)
    minggu_target = [pilih]

tabel = hasil.copy()
if "POWER_Grid_ID" in tabel:
    lat_lon = tabel["POWER_Grid_ID"].map(koordinat)
    tabel["lintang"] = [p[0] for p in lat_lon]
    tabel["bujur"] = [p[1] for p in lat_lon]
else:
    tabel["lintang"] = tabel["bujur"] = float("nan")
tabel["lokasi"] = [lokasi(a, b) for a, b in zip(tabel["lintang"], tabel["bujur"])]
atas = tabel.nsmallest(top_n, "peringkat_prioritas")
ada_aktual = "aktual_titik_panas" in hasil

# ---------------------------------------------------------------- ringkasan
with kartu_ringkas:
    judul_bagian(f"Minggu {rentang_minggu(pd.Timestamp(minggu_target[0]))}" if minggu_target else "Ringkasan Prakiraan")
    pil = []
    pil.append(pil_kpi("Total Prakiraan", angka(hasil["prediksi_titik_panas"].sum())))
    if ada_aktual:
        pil.append(pil_kpi("Total Aktual", angka(hasil["aktual_titik_panas"].sum())))
    pil.append(pil_kpi("Grid Kering", angka(hasil["grid_waspada_hujan"].sum()),
                       f"hujan 4 minggu ≤ {AMBANG_HUJAN_WASPADA_MM:.0f} mm"))
    n_kurang = int(hasil["data_tidak_lengkap"].sum())
    pil.append(pil_kpi("Data Tidak Lengkap", angka(n_kurang), "data kosong ≥ 14 hari" if n_kurang else ""))
    st.markdown(f'<div class="kpi-grid">{"".join(pil)}</div>', unsafe_allow_html=True)

for p in peringatan:
    with kartu_ringkas:
        st.warning(p)

# ---------------------------------------------------------------- peta
with kartu_peta:
    judul_bagian("Peta Prioritas")
    titik = atas.dropna(subset=["lintang", "bujur"])
    if titik.empty:
        st.info("Peta tidak tersedia: POWER_Grid_ID kosong atau tidak berformat LAT_…_LON_….")
    else:
        prioritas = [
            {"lat": float(b["lintang"]), "lon": float(b["bujur"]), "peringkat": int(b["peringkat_prioritas"]),
             "lokasi": b["lokasi"], "prakiraan": float(b["prediksi_titik_panas"]),
             "aktual": float(b["aktual_titik_panas"]) if ada_aktual else None, "hujan": float(b["hujan_4mgg_mm"])}
            for _, b in titik.iterrows()
        ]
        lain = tabel.drop(index=titik.index).dropna(subset=["lintang", "bujur"])
        konteks = [{"lat": float(a), "lon": float(b)} for a, b in zip(lain["lintang"], lain["bujur"])]
        render_d3_peta_prioritas(json_aman(prioritas), json_aman(konteks))

# ---------------------------------------------------------------- tabel
with st.container(border=True, key="kartu_tabel"):
    judul_bagian(f"{len(atas)} Grid Prioritas")
    tampil = atas.assign(
        prakiraan=atas["prediksi_titik_panas"].round().astype("int64"),
        catatan=atas.apply(catatan, axis=1),
    )
    kolom_tabel = ["peringkat_prioritas", "lokasi", "prakiraan", "aktual_titik_panas", "hujan_4mgg_mm", "catatan"]
    st.dataframe(
        tampil[[k for k in kolom_tabel if k in tampil]],
        hide_index=True,
        width="stretch",
        height=388,
        column_config={
            "peringkat_prioritas": st.column_config.NumberColumn("Peringkat", format="%d"),
            "lokasi": st.column_config.TextColumn("Lokasi grid", help="Koordinat pusat grid. LS/LU = lintang selatan/utara, BT = bujur timur."),
            "prakiraan": st.column_config.NumberColumn("Prakiraan", format="%d",
                                                       help="Titik panas yang diprakirakan pada minggu target."),
            "aktual_titik_panas": st.column_config.NumberColumn("Aktual", format="%d"),
            "hujan_4mgg_mm": st.column_config.NumberColumn("Hujan 4 mgg (mm)", format="%.0f"),
            "catatan": st.column_config.TextColumn("Catatan"),
        },
    )
    st.download_button(
        "Unduh semua prakiraan (CSV)",
        tabel.drop(columns=["lokasi"]).to_csv(index=False).encode("utf-8"),
        file_name=f"prakiraan_{minggu_target[0] if minggu_target else 'grid'}.csv",
        mime="text/csv",
    )

with kartu_input:
    with st.expander("Kode untuk aplikasi Streamlit lain"):
        st.code(
            "import streamlit as st\n"
            "from src.karhutla_model import ModelTitikPanas\n\n"
            "@st.cache_resource\n"
            "def muat_model():\n"
            "    return ModelTitikPanas.muat()  # cek checksum, jumlah pohon, urutan fitur\n\n"
            "hasil = muat_model().prediksi_tabel(fitur_df)  # fitur_df: 18 kolom fitur\n"
            "st.dataframe(hasil.sort_values('peringkat_prioritas'))",
            language="python",
        )
        kartu = model.kartu
        st.caption(f"Artefak: {kartu['artefak']['berkas']} · sha256 {kartu['artefak']['sha256'][:12]}… · "
                   f"{kartu['pelatihan']['jumlah_pohon']} pohon")
