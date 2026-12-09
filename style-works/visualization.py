import json
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & STYLING CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Penyebaran Hotspot Indonesia",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 1.2rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        background-color: #FAF3EB;
    }
    .stApp {
        background-color: #FAF3EB;
    }
    .dashboard-header-box {
        background-color: #FFFDF9;
        border: 2px solid #2C2C2C;
        border-radius: 14px;
        padding: 12px 20px;
        margin-bottom: 0.75rem;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
        text-align: center;
    }
    .main-dashboard-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #1E1E1E;
        margin: 0;
        line-height: 1.25;
        letter-spacing: -0.3px;
    }
    .main-dashboard-subtitle {
        font-size: 0.85rem;
        font-weight: 500;
        color: #555555;
        margin-top: 3px;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFDF9;
        border: 2px solid #2C2C2C !important;
        border-radius: 14px !important;
        padding: 12px 14px !important;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }
    .kpi-pill {
        background-color: #FAF3EB;
        border: 1.8px solid #2C2C2C;
        border-radius: 10px;
        padding: 9px 12px;
        margin-bottom: 10px;
        text-align: center;
    }
    .kpi-pill:last-child { margin-bottom: 0px; }
    .kpi-title { font-size: 0.82rem; font-weight: 600; color: #555; margin-bottom: 2px; }
    .kpi-value { font-size: 1.3rem; font-weight: 800; color: #1E1E1E; }
    .section-header {
        font-size: 0.95rem;
        font-weight: 700;
        color: #2C2C2C;
        text-align: center;
        margin-bottom: 6px;
    }
    div[data-testid="stRadio"] > div {
        justify-content: center;
        background-color: #FFFDF9;
        border: 2px solid #2C2C2C;
        border-radius: 12px;
        padding: 6px 14px;
        box-shadow: 2px 2px 0px rgba(44,44,44,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. JUDUL UTAMA DASHBOARD & NAVIGASI SLIDE
# ---------------------------------------------------------
st.markdown("""
<div class="dashboard-header-box">
    <div class="main-dashboard-title">Dashboard Penyebaran Hotspot Indonesia</div>
    <div class="main-dashboard-subtitle">Monitoring Sebaran Titik Panas, Analisis Spasial Grid, Faktor Meteorologi, dan Korelasi Prediktif</div>
</div>
""", unsafe_allow_html=True)

slide_aktif = st.radio(
    "Navigasi Slide",
    options=[
        "Slide 1: Overview, Confidence & Tren Waktu",
        "Slide 2: Analisis Spasial, Cuaca & Korelasi Prediktif"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

# ---------------------------------------------------------
# 3. PENGELOMPOKAN VARIABEL & LOAD DATASET
# ---------------------------------------------------------
PROVINCE_AREA = {
    "Riau": 87023, "Jambi": 50058, "Sumatera Selatan": 91592,
    "Kalimantan Barat": 147307, "Kalimantan Tengah": 153564,
    "Kalimantan Selatan": 38744, "Kalimantan Timur": 129066,
    "Kalimantan Utara": 75467, "Papua": 319036, "Papua Selatan": 117849,
    "Sulawesi Tengah": 61841, "Sulawesi Tenggara": 38067,
    "Nusa Tenggara Timur": 48718, "Nusa Tenggara Barat": 18572,
    "Aceh": 57956, "Sumatera Utara": 72981, "Lampung": 34623,
    "Bangka Belitung": 16424
}

FEATURE_GROUPS = {
    "Historis Hotspot (Lag)": {
        "hotspot_count_week": "Hotspot Minggu Ini (t)",
        "hotspot_lag_1w": "Hotspot Lag 1W",
        "hotspot_lag_2w": "Hotspot Lag 2W",
        "hotspot_lag_4w": "Hotspot Lag 4W",
    },
    "Meteorologi 1 Minggu": {
        "rainfall_sum_week": "Curah Hujan (1W)",
        "temperature_mean_week": "Suhu Rata-rata (1W)",
        "temperature_max_week": "Suhu Maksimum (1W)",
        "temperature_min_week": "Suhu Minimum (1W)",
        "humidity_mean_week": "Kelembaban (1W)",
        "wind_speed_mean_week": "Kecepatan Angin",
        "solar_radiation_mean_week": "Radiasi Matahari",
    },
    "Akumulasi Iklim 4 Minggu": {
        "rainfall_sum_4w_including_current": "Curah Hujan (4W)",
        "temperature_mean_4w_including_current": "Suhu Rata-rata (4W)",
        "humidity_mean_4w_including_current": "Kelembaban (4W)",
    },
    "Siklus Musiman": {
        "target_week_sin": "Siklus Musim (Sin)",
        "target_week_cos": "Siklus Musim (Cos)",
    }
}

ALL_PREDICTORS = {
    col: label
    for grp in FEATURE_GROUPS.values()
    for col, label in grp.items()
}

@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/titik_panas_ringkas.csv")
    
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["Tanggal"])
    
    conf_map = {
        "low": "Low", "rendah": "Low", "l": "Low",
        "medium": "Medium", "sedang": "Medium", "nominal": "Medium", "m": "Medium",
        "high": "High", "tinggi": "High", "h": "High"
    }
    df["Confidence"] = (
        df["Confidence"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(conf_map)
        .fillna(df["Confidence"].astype(str).str.strip().str.capitalize())
    )
    
    df["pulau"] = df["pulau"].astype(str).str.strip()
    df["provinsi"] = df["provinsi"].astype(str).str.strip()
    df["kabkota"] = df["kabkota"].astype(str).str.strip()
    df["sensor"] = df["sensor"].astype(str).str.strip().str.upper()
    
    df["tahun"] = df["Tanggal"].dt.year
    df["bulan"] = df["Tanggal"].dt.strftime("%b")
    df["tahun_bulan"] = df["Tanggal"].dt.strftime("%Y-%m")
    df["minggu"] = df["Tanggal"].dt.to_period("W").apply(lambda r: r.start_time.strftime("%Y-%m-%d"))

    numeric_cols = list(ALL_PREDICTORS.keys()) + ["grid_latitude", "grid_longitude"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "luas_km2" not in df.columns:
        df["luas_km2"] = df["provinsi"].map(lambda p: PROVINCE_AREA.get(p, 55000))

    return df

df_raw = load_data()

GLOBAL_MAX_CONF = int(df_raw.groupby("Confidence").size().max()) if not df_raw.empty else 10

CONFIDENCE_COLORS = {
    "Low": "#F4A261",
    "Medium": "#E76F51",
    "High": "#B5171E"
}

# ---------------------------------------------------------
# 4. FUNGSI RENDER D3.JS CHARTS (SLIDE 1 & SLIDE 2)
# ---------------------------------------------------------

# --- SLIDE 1 CHARTS ---
def render_d3_confidence(data_json, y_max_const):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #chart {{ width: 100%; height: 275px; }}
            .tooltip {{
                position: absolute; background: #2C2C2C; color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 12px;
                pointer-events: none; opacity: 0; transition: opacity 0.15s;
            }}
        </style>
    </head>
    <body>
        <div id="chart"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {data_json};
            const yMaxConst = {y_max_const};

            function draw() {{
                const container = document.getElementById("chart");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = 275;
                const margin = {{top: 25, right: 20, bottom: 35, left: 55}};

                d3.select("#chart").selectAll("*").remove();
                const svg = d3.select("#chart").append("svg").attr("width", width).attr("height", height);

                const x = d3.scaleBand()
                    .domain(data.map(d => d.Confidence))
                    .range([margin.left, width - margin.right])
                    .padding(0.38);

                const y = d3.scaleLinear()
                    .domain([0, Math.max(yMaxConst * 1.15, 5)])
                    .nice()
                    .range([height - margin.bottom, margin.top]);

                const color = d3.scaleOrdinal()
                    .domain(["Low", "Medium", "High"])
                    .range(["{CONFIDENCE_COLORS['Low']}", "{CONFIDENCE_COLORS['Medium']}", "{CONFIDENCE_COLORS['High']}"]);

                svg.append("g")
                    .attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x)).selectAll("text").style("font-size", "12px").style("font-weight", "600");
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(5));

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".bar")
                    .data(data).enter().append("rect")
                    .attr("x", d => x(d.Confidence))
                    .attr("y", d => y(d.count))
                    .attr("width", x.bandwidth())
                    .attr("height", d => Math.max(0, height - margin.bottom - y(d.count)))
                    .attr("fill", d => color(d.Confidence) || "#457B9D")
                    .attr("rx", 6)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("opacity", 0.8);
                        tooltip.style("opacity", 1)
                            .html(`<strong>Confidence: ${{d.Confidence}}</strong><br/>Jumlah: ${{d.count.toLocaleString()}} titik`)
                            .style("left", Math.min(event.pageX + 10, width - 140) + "px")
                            .style("top", (event.pageY - 28) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("opacity", 1);
                        tooltip.style("opacity", 0);
                    }});

                svg.selectAll(".label")
                    .data(data).enter().append("text")
                    .attr("x", d => x(d.Confidence) + x.bandwidth() / 2)
                    .attr("y", d => y(d.count) - 6)
                    .attr("text-anchor", "middle")
                    .style("font-size", "12px").style("font-weight", "bold")
                    .text(d => d.count.toLocaleString());
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("chart"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=280)


def render_d3_provinsi_stacked(data_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #provinsi-stacked {{ width: 100%; height: 210px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; transition: opacity 0.15s; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="provinsi-stacked"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const rawData = {data_json};
            const keys = ["Low", "Medium", "High"];
            const colorScale = d3.scaleOrdinal()
                .domain(keys)
                .range(["{CONFIDENCE_COLORS['Low']}", "{CONFIDENCE_COLORS['Medium']}", "{CONFIDENCE_COLORS['High']}"]);

            function draw() {{
                const container = document.getElementById("provinsi-stacked");
                const width = Math.max(container.getBoundingClientRect().width, 260);
                const height = 210;
                const margin = {{top: 24, right: 52, bottom: 8, left: 118}};

                d3.select("#provinsi-stacked").selectAll("*").remove();
                const svg = d3.select("#provinsi-stacked").append("svg").attr("width", width).attr("height", height);

                if (!rawData || rawData.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "12px").text("Data tidak tersedia");
                    return;
                }}

                const legend = svg.append("g").attr("transform", `translate(${{margin.left}}, 4)`);
                keys.forEach((key, i) => {{
                    const g = legend.append("g").attr("transform", `translate(${{i * 68}}, 0)`);
                    g.append("rect").attr("width", 10).attr("height", 10).attr("rx", 2).attr("fill", colorScale(key));
                    g.append("text").attr("x", 14).attr("y", 9).style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C").text(key);
                }});

                const stackedSeries = d3.stack().keys(keys)(rawData);
                const chartHeight = Math.min(height - margin.bottom, margin.top + rawData.length * 22 + 4);

                const y = d3.scaleBand().domain(rawData.map(d => d.provinsi)).range([margin.top, chartHeight]).padding(0.24);
                const maxTotal = d3.max(rawData, d => d.total) || 1;
                const x = d3.scaleLinear().domain([0, maxTotal * 1.15]).range([margin.left, width - margin.right]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).tickSize(0).tickFormat(d => d.length > 16 ? d.slice(0, 15) + "…" : d))
                    .selectAll("text").style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C");
                svg.selectAll(".domain").remove();

                const tooltip = d3.select("#tooltip");
                const barHeight = Math.min(y.bandwidth(), 18);

                svg.selectAll(".serie").data(stackedSeries).enter().append("g")
                    .attr("fill", d => colorScale(d.key))
                    .selectAll("rect")
                    .data(d => d.map(item => ({{ key: d.key, x0: item[0], x1: item[1], data: item.data }})))
                    .enter().append("rect")
                    .filter(d => (d.x1 - d.x0) > 0)
                    .attr("y", d => y(d.data.provinsi))
                    .attr("x", d => x(d.x0))
                    .attr("height", barHeight)
                    .attr("width", d => Math.max(2, x(d.x1) - x(d.x0)))
                    .attr("stroke", "#FFFDF9").attr("stroke-width", 0.7)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("opacity", 0.8);
                        const val = d.x1 - d.x0;
                        tooltip.style("opacity", 1)
                            .html(`<strong>${{d.data.provinsi}}</strong><br/>${{d.key}}: ${{val.toLocaleString()}} titik<br/>Total: ${{d.data.total.toLocaleString()}}`)
                            .style("left", Math.min(event.pageX + 8, width - 160) + "px")
                            .style("top", Math.max(0, event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("opacity", 1);
                        tooltip.style("opacity", 0);
                    }});

                svg.selectAll(".val-label").data(rawData).enter().append("text")
                    .attr("x", d => x(d.total) + 5)
                    .attr("y", d => y(d.provinsi) + barHeight / 2 + 3.5)
                    .style("font-size", "10.5px").style("font-weight", "600").style("fill", "#2C2C2C")
                    .text(d => d.total.toLocaleString());
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("provinsi-stacked"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=212)


def render_d3_trend(data_json, active_metrics):
    metrics_json = json.dumps(active_metrics)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #trend-chart {{ width: 100%; height: 245px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.92); color: #fff;
                padding: 8px 12px; border-radius: 6px; font-size: 12px;
                pointer-events: none; opacity: 0; z-index: 10;
            }}
        </style>
    </head>
    <body>
        <div id="trend-chart"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {data_json};
            const activeMetrics = {metrics_json};

            function draw() {{
                const container = document.getElementById("trend-chart");
                const width = Math.max(container.getBoundingClientRect().width, 500);
                const height = 245;
                const margin = {{top: 30, right: 30, bottom: 32, left: 55}};

                d3.select("#trend-chart").selectAll("*").remove();
                const svg = d3.select("#trend-chart").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0 || activeMetrics.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "13px").style("fill", "#555")
                        .text("Pilih minimal satu variabel pada Checklist di kanan");
                    return;
                }}

                const metricConfig = {{
                    "Total Hotspot": {{ key: "total_hotspot", color: "#1D3557" }},
                    "High Confidence": {{ key: "High", color: "{CONFIDENCE_COLORS['High']}" }},
                    "Medium Confidence": {{ key: "Medium", color: "{CONFIDENCE_COLORS['Medium']}" }},
                    "Low Confidence": {{ key: "Low", color: "{CONFIDENCE_COLORS['Low']}" }}
                }};

                let maxVal = 0;
                data.forEach(d => {{
                    activeMetrics.forEach(m => {{
                        const val = Number(d[metricConfig[m].key]) || 0;
                        if (val > maxVal) maxVal = val;
                    }});
                }});

                const x = d3.scalePoint().domain(data.map(d => d.tahun_bulan)).range([margin.left, width - margin.right]).padding(0.25);
                const y = d3.scaleLinear().domain([0, Math.max(maxVal * 1.15, 5)]).nice().range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(5).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                const tickStep = Math.max(1, Math.ceil(data.length / 12));
                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x).tickValues(x.domain().filter((d, i) => i % tickStep === 0)));
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(5));

                activeMetrics.forEach((m, idx) => {{
                    const cfg = metricConfig[m];
                    if (!cfg) return;

                    if (data.length > 1) {{
                        const line = d3.line()
                            .x(d => x(d.tahun_bulan))
                            .y(d => y(Number(d[cfg.key]) || 0))
                            .curve(d3.curveMonotoneX);
                        svg.append("path").datum(data).attr("fill", "none").attr("stroke", cfg.color).attr("stroke-width", 2.5).attr("d", line);
                    }}

                    svg.selectAll(`.dot-${{cfg.key}}`).data(data).enter().append("circle")
                        .attr("cx", d => x(d.tahun_bulan)).attr("cy", d => y(Number(d[cfg.key]) || 0))
                        .attr("r", 4.5).attr("fill", cfg.color).attr("stroke", "#FFFDF9").attr("stroke-width", 1.5);

                    const leg = svg.append("g").attr("transform", `translate(${{margin.left + idx * 155}}, 8)`);
                    leg.append("line").attr("x1", 0).attr("x2", 16).attr("y1", 6).attr("y2", 6).attr("stroke", cfg.color).attr("stroke-width", 3);
                    leg.append("text").attr("x", 22).attr("y", 10).style("font-size", "11px").style("font-weight", "600").text(m);
                }});

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".hover-zone").data(data).enter().append("rect")
                    .attr("x", d => x(d.tahun_bulan) - 12).attr("y", margin.top).attr("width", 24).attr("height", height - margin.top - margin.bottom)
                    .attr("fill", "transparent")
                    .on("mouseover", function(event, d) {{
                        let html = `<strong>Periode: ${{d.tahun_bulan}}</strong><br/>`;
                        activeMetrics.forEach(m => {{
                            html += `${{m}}: ${{(Number(d[metricConfig[m].key]) || 0).toLocaleString()}}<br/>`;
                        }});
                        tooltip.style("opacity", 1).html(html)
                            .style("left", Math.min(event.pageX + 12, width - 175) + "px")
                            .style("top", (event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{ tooltip.style("opacity", 0); }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("trend-chart"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=250)


# --- SLIDE 2 CHARTS ---
def render_d3_spatial_map(choropleth_json, grid_points_json, mode):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <script src="https://d3js.org/d3-hexbin.v0.2.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #map-box {{ width: 100%; height: 240px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 7px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="map-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const choroData = {choropleth_json};
            const gridData = {grid_points_json};
            const mode = "{mode}";

            function draw() {{
                const container = document.getElementById("map-box");
                const width = Math.max(container.getBoundingClientRect().width, 280);
                const height = 240;
                const margin = {{top: 15, right: 15, bottom: 25, left: 32}};

                d3.select("#map-box").selectAll("*").remove();
                const svg = d3.select("#map-box").append("svg").attr("width", width).attr("height", height);
                const tooltip = d3.select("#tooltip");

                const allLons = gridData.map(d => d.lon).concat(choroData.map(d => d.lon)).filter(v => !isNaN(v));
                const allLats = gridData.map(d => d.lat).concat(choroData.map(d => d.lat)).filter(v => !isNaN(v));

                const lonExtent = allLons.length ? [d3.min(allLons) - 1.5, d3.max(allLons) + 1.5] : [94.5, 141.5];
                const latExtent = allLats.length ? [d3.min(allLats) - 1.2, d3.max(allLats) + 1.2] : [-11.2, 6.2];

                const x = d3.scaleLinear().domain(lonExtent).range([margin.left, width - margin.right]);
                const y = d3.scaleLinear().domain(latExtent).range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x).ticks(5).tickFormat(d => d.toFixed(0) + "°E"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(4).tickFormat(d => d.toFixed(0) + "°"))
                    .selectAll("text").style("font-size", "9.5px").style("fill", "#666");
                svg.selectAll(".domain").attr("stroke", "#CCC");

                if (mode === "Peta Choropleth (Kepadatan Wilayah)") {{
                    const maxDensity = d3.max(choroData, d => d.densitas) || 1;
                    const color = d3.scaleSequential(d3.interpolateYlOrRd).domain([0, maxDensity]);
                    const rScale = d3.scaleSqrt().domain([0, d3.max(choroData, d => d.luas_km2) || 1]).range([9, 25]);

                    svg.selectAll(".region-tile")
                        .data(choroData)
                        .enter().append("rect")
                        .attr("x", d => x(d.lon) - rScale(d.luas_km2))
                        .attr("y", d => y(d.lat) - rScale(d.luas_km2) * 0.7)
                        .attr("width", d => rScale(d.luas_km2) * 2)
                        .attr("height", d => rScale(d.luas_km2) * 1.4)
                        .attr("rx", 6)
                        .attr("fill", d => color(d.densitas))
                        .attr("stroke", "#2C2C2C")
                        .attr("stroke-width", 1.1)
                        .attr("opacity", 0.88)
                        .on("mouseover", function(event, d) {{
                            d3.select(this).attr("stroke-width", 2.2).attr("opacity", 1);
                            tooltip.style("opacity", 1)
                                .html(`<strong>${{d.provinsi}}</strong><br/>Total Hotspot: ${{d.count.toLocaleString()}}<br/>Luas: ${{d.luas_km2.toLocaleString()}} km²<br/>Kepadatan: ${{d.densitas.toFixed(2)}} / 1.000 km²`)
                                .style("left", Math.min(event.pageX + 10, width - 175) + "px")
                                .style("top", Math.max(5, event.pageY - 45) + "px");
                        }})
                        .on("mouseout", function() {{
                            d3.select(this).attr("stroke-width", 1.1).attr("opacity", 0.88);
                            tooltip.style("opacity", 0);
                        }});
                }} else {{
                    const hexbin = d3.hexbin()
                        .x(d => x(d.lon))
                        .y(d => y(d.lat))
                        .radius(10)
                        .extent([[margin.left, margin.top], [width - margin.right, height - margin.bottom]]);

                    const bins = hexbin(gridData);
                    const maxBin = d3.max(bins, b => d3.sum(b, item => item.weight)) || 1;
                    const colorHex = d3.scaleSequential(d3.interpolateOrRd).domain([0, maxBin]);

                    svg.append("g")
                        .selectAll("path")
                        .data(bins)
                        .enter().append("path")
                        .attr("d", hexbin.hexagon())
                        .attr("transform", d => `translate(${{d.x}},${{d.y}})`)
                        .attr("fill", d => colorHex(d3.sum(d, item => item.weight)))
                        .attr("stroke", "#2C2C2C")
                        .attr("stroke-width", 0.7)
                        .on("mouseover", function(event, d) {{
                            d3.select(this).attr("stroke-width", 1.8);
                            const totalPts = d3.sum(d, item => item.weight);
                            tooltip.style("opacity", 1)
                                .html(`<strong>Sel Hexbin Grid</strong><br/>Akumulasi Hotspot: ${{totalPts.toLocaleString()}}<br/>Observasi Grid: ${{d.length}}`)
                                .style("left", Math.min(event.pageX + 10, width - 165) + "px")
                                .style("top", Math.max(5, event.pageY - 40) + "px");
                        }})
                        .on("mouseout", function() {{
                            d3.select(this).attr("stroke-width", 0.7);
                            tooltip.style("opacity", 0);
                        }});
                }}
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("map-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=244)


def render_d3_radar(radar_json, axis_labels):
    axes_json = json.dumps(axis_labels)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #radar-box {{ width: 100%; height: 225px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="radar-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const series = {radar_json};
            const features = {axes_json};
            const colorMap = {{
                "Low": "{CONFIDENCE_COLORS['Low']}",
                "Medium": "{CONFIDENCE_COLORS['Medium']}",
                "High": "{CONFIDENCE_COLORS['High']}"
            }};

            function draw() {{
                const container = document.getElementById("radar-box");
                const width = Math.max(container.getBoundingClientRect().width, 260);
                const height = 225;
                const radius = Math.min(width, height) / 2 - 40;

                d3.select("#radar-box").selectAll("*").remove();
                const svg = d3.select("#radar-box").append("svg").attr("width", width).attr("height", height);

                if (!features || features.length < 3 || !series || series.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", height / 2)
                        .attr("text-anchor", "middle").style("font-size", "11.5px").style("fill", "#555")
                        .text("Data atau level prediksi belum mencukupi");
                    return;
                }}

                const g = svg.append("g").attr("transform", `translate(${{width / 2}}, ${{height / 2 + 10}})`);
                const angleSlice = (Math.PI * 2) / features.length;
                const rScale = d3.scaleLinear().domain([0, 1]).range([0, radius]);

                [0.25, 0.5, 0.75, 1.0].forEach(lvl => {{
                    g.append("circle").attr("r", rScale(lvl)).attr("fill", "none")
                        .attr("stroke", "#D8D0C5").attr("stroke-dasharray", "2,2");
                }});

                features.forEach((f, i) => {{
                    const angle = i * angleSlice - Math.PI / 2;
                    g.append("line").attr("x1", 0).attr("y1", 0)
                        .attr("x2", rScale(1) * Math.cos(angle))
                        .attr("y2", rScale(1) * Math.sin(angle))
                        .attr("stroke", "#C5BDB2");
                    g.append("text")
                        .attr("x", rScale(1.2) * Math.cos(angle))
                        .attr("y", rScale(1.2) * Math.sin(angle) + 3)
                        .attr("text-anchor", "middle")
                        .style("font-size", "9.5px").style("font-weight", "600").style("fill", "#2C2C2C")
                        .text(f);
                }});

                const radarLine = d3.lineRadial()
                    .radius(d => rScale(d.value))
                    .angle((d, i) => i * angleSlice)
                    .curve(d3.curveLinearClosed);

                const tooltip = d3.select("#tooltip");

                series.forEach((s, idx) => {{
                    const c = colorMap[s.level] || "#1D3557";
                    g.append("path").datum(s.axes).attr("d", radarLine)
                        .attr("fill", c).attr("fill-opacity", 0.22)
                        .attr("stroke", c).attr("stroke-width", 2.2);

                    g.selectAll(`.pt-${{s.level}}`).data(s.axes).enter().append("circle")
                        .attr("cx", (d, i) => rScale(d.value) * Math.cos(i * angleSlice - Math.PI / 2))
                        .attr("cy", (d, i) => rScale(d.value) * Math.sin(i * angleSlice - Math.PI / 2))
                        .attr("r", 3.5).attr("fill", c)
                        .on("mouseover", function(event, d) {{
                            tooltip.style("opacity", 1)
                                .html(`<strong>Level: ${{s.level}}</strong><br/>${{d.axis}}: ${{d.raw}} (Skor: ${{d.value.toFixed(2)}})`)
                                .style("left", Math.min(event.pageX + 8, width - 155) + "px")
                                .style("top", Math.max(5, event.pageY - 35) + "px");
                        }})
                        .on("mouseout", () => tooltip.style("opacity", 0));

                    const leg = svg.append("g").attr("transform", `translate(${{12 + idx * 75}}, 6)`);
                    leg.append("rect").attr("width", 10).attr("height", 10).attr("rx", 2).attr("fill", c);
                    leg.append("text").attr("x", 14).attr("y", 9).style("font-size", "10.5px").style("font-weight", "600").text(s.level);
                }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("radar-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=228)


def render_d3_single_col_correlation(corr_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow-y: auto; overflow-x: hidden; }}
            #corr-single {{ width: 100%; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="corr-single"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {corr_json};

            function draw() {{
                const container = document.getElementById("corr-single");
                const width = Math.max(container.getBoundingClientRect().width, 240);
                const rowH = 22;
                const margin = {{top: 22, right: 16, bottom: 8, left: 145}};
                const height = margin.top + data.length * rowH + margin.bottom;

                d3.select("#corr-single").selectAll("*").remove();
                const svg = d3.select("#corr-single").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0) {{
                    svg.append("text").attr("x", width / 2).attr("y", 60)
                        .attr("text-anchor", "middle").style("font-size", "11.5px").text("Data tidak tersedia");
                    return;
                }}

                const y = d3.scaleBand()
                    .domain(data.map(d => d.label))
                    .range([margin.top, height - margin.bottom])
                    .padding(0.14);

                const colWidth = Math.min(95, width - margin.left - margin.right);
                const colX = margin.left;

                const color = d3.scaleLinear()
                    .domain([-1, 0, 1])
                    .range(["#2B5B84", "#F7F3ED", "#B5171E"]);

                // Header kolom tunggal: Hotspot (t+1)
                svg.append("text")
                    .attr("x", colX + colWidth / 2)
                    .attr("y", 13)
                    .attr("text-anchor", "middle")
                    .style("font-size", "10.5px")
                    .style("font-weight", "800")
                    .style("fill", "#2C2C2C")
                    .text("Hotspot (t+1)");

                // Label variabel di sumbu Y
                svg.append("g")
                    .attr("transform", `translate(${{margin.left - 6}},0)`)
                    .call(d3.axisLeft(y).tickSize(0))
                    .selectAll("text")
                    .style("font-size", "10px")
                    .style("font-weight", "600")
                    .style("fill", "#2C2C2C");
                svg.selectAll(".domain").remove();

                const tooltip = d3.select("#tooltip");

                // Sel 1 kolom
                svg.selectAll(".cell")
                    .data(data).enter().append("rect")
                    .attr("x", colX)
                    .attr("y", d => y(d.label))
                    .attr("width", colWidth)
                    .attr("height", y.bandwidth())
                    .attr("rx", 4)
                    .style("fill", d => color(d.val))
                    .style("stroke", "#2C2C2C")
                    .style("stroke-width", 0.8)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).style("stroke-width", 1.8);
                        tooltip.style("opacity", 1)
                            .html(`<strong>${{d.label}}</strong><br/>Kelompok: ${{d.group}}<br/>Korelasi ke Hotspot (t+1): <strong>${{d.val.toFixed(3)}}</strong>`)
                            .style("left", Math.min(event.pageX + 8, width - 175) + "px")
                            .style("top", Math.max(5, event.pageY - 40) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).style("stroke-width", 0.8);
                        tooltip.style("opacity", 0);
                    }});

                // Nilai korelasi di dalam sel
                svg.selectAll(".val-txt")
                    .data(data).enter().append("text")
                    .attr("x", colX + colWidth / 2)
                    .attr("y", d => y(d.label) + y.bandwidth() / 2 + 3.5)
                    .attr("text-anchor", "middle")
                    .style("font-size", "10px")
                    .style("font-weight", "700")
                    .style("fill", d => Math.abs(d.val) > 0.5 ? "#FFF" : "#1E1E1E")
                    .text(d => (d.val >= 0 ? "+" : "") + d.val.toFixed(2));
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("corr-single"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=235)


def render_d3_histogram(hist_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #hist-box {{ width: 100%; height: 225px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="hist-box"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const data = {hist_json};

            function draw() {{
                const container = document.getElementById("hist-box");
                const width = Math.max(container.getBoundingClientRect().width, 220);
                const height = 225;
                const margin = {{top: 18, right: 15, bottom: 38, left: 42}};

                d3.select("#hist-box").selectAll("*").remove();
                const svg = d3.select("#hist-box").append("svg").attr("width", width).attr("height", height);

                if (!data || data.length === 0) return;

                const x = d3.scaleBand().domain(data.map(d => d.bin)).range([margin.left, width - margin.right]).padding(0.18);
                const y = d3.scaleLinear().domain([0, (d3.max(data, d => d.freq) || 5) * 1.15]).nice().range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{margin.left}},0)`)
                    .call(d3.axisLeft(y).ticks(4).tickSize(-(width - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`)
                    .call(d3.axisBottom(x))
                    .selectAll("text").style("font-size", "9.5px").style("font-weight", "600");
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(4));

                const tooltip = d3.select("#tooltip");
                svg.selectAll(".hbar").data(data).enter().append("rect")
                    .attr("x", d => x(d.bin))
                    .attr("y", d => y(d.freq))
                    .attr("width", x.bandwidth())
                    .attr("height", d => Math.max(0, height - margin.bottom - y(d.freq)))
                    .attr("fill", "#E76F51")
                    .attr("stroke", "#2C2C2C").attr("stroke-width", 0.8)
                    .attr("rx", 4)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("fill", "#B5171E");
                        tooltip.style("opacity", 1)
                            .html(`<strong>Rentang: ${{d.bin}} titik</strong><br/>Frekuensi: ${{d.freq}} observasi`)
                            .style("left", Math.min(event.pageX + 8, width - 145) + "px")
                            .style("top", Math.max(5, event.pageY - 35) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("fill", "#E76F51");
                        tooltip.style("opacity", 0);
                    }});
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("hist-box"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=228)


def render_d3_rain_analysis(scatter_json, prob_json):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://d3js.org/d3.v7.min.js"></script>
        <style>
            html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: sans-serif; background: transparent; overflow: hidden; }}
            #rain-split {{ width: 100%; height: 270px; }}
            .tooltip {{
                position: absolute; background: rgba(44,44,44,0.95); color: #fff;
                padding: 6px 10px; border-radius: 6px; font-size: 11px;
                pointer-events: none; opacity: 0; z-index: 20;
            }}
        </style>
    </head>
    <body>
        <div id="rain-split"></div>
        <div class="tooltip" id="tooltip"></div>
        <script>
            const scatterData = {scatter_json};
            const probData = {prob_json};

            function draw() {{
                const container = document.getElementById("rain-split");
                const totalWidth = Math.max(container.getBoundingClientRect().width, 520);
                const height = 270;
                const halfW = totalWidth / 2;
                const margin = {{top: 28, right: 22, bottom: 38, left: 48}};

                d3.select("#rain-split").selectAll("*").remove();
                const svg = d3.select("#rain-split").append("svg").attr("width", totalWidth).attr("height", height);
                const tooltip = d3.select("#tooltip");

                svg.append("line")
                    .attr("x1", halfW).attr("x2", halfW).attr("y1", 8).attr("y2", height - 8)
                    .attr("stroke", "#D8D0C5").attr("stroke-dasharray", "4,4");

                // KIRI: DIAGRAM PENCAR
                svg.append("text").attr("x", halfW / 2).attr("y", 14).attr("text-anchor", "middle")
                    .style("font-size", "11.5px").style("font-weight", "700").style("fill", "#2C2C2C")
                    .text("Diagram Pencar: Curah Hujan (1W) vs Hotspot");

                const x1 = d3.scaleLinear()
                    .domain([0, (d3.max(scatterData, d => d.rain) || 100) * 1.08])
                    .range([margin.left, halfW - margin.right]);
                const y1 = d3.scaleLinear()
                    .domain([0, (d3.max(scatterData, d => d.hotspot) || 10) * 1.15])
                    .nice()
                    .range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`).call(d3.axisBottom(x1).ticks(5));
                svg.append("g").attr("transform", `translate(${{margin.left}},0)`).call(d3.axisLeft(y1).ticks(5));

                svg.append("text").attr("x", (margin.left + halfW - margin.right) / 2).attr("y", height - 6)
                    .attr("text-anchor", "middle").style("font-size", "10px").style("fill", "#555").text("rainfall_sum_week (mm)");

                svg.selectAll(".dot").data(scatterData).enter().append("circle")
                    .attr("cx", d => x1(d.rain))
                    .attr("cy", d => y1(d.hotspot))
                    .attr("r", 4)
                    .attr("fill", "#2B5B84")
                    .attr("opacity", 0.65)
                    .on("mouseover", function(event, d) {{
                        d3.select(this).attr("r", 6.5).attr("opacity", 1).attr("fill", "#B5171E");
                        tooltip.style("opacity", 1)
                            .html(`Curah Hujan: <strong>${{d.rain}} mm</strong><br/>Hotspot Mingguan: <strong>${{d.hotspot}}</strong>`)
                            .style("left", Math.min(event.pageX + 10, totalWidth - 160) + "px")
                            .style("top", Math.max(5, event.pageY - 35) + "px");
                    }})
                    .on("mouseout", function() {{
                        d3.select(this).attr("r", 4).attr("opacity", 0.65).attr("fill", "#2B5B84");
                        tooltip.style("opacity", 0);
                    }});

                // KANAN: KURVA PELUANG
                const offsetX = halfW;
                svg.append("text").attr("x", offsetX + halfW / 2).attr("y", 14).attr("text-anchor", "middle")
                    .style("font-size", "11.5px").style("font-weight", "700").style("fill", "#2C2C2C")
                    .text("Kurva Peluang Kemunculan Hotspot Tinggi");

                const x2 = d3.scaleLinear()
                    .domain([0, (d3.max(probData, d => d.rain) || 100) * 1.05])
                    .range([offsetX + margin.left, totalWidth - margin.right]);
                const y2 = d3.scaleLinear()
                    .domain([0, 1])
                    .range([height - margin.bottom, margin.top]);

                svg.append("g").attr("transform", `translate(${{offsetX + margin.left}},0)`)
                    .call(d3.axisLeft(y2).ticks(4).tickSize(-(halfW - margin.left - margin.right)).tickFormat(""))
                    .selectAll("line").attr("stroke", "#E5DFD7").attr("stroke-dasharray", "3,3");
                svg.selectAll(".domain").remove();

                svg.append("g").attr("transform", `translate(0,${{height - margin.bottom}})`).call(d3.axisBottom(x2).ticks(5));
                svg.append("g").attr("transform", `translate(${{offsetX + margin.left}},0)`)
                    .call(d3.axisLeft(y2).ticks(4).tickFormat(d => (d * 100) + "%"));

                svg.append("text").attr("x", offsetX + (margin.left + halfW - margin.right) / 2).attr("y", height - 6)
                    .attr("text-anchor", "middle").style("font-size", "10px").style("fill", "#555").text("rainfall_sum_week (mm)");

                const area = d3.area().x(d => x2(d.rain)).y0(height - margin.bottom).y1(d => y2(d.prob)).curve(d3.curveMonotoneX);
                const line = d3.line().x(d => x2(d.rain)).y(d => y2(d.prob)).curve(d3.curveMonotoneX);

                svg.append("path").datum(probData).attr("fill", "#B5171E").attr("fill-opacity", 0.16).attr("d", area);
                svg.append("path").datum(probData).attr("fill", "none").attr("stroke", "#B5171E").attr("stroke-width", 2.8).attr("d", line);

                svg.selectAll(".prob-pt").data(probData).enter().append("circle")
                    .attr("cx", d => x2(d.rain))
                    .attr("cy", d => y2(d.prob))
                    .attr("r", 4.5)
                    .attr("fill", "#B5171E")
                    .attr("stroke", "#FFFDF9").attr("stroke-width", 1.5)
                    .on("mouseover", function(event, d) {{
                        tooltip.style("opacity", 1)
                            .html(`Curah Hujan: <strong>${{d.rain}} mm</strong><br/>Peluang Hotspot Tinggi: <strong>${{(d.prob * 100).toFixed(1)}}%</strong>`)
                            .style("left", Math.min(event.pageX + 10, totalWidth - 170) + "px")
                            .style("top", Math.max(5, event.pageY - 35) + "px");
                    }})
                    .on("mouseout", () => tooltip.style("opacity", 0));
            }}
            draw();
            new ResizeObserver(draw).observe(document.getElementById("rain-split"));
        </script>
    </body>
    </html>
    """
    st.iframe(html_code, height=274)


# =========================================================
# 5. HALAMAN 1 (SLIDE 1): OVERVIEW, CONFIDENCE & TREN WAKTU
# =========================================================
if slide_aktif.startswith("Slide 1"):
    col_kiri, col_tengah, col_kanan = st.columns([1.1, 1.6, 1.3], gap="medium")

    with col_kanan:
        with st.container(border=True):
            st.markdown('<div class="section-header">Interval Waktu</div>', unsafe_allow_html=True)
            tahun_tersedia = sorted(df_raw["tahun"].unique())
            
            if len(tahun_tersedia) > 1:
                rentang_tahun = st.select_slider(
                    "Pilih Rentang Tahun",
                    options=tahun_tersedia,
                    value=(min(tahun_tersedia), max(tahun_tersedia)),
                    label_visibility="collapsed"
                )
                df_filtered = df_raw[
                    (df_raw["tahun"] >= rentang_tahun[0]) & 
                    (df_raw["tahun"] <= rentang_tahun[1])
                ]
                jml_tahun = max(1, (rentang_tahun[1] - rentang_tahun[0] + 1))
            else:
                st.markdown(f"<div style='text-align:center;font-weight:700;'>Tahun: {tahun_tersedia[0]}</div>", unsafe_allow_html=True)
                df_filtered = df_raw.copy()
                jml_tahun = 1

    with col_kiri:
        with st.container(border=True):
            total_hotspot = f"{len(df_filtered):,}"
            pulau_top = df_filtered["pulau"].value_counts().idxmax() if not df_filtered.empty else "-"
            avg_tahun = f"{len(df_filtered) / jml_tahun:,.1f}"
            bulan_puncak = df_filtered["bulan"].value_counts().idxmax() if not df_filtered.empty else "-"

            st.markdown(f"""
            <div class="kpi-pill">
                <div class="kpi-title">Count Hotspot</div>
                <div class="kpi-value">{total_hotspot}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Pulau Tertinggi</div>
                <div class="kpi-value">{pulau_top}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Average / Tahun</div>
                <div class="kpi-value">{avg_tahun}</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-title">Bulan Puncak</div>
                <div class="kpi-value">{bulan_puncak}</div>
            </div>
            """, unsafe_allow_html=True)

    with col_tengah:
        with st.container(border=True):
            st.markdown('<div class="section-header">Confidence dibandingkan jumlah hotspotnya</div>', unsafe_allow_html=True)
            conf_df = (
                df_filtered.groupby("Confidence")
                .size()
                .reindex(["Low", "Medium", "High"], fill_value=0)
                .reset_index(name="count")
            )
            render_d3_confidence(conf_df.to_json(orient="records"), GLOBAL_MAX_CONF)

    with col_kanan:
        with st.container(border=True):
            st.markdown('<div class="section-header">Top 8 Provinsi Tertinggi (Stacked Confidence)</div>', unsafe_allow_html=True)
            if not df_filtered.empty:
                provinsi_pivot = (
                    df_filtered.groupby(["provinsi", "Confidence"])
                    .size()
                    .unstack(fill_value=0)
                    .reset_index()
                )
                for col in ["Low", "Medium", "High"]:
                    if col not in provinsi_pivot.columns:
                        provinsi_pivot[col] = 0
                    provinsi_pivot[col] = provinsi_pivot[col].astype(int)
                        
                provinsi_pivot["total"] = (
                    provinsi_pivot["Low"] + provinsi_pivot["Medium"] + provinsi_pivot["High"]
                )
                provinsi_pivot = (
                    provinsi_pivot[["provinsi", "Low", "Medium", "High", "total"]]
                    .sort_values("total", ascending=False)
                    .head(8)
                )
                provinsi_json = provinsi_pivot.to_json(orient="records")
            else:
                provinsi_json = "[]"
                
            render_d3_provinsi_stacked(provinsi_json)

    col_bawah_kiri, col_bawah_kanan = st.columns([4.2, 1.0], gap="medium")

    with col_bawah_kanan:
        with st.container(border=True, height=320):
            st.markdown('<div class="section-header">Checklist Data</div>', unsafe_allow_html=True)
            cb_total = st.checkbox("Total Hotspot", value=True)
            cb_high = st.checkbox("High Confidence", value=True)
            cb_med = st.checkbox("Medium Confidence", value=False)
            cb_low = st.checkbox("Low Confidence", value=False)
            
            active_metrics = []
            if cb_total: active_metrics.append("Total Hotspot")
            if cb_high: active_metrics.append("High Confidence")
            if cb_med: active_metrics.append("Medium Confidence")
            if cb_low: active_metrics.append("Low Confidence")

    with col_bawah_kiri:
        with st.container(border=True, height=320):
            st.markdown('<div class="section-header">Tren Line Chart</div>', unsafe_allow_html=True)
            if not df_filtered.empty:
                trend_pivot = (
                    df_filtered.groupby(["tahun_bulan", "Confidence"])
                    .size()
                    .unstack(fill_value=0)
                    .reset_index()
                )
                for col in ["Low", "Medium", "High"]:
                    if col not in trend_pivot.columns:
                        trend_pivot[col] = 0
                        
                trend_pivot["total_hotspot"] = trend_pivot["Low"] + trend_pivot["Medium"] + trend_pivot["High"]
                trend_pivot = trend_pivot.sort_values("tahun_bulan")
                trend_json = trend_pivot.to_json(orient="records")
            else:
                trend_json = "[]"
                
            render_d3_trend(trend_json, active_metrics)


# =========================================================
# 6. HALAMAN 2 (SLIDE 2): SPASIAL, RADAR, KORELASI 1 KOLOM & HUJAN
# =========================================================
else:
    s2_top_kiri, s2_top_tengah, s2_top_kanan = st.columns([1.25, 1.35, 1.25], gap="medium")

    # 1. Kiri Atas: Peta Choropleth & Hexbin (Menggunakan grid_longitude & grid_latitude)
    with s2_top_kiri:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Sebaran Titik Panas (Grid Lokasi & Luas Wilayah)</div>', unsafe_allow_html=True)
            mode_peta = st.radio(
                "Mode Peta",
                ["Peta Choropleth (Kepadatan Wilayah)", "Peta Hexbin (Klaster Spasial)"],
                horizontal=True,
                label_visibility="collapsed"
            )

            count_col = "hotspot_count_week" if "hotspot_count_week" in df_raw.columns else None
            if count_col:
                choro_df = (
                    df_raw.groupby(["provinsi", "luas_km2"])
                    .agg(
                        count=(count_col, "sum"),
                        lon=("grid_longitude", "mean"),
                        lat=("grid_latitude", "mean")
                    )
                    .reset_index()
                )
                grid_sample = (
                    df_raw[["grid_longitude", "grid_latitude", count_col]]
                    .dropna()
                    .rename(columns={"grid_longitude": "lon", "grid_latitude": "lat", count_col: "weight"})
                    .sample(min(2000, len(df_raw)), random_state=42)
                )
            else:
                choro_df = (
                    df_raw.groupby(["provinsi", "luas_km2"])
                    .agg(count=("Confidence", "size"), lon=("grid_longitude", "mean"), lat=("grid_latitude", "mean"))
                    .reset_index()
                )
                grid_sample = (
                    df_raw[["grid_longitude", "grid_latitude"]]
                    .dropna()
                    .rename(columns={"grid_longitude": "lon", "grid_latitude": "lat"})
                    .assign(weight=1)
                    .sample(min(2000, len(df_raw)), random_state=42)
                )

            choro_df["densitas"] = (choro_df["count"] / choro_df["luas_km2"]) * 1000
            render_d3_spatial_map(
                choro_df.dropna().to_json(orient="records"),
                grid_sample.to_json(orient="records"),
                mode_peta
            )

    # 2. Tengah Atas: Radar Chart per Kelompok Fitur & Level Prediksi
    with s2_top_tengah:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Radar Chart: Profil Faktor per Level Prediksi</div>', unsafe_allow_html=True)
            c_rad1, c_rad2 = st.columns([1.4, 1.1])
            with c_rad1:
                selected_levels = st.multiselect(
                    "Level Prediksi",
                    options=["Low", "Medium", "High"],
                    default=["Low", "Medium", "High"],
                    label_visibility="collapsed"
                )
            with c_rad2:
                kelompok_radar = st.selectbox(
                    "Kelompok Fitur",
                    options=["Meteorologi 1 Minggu", "Akumulasi Iklim 4 Minggu", "Historis Hotspot (Lag)"],
                    label_visibility="collapsed"
                )

            fitur_dict = {
                col: lbl for col, lbl in FEATURE_GROUPS[kelompok_radar].items()
                if col in df_raw.columns
            }
            fitur_cols = list(fitur_dict.keys())
            fitur_lbls = list(fitur_dict.values())

            radar_payload = []
            if len(fitur_cols) >= 3:
                mins = df_raw[fitur_cols].min()
                maxs = df_raw[fitur_cols].max()

                for lvl in selected_levels:
                    sub = df_raw[df_raw["Confidence"] == lvl]
                    if sub.empty:
                        continue
                    means = sub[fitur_cols].mean()
                    axes_list = []
                    for col_name, lbl in zip(fitur_cols, fitur_lbls):
                        denom = (maxs[col_name] - mins[col_name]) or 1
                        norm_val = float(np.clip((means[col_name] - mins[col_name]) / denom, 0.05, 1.0))
                        axes_list.append({
                            "axis": lbl,
                            "value": norm_val,
                            "raw": round(float(means[col_name]), 2)
                        })
                    radar_payload.append({"level": lvl, "axes": axes_list})

            render_d3_radar(json.dumps(radar_payload), fitur_lbls)

    # 3. Kanan Atas: Correlation 1 Kolom (Hanya Relasi ke Hotspot Minggu Depan t+1)
    with s2_top_kanan:
        with st.container(border=True, height=335):
            st.markdown('<div class="section-header">Correlation: Variabel vs Hotspot Minggu Depan (t+1)</div>', unsafe_allow_html=True)
            grup_filter = st.selectbox(
                "Filter Kelompok Variabel",
                options=["Semua Kelompok"] + list(FEATURE_GROUPS.keys()),
                label_visibility="collapsed"
            )

            # Hitung target Hotspot Minggu Depan (t+1) per grid & minggu
            df_corr = df_raw.sort_values(["grid_latitude", "grid_longitude", "minggu"]).copy()
            target_base = "hotspot_count_week" if "hotspot_count_week" in df_corr.columns else None

            if target_base:
                df_corr["hotspot_next_week"] = (
                    df_corr.groupby(["grid_latitude", "grid_longitude"])[target_base].shift(-1)
                )
            else:
                weekly_cnt = df_corr.groupby("minggu").size().rename("wk_cnt")
                df_corr = df_corr.merge(weekly_cnt, on="minggu")
                df_corr["hotspot_next_week"] = df_corr["wk_cnt"].shift(-1)

            if grup_filter == "Semua Kelompok":
                selected_groups = FEATURE_GROUPS.items()
            else:
                selected_groups = [(grup_filter, FEATURE_GROUPS[grup_filter])]

            corr_rows = []
            for grp_name, cols_map in selected_groups:
                for col, lbl in cols_map.items():
                    if col in df_corr.columns:
                        r_val = df_corr[col].corr(df_corr["hotspot_next_week"])
                        if pd.notna(r_val):
                            corr_rows.append({
                                "var": col,
                                "label": lbl,
                                "group": grp_name,
                                "val": float(r_val)
                            })

            # Urutkan berdasarkan kekuatan hubungan absolut terbesar ke terkecil
            corr_rows = sorted(corr_rows, key=lambda x: abs(x["val"]), reverse=True)
            render_d3_single_col_correlation(json.dumps(corr_rows))

    # --- BARIS BAWAH: FILTER METODE + HISTOGRAM | CURAH HUJAN (SCATTER & KURVA PELUANG) ---
    s2_bot_kiri, s2_bot_kanan = st.columns([1.25, 2.6], gap="medium")

    # 4. Kiri Bawah: Filter Metode (MODIS, VIIRS, Both) + Histogram Distribusi Jumlah Titik Panas
    with s2_bot_kiri:
        with st.container(border=True):
            st.markdown('<div class="section-header">Hotspot berdasarkan Metode</div>', unsafe_allow_html=True)
            metode_pilihan = st.radio(
                "Filter Sensor",
                options=["Both", "MODIS", "VIIRS"],
                horizontal=True,
                label_visibility="collapsed"
            )

        with st.container(border=True):
            st.markdown('<div class="section-header">Distribusi Jumlah Titik Panas (Histogram)</div>', unsafe_allow_html=True)
            if metode_pilihan == "Both":
                df_metode = df_raw.copy()
            else:
                df_metode = df_raw[df_raw["sensor"].str.contains(metode_pilihan, na=False)]
                if df_metode.empty:
                    df_metode = df_raw.copy()

            if "hotspot_count_week" in df_metode.columns:
                vals = df_metode["hotspot_count_week"].dropna().values
            else:
                vals = df_metode.groupby("minggu").size().values

            if len(vals) > 0:
                counts, bin_edges = np.histogram(vals, bins=7)
                hist_records = [
                    {"bin": f"{int(bin_edges[i])}-{int(bin_edges[i+1])}", "freq": int(counts[i])}
                    for i in range(len(counts))
                ]
            else:
                hist_records = []

            render_d3_histogram(json.dumps(hist_records))

    # 5. Kanan Bawah: Diagram Pencar & Kurva Peluang (rainfall_sum_week vs hotspot_count_week)
    with s2_bot_kanan:
        with st.container(border=True, height=342):
            st.markdown('<div class="section-header">Hubungan Curah Hujan dengan Titik Panas (Diagram Pencar & Kurva Peluang)</div>', unsafe_allow_html=True)
            rain_col = "rainfall_sum_week" if "rainfall_sum_week" in df_raw.columns else None
            hs_col = "hotspot_count_week" if "hotspot_count_week" in df_raw.columns else None

            if rain_col and hs_col:
                rain_df = df_raw[[rain_col, hs_col]].dropna().rename(columns={rain_col: "rain", hs_col: "hotspot"})
                if len(rain_df) > 800:
                    rain_scatter = rain_df.sample(800, random_state=42)
                else:
                    rain_scatter = rain_df
            else:
                rain_df = (
                    df_raw.groupby("minggu")
                    .agg(hotspot=("Confidence", "size"))
                    .reset_index()
                    .assign(rain=0.0)
                )
                rain_scatter = rain_df

            rain_scatter = rain_scatter.round({"rain": 1})
            scatter_records = rain_scatter[["rain", "hotspot"]].to_dict(orient="records")

            threshold_high = rain_df["hotspot"].median()
            rain_df = rain_df.copy()
            rain_df["is_high"] = (rain_df["hotspot"] > threshold_high).astype(int)
            rain_df["rain_bin"] = pd.cut(rain_df["rain"], bins=8)
            prob_df = (
                rain_df.groupby("rain_bin", observed=False)
                .agg(rain=("rain", "mean"), prob=("is_high", "mean"))
                .dropna()
                .reset_index()
            )
            prob_df["rain"] = prob_df["rain"].round(1)
            prob_df["prob"] = prob_df["prob"].round(3)
            prob_records = prob_df[["rain", "prob"]].to_dict(orient="records")

            render_d3_rain_analysis(json.dumps(scatter_records), json.dumps(prob_records))