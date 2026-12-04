from pathlib import Path
import base64
from datetime import date
from html import escape
from PIL import Image

import pandas as pd
import plotly.express as px
import psycopg2
import streamlit as st

BRAND_FAVICON = Path(__file__).resolve().parent / "assets" / "brand" / "laras_favicon.png"
st.set_page_config(
    page_title="LARAS | Analitik Booking & Kualitas Udara",
    page_icon=Image.open(BRAND_FAVICON) if BRAND_FAVICON.is_file() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

AWAL_2024 = date(2024, 1, 1)
AKHIR_2024 = date(2024, 12, 31)
ROOT = Path(__file__).resolve().parent
VISUAL = ROOT / "assets" / "visual"
SNAPSHOT_ROOT = ROOT / "data"
APP_UI_BUILD = "UI V8 · KALENDER CERAH"  # Verification marker: visible in topbar/sidebar

# ---------------- DATA SOURCES ----------------
# The local app prefers PostgreSQL when valid credentials are configured.
# Streamlit Community Cloud reads aggregate Data Warehouse exports from data/.
# This full historical snapshot is NOT the former booking-matched CSV preview.
SNAPSHOT_TABLES = {
    "booking_daily": {"tanggal", "total", "selesai", "batal_driver", "batal_pelanggan", "no_driver", "incomplete"},
    "booking_reasons_daily": {"tanggal", "jenis_alasan", "alasan", "jumlah"},
    "booking_vehicles_daily": {"tanggal", "kendaraan", "jumlah"},
    "pm25_daily": {"tanggal", "pm25", "pm10", "jumlah_pengukuran_pm25"},
}

@st.cache_data(ttl=45, show_spinner=False)
def jenis_sumber_data() -> str:
    try:
        cfg = st.secrets["connections"]["postgresql"]
        with psycopg2.connect(
            host=cfg["host"], port=int(cfg["port"]), dbname=cfg["database"],
            user=cfg["username"], password=cfg["password"], connect_timeout=4,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return "postgresql"
    except Exception:
        pass
    # Do not silently fall back to the partial booking-matched preview CSV.
    return "snapshot" if all((SNAPSHOT_ROOT / (name + ".csv")).is_file() for name in SNAPSHOT_TABLES) else "none"

@st.cache_data(show_spinner=False)
def baca_snapshot(nama: str) -> pd.DataFrame:
    if nama not in SNAPSHOT_TABLES:
        raise ValueError("Nama tabel snapshot tidak dikenali")
    file = SNAPSHOT_ROOT / (nama + ".csv")
    df = pd.read_csv(file, parse_dates=["tanggal"])
    if not SNAPSHOT_TABLES[nama].issubset(df.columns):
        raise ValueError("Kolom snapshot tidak lengkap: " + nama)
    if df["tanggal"].isna().any():
        raise ValueError("Tanggal snapshot tidak valid: " + nama)
    return df


def snapshot_periode(nama: str, awal: date, akhir: date) -> pd.DataFrame:
    d = baca_snapshot(nama)
    return d.loc[d["tanggal"].between(pd.Timestamp(awal), pd.Timestamp(akhir))].copy()


# ---------------- DATABASE ----------------
def koneksi_database():
    cfg = st.secrets["connections"]["postgresql"]
    return psycopg2.connect(
        host=cfg["host"],
        port=int(cfg["port"]),
        dbname=cfg["database"],
        user=cfg["username"],
        password=cfg["password"],
        connect_timeout=8,
    )


@st.cache_data(ttl=300, show_spinner=False)
def baca_sql(sql: str, params: tuple = ()) -> pd.DataFrame:
    with koneksi_database() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(ttl=300, show_spinner=False)
def ringkasan_booking(tgl_awal: date, tgl_akhir: date, mode: str) -> dict:
    if mode == "snapshot":
        d = snapshot_periode("booking_daily", tgl_awal, tgl_akhir)
        return {c: int(d[c].sum()) for c in ("total", "selesai", "batal_driver", "batal_pelanggan", "no_driver", "incomplete")}
    df = baca_sql(
        """
        SELECT
            COALESCE(SUM(f.total_booking), 0) AS total,
            COALESCE(SUM(f.completed_booking), 0) AS selesai,
            COALESCE(SUM(f.cancelled_by_driver), 0) AS batal_driver,
            COALESCE(SUM(f.cancelled_by_customer), 0) AS batal_pelanggan,
            COALESCE(SUM(f.no_driver_found), 0) AS no_driver,
            COALESCE(SUM(f.incomplete_booking), 0) AS incomplete
        FROM public.fact_ringkasan_harian f
        JOIN public.dim_date d ON d.date_key = f.date_key
        WHERE d.date BETWEEN %s AND %s
        """,
        (tgl_awal, tgl_akhir),
    )
    r = df.iloc[0].to_dict()
    return {k: int(v) for k, v in r.items()}


@st.cache_data(ttl=300, show_spinner=False)
def tren_booking(tgl_awal: date, tgl_akhir: date, mode: str) -> pd.DataFrame:
    if mode == "snapshot":
        d = snapshot_periode("booking_daily", tgl_awal, tgl_akhir)
        result = d[["tanggal", "total", "selesai"]].rename(columns={"total":"total_booking", "selesai":"booking_selesai"}).copy()
        result["booking_tidak_selesai"] = result["total_booking"] - result["booking_selesai"]
        return result.loc[result["total_booking"] > 0].sort_values("tanggal").reset_index(drop=True)
    df = baca_sql(
        """
        SELECT d.date AS tanggal,
               f.total_booking AS total_booking,
               f.completed_booking AS booking_selesai,
               (f.total_booking - f.completed_booking) AS booking_tidak_selesai
        FROM public.fact_ringkasan_harian f
        JOIN public.dim_date d ON d.date_key = f.date_key
        WHERE d.date BETWEEN %s AND %s AND f.total_booking > 0
        ORDER BY d.date
        """,
        (tgl_awal, tgl_akhir),
    )
    if not df.empty:
        df["tanggal"] = pd.to_datetime(df["tanggal"])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def rincian_alasan(tgl_awal: date, tgl_akhir: date, mode: str) -> pd.DataFrame:
    if mode == "snapshot":
        d = snapshot_periode("booking_reasons_daily", tgl_awal, tgl_akhir)
        if d.empty:
            return pd.DataFrame(columns=["jenis_alasan", "alasan", "jumlah"])
        return (d.groupby(["jenis_alasan", "alasan"], dropna=False, as_index=False)["jumlah"].sum()
                .sort_values(["jumlah", "alasan"], ascending=[False, True]).reset_index(drop=True))
    return baca_sql(
        """
        SELECT r.reason_type AS jenis_alasan,
               r.reason_text AS alasan,
               COUNT(*)::integer AS jumlah
        FROM public.fact_pembatalan f
        JOIN public.dim_reason r ON r.reason_key = f.reason_key
        JOIN public.dim_datetime_15min dt ON dt.datetime_key = f.datetime_key
        WHERE dt.date BETWEEN %s AND %s
        GROUP BY r.reason_type, r.reason_text
        ORDER BY jumlah DESC, alasan
        """,
        (tgl_awal, tgl_akhir),
    )


@st.cache_data(ttl=300, show_spinner=False)
def booking_per_kendaraan(tgl_awal: date, tgl_akhir: date, mode: str) -> pd.DataFrame:
    if mode == "snapshot":
        d = snapshot_periode("booking_vehicles_daily", tgl_awal, tgl_akhir)
        if d.empty:
            return pd.DataFrame(columns=["kendaraan", "jumlah"])
        return (d.groupby("kendaraan", dropna=False, as_index=False)["jumlah"].sum()
                .sort_values(["jumlah", "kendaraan"], ascending=[False, True]).reset_index(drop=True))
    return baca_sql(
        """
        SELECT v.vehicle_type AS kendaraan,
               COUNT(*)::integer AS jumlah
        FROM (
            SELECT datetime_key, vehicle_type_key FROM public.fact_perjalanan_selesai
            UNION ALL
            SELECT datetime_key, vehicle_type_key FROM public.fact_pembatalan
        ) f
        JOIN public.dim_vehicle_type v ON v.vehicle_type_key = f.vehicle_type_key
        JOIN public.dim_datetime_15min dt ON dt.datetime_key = f.datetime_key
        WHERE dt.date BETWEEN %s AND %s
        GROUP BY v.vehicle_type
        ORDER BY jumlah DESC, kendaraan
        """,
        (tgl_awal, tgl_akhir),
    )


@st.cache_data(ttl=300, show_spinner=False)
def pm25_harian(tgl_awal: date, tgl_akhir: date, mode: str) -> pd.DataFrame:
    if mode == "snapshot":
        d = snapshot_periode("pm25_daily", tgl_awal, tgl_akhir)
        for col in ("pm25", "pm10"):
            d[col] = pd.to_numeric(d[col], errors="coerce")
        return d.sort_values("tanggal").reset_index(drop=True)
    df = baca_sql(
        """
        SELECT dt.date AS tanggal,
               ROUND(AVG(f.pm25)::numeric, 2) AS pm25,
               ROUND(AVG(f.pm10)::numeric, 2) AS pm10,
               COUNT(f.pm25)::integer AS jumlah_pengukuran_pm25
        FROM public.fact_air_quality f
        JOIN public.dim_datetime_15min dt ON dt.datetime_key = f.datetime_key
        WHERE dt.date BETWEEN %s AND %s
        GROUP BY dt.date
        ORDER BY dt.date
        """,
        (tgl_awal, tgl_akhir),
    )
    if not df.empty:
        df["tanggal"] = pd.to_datetime(df["tanggal"])
        for k in ("pm25", "pm10"):
            df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def rupiah_integer(x: int) -> str:
    return f"{x:,.0f}".replace(",", ".")


def bilangan(x: float, desimal: int = 2) -> str:
    return f"{x:,.{desimal}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def filter_periode(identitas: str, judul: str) -> tuple[date, date]:
    key_terakhir = f"{identitas}_terakhir"
    if key_terakhir not in st.session_state:
        st.session_state[key_terakhir] = (AWAL_2024, AKHIR_2024)
    tanggal = st.date_input(
        judul,
        value=(AWAL_2024, AKHIR_2024),
        min_value=AWAL_2024,
        max_value=AKHIR_2024,
        format="DD/MM/YYYY",
        key=f"{identitas}_pilihan",
    )
    if isinstance(tanggal, (list, tuple)) and len(tanggal) == 2:
        st.session_state[key_terakhir] = (tanggal[0], tanggal[1])
        return tanggal[0], tanggal[1]
    return st.session_state[key_terakhir]


def kategori_visual_pm25(nilai: float) -> tuple[str, str, str]:
    if nilai <= 60:
        return "Lebih rendah", "udara_baik", "Langit cerah menggambarkan konsentrasi PM2.5 yang relatif lebih rendah."
    if nilai <= 90:
        return "Meningkat", "udara_sedang", "Kabut tipis melambangkan konsentrasi PM2.5 yang meningkat."
    return "Tinggi", "udara_buruk", "Kabut lebih pekat dan masker melambangkan kewaspadaan pada konsentrasi PM2.5 tinggi."


def path_ilustrasi_udara(nama: str) -> Path | None:
    dasar = ROOT / "assets"
    for folder in ("air_quality", "air_scenes"):
        for ext in ("webp", "png"):
            p = dasar / folder / f"{nama}.{ext}"
            if p.is_file():
                return p
    return None


# ---------------- ICONS ----------------
IKON_PATH = {
    "car": '<path d="M5 17h14l1-6-2-5H6l-2 5 1 6Z"/><path d="M5 17v2h3v-2m8 0v2h3v-2M4 11h16M7.5 14h.01M16.5 14h.01"/>',
    "cloud": '<path d="M20 16.5A4.5 4.5 0 0 0 17 9a6 6 0 0 0-11 2 4 4 0 0 0 0 8h12"/><path d="M12 2v2M4.5 5.5l1.4 1.4M19.5 5.5l-1.4 1.4"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12v7c0 1.7 3.6 3 8 3s8-1.3 8-3v-7"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M7 3v4M17 3v4M3 10h18"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 2.5 2.5L16 9"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 17h.01"/>',
    "chart": '<path d="M4 20V4M4 20h16M8 16v-4M13 16V8M18 16V5"/>',
}


def ikon_svg(nama: str, ukuran: int = 24) -> str:
    path = IKON_PATH.get(nama, IKON_PATH["chart"])
    return (
        f'<svg aria-hidden="true" width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{path}</svg>'
    )


# ---------------- VISUAL HELPERS ----------------
@st.cache_data(show_spinner=False, max_entries=64)
def _data_uri(path_str: str, mtime: int, size: int) -> str:
    p = Path(path_str)
    mime = "image/webp" if p.suffix.lower() == ".webp" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def gambar_data_uri(filename: str) -> str:
    p = VISUAL / filename
    if not p.is_file():
        return ""
    s = p.stat()
    return _data_uri(str(p), s.st_mtime_ns, s.st_size)


def visual_img(nama: str, alt: str, css: str = "") -> str:
    src = gambar_data_uri(nama)
    if src:
        return f'<img class="illustration" src="{src}" alt="{escape(alt)}" style="{css}"/>'
    return f'<div class="img-missing">Aset belum ditemukan: {escape(nama)}</div>'


def gambar_latar(nama: str) -> str:
    src = gambar_data_uri(nama)
    return f'background-image:url("{src}");' if src else ""


# ---------------- UI HELPERS ----------------
def pindah_halaman(tujuan: str) -> None:
    st.session_state["navigasi_halaman"] = tujuan


def render_hero(tag: str, judul: str, deskripsi: str, gambar: str):
    if gambar == "hero_home.webp":
        st.markdown(
            f"""<section class="ux-home-hero">
                <div class="ux-home-copy">
                    <span class="ux-kicker"><span class="ux-dot"></span>{escape(tag)}</span>
                    <h1>Mobilitas terlihat.<br/><em>Konteks udara terbaca.</em></h1>
                    <p>{escape(deskripsi)}</p>
                    <div class="ux-hero-chips"><span>DATA HISTORIS · 2024</span><span>DELHI NCR</span><span>STUDI KASUS BI</span></div>
                </div>
                <div class="ux-home-stage" role="img" aria-label="Ilustrasi jalan Delhi NCR dan kartu data booking">
                    <div class="ux-stage-photo" style="{gambar_latar('delhi_road.webp')}"></div>
                    <div class="ux-device">
                       <div class="ux-device-top"><span class="ux-device-brand">LARAS <b>ANALYTICS</b></span><span class="ux-device-balls"><i></i><i></i><i></i></span></div>
                       <div class="ux-device-content"><span class="ux-device-mini">BOOKING SNAPSHOT / 2024</span>
                          <div class="ux-device-value">10.000<span>booking sampel</span></div>
                          <div class="ux-device-sep"></div>
                          <div class="ux-device-legend"><b>Tingkat penyelesaian</b><strong>62%</strong></div>
                          <div class="ux-device-progress"><span></span></div>
                          <div class="ux-device-foot"><span>Booking selesai</span><b>6.200</b></div>
                       </div>
                    </div>
                    <div class="ux-float-label">DELHI NCR <span>↗</span></div>
                </div>
               </section>""",
            unsafe_allow_html=True,
        )
    else:
        page = {
            'hero_booking.webp': ('01 / BOOKING ANALYTICS', 'car', 'ux-booking'),
            'hero_air.webp': ('02 / AIR QUALITY', 'cloud', 'ux-air'),
            'hero_method.webp': ('03 / BEHIND THE DATA', 'database', 'ux-method'),
        }
        micro, icon, cls = page.get(gambar, ("ANALYTICS", "chart", "ux-booking"))
        st.markdown(
            f"""<section class="ux-page-hero {cls}">
               <div class="ux-page-copy"><span class="ux-kicker">{escape(micro)}</span>
               <h1>{escape(judul)}</h1><p>{escape(deskripsi)}</p>
               <div class="ux-page-foot">{escape(tag)} <span>·</span> HISTORIS, BUKAN REAL-TIME</div></div>
               <div class="ux-page-art" aria-hidden="true"><div class="ux-art-orbit"><span>{ikon_svg(icon,100)}</span></div><div class="ux-art-card">2024 <b>DELHI NCR</b></div></div>
               </section>""",
            unsafe_allow_html=True,
        )


def section_head(number: str, title: str, description: str = ""):
    """One consistent editorial heading for all page sections."""
    st.markdown(
        f'<div class="ux-section-head"><span class="ux-section-index">{escape(number)} / INSIGHT</span>'
        f'<h2>{escape(title)}</h2>'
        f'<p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def panel_head(icon: str, title: str, subtitle: str = ""):
    st.markdown(
        f"<div class='panel-heading'><span class='panel-icon'>{ikon_svg(icon,22)}</span>"
        f"<div><h3>{escape(title)}</h3><p>{escape(subtitle)}</p></div></div>",
        unsafe_allow_html=True,
    )


def card_illustrated(title: str, desc: str, filename: str, icon: str, note: str = ""):
    number = {'car':'01','cloud':'02','database':'03'}.get(icon,'—')
    st.markdown(
        f"""<article class="ux-route-card ux-route-{escape(icon)}">
        <div class="ux-route-top"><span>{number} / EXPLORE</span><span class="ux-route-arrow">↗</span></div>
        <div class="ux-route-mark">{ikon_svg(icon,40)}</div>
        <h3>{escape(title)}</h3><p>{escape(desc)}</p><div class="ux-route-note">{escape(note)}</div>
        </article>""", unsafe_allow_html=True,
    )


def source_card(title: str, desc: str, image: str, icon: str, foot: str):
    unit = "10.000" if icon == "car" else "ITO"
    unit_desc = "BOOKING SAMPEL" if icon == "car" else "STASIUN CPCB"
    st.markdown(
        f"""<article class="ux-source-card">
          <div class="ux-source-heading"><span class="ux-source-logo">{ikon_svg(icon,28)}</span>
            <span class="ux-source-count">2024 / HISTORIS</span></div>
          <div class="ux-source-title">{escape(title)}</div>
          <div class="ux-source-body">{escape(desc)}</div>
          <div class="ux-source-stat"><strong>{unit}</strong><span>{unit_desc}</span></div>
          <div class="ux-source-foot">{escape(foot)}</div>
        </article>""", unsafe_allow_html=True,
    )


def info_panel(title: str, eyebrow: str, body: str):
    st.markdown(
        f"<div class='equal-panel'><span class='eyebrow'>{escape(eyebrow)}</span>"
        f"<h3>{escape(title)}</h3><p>{escape(body)}</p></div>",
        unsafe_allow_html=True,
    )


def metric_box(
    title: str,
    value: str,
    icon: str,
    description: str = "",
    bg: str = "neutral",
    progress: float | None = None,
):
    """Reusable KPI; progress is a status gauge, not an inferred trend."""
    if value and " µg/m³" in value:
        numeric, _ = value.split(" µg/m³", 1)
        formatted_value = f"{escape(numeric)}<span class='metric-unit'>µg/m³</span>"
    else:
        formatted_value = escape(value) if value else "&nbsp;"
    if progress is None:
        ornament = f"<span class='metric-icon'>{ikon_svg(icon,22)}</span>"
    else:
        progress = max(0.0, min(100.0, float(progress)))
        ornament = (
            f"<span class='metric-gauge' role='img' aria-label='Proporsi {progress:.1f} persen'>"
            f"<svg viewBox='0 0 48 48' aria-hidden='true'>"
            f"<circle class='gauge-track' cx='24' cy='24' r='19' pathLength='100'/>"
            f"<circle class='gauge-fill' cx='24' cy='24' r='19' pathLength='100' "
            f"stroke-dasharray='{progress:.2f} 100' transform='rotate(-90 24 24)'/>"
            f"</svg>{ikon_svg('check',18)}</span>"
        )
    st.markdown(
        f"""<div class='metric-visual {escape(bg)}'>
        <div class='metric-top'><span>{escape(title)}</span>{ornament}</div>
        <div class='metric-number'>{formatted_value}</div>
        <div class='metric-detail'>{escape(description)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def scene_udara_ui(kategori: str, nilai: float, tanggal: date) -> str:
    """Satu keluarga visual UI untuk semua keadaan PM2.5; bukan foto/AQI resmi."""
    if nilai <= 60:
        c = "low"
    elif nilai <= 90:
        c = "medium"
    else:
        c = "high"
    return f"""<div class="ux-air-scene {c}" role="img" aria-label="Visual konseptual PM2.5 {escape(kategori)} di stasiun ITO, bukan AQI resmi">
        <div class="ux-air-visual-top"><span>ITO / DELHI <b>HISTORIC VIEW</b></span><span>{tanggal.strftime('%d.%m.%Y')}</span></div>
        <div class="ux-air-disc"><div class="ux-air-disc-ring"></div><span>{ikon_svg('cloud',64)}</span></div>
        <div class="ux-air-data"><div class="ux-air-pm-label">PM2.5 · KONSENTRASI HARIAN</div>
          <strong>{bilangan(nilai)}<small>µg/m³</small></strong>
          <span class="ux-air-state">Kondisi visual: {escape(kategori)}</span></div>
        <div class="ux-air-skyline"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
        <small class="ux-air-disclaimer">*Visual konseptual data historis, bukan pemantauan langsung</small>
      </div>"""


# Colors identify distinct source categories; Go ≠ Gojek and the chart does not claim otherwise.
WARNA_KENDARAAN = {
    "Auto": "#254A3A",           # dark green
    "Go Mini": "#68A376",        # green
    "Go Sedan": "#96BF83",       # light green
    "Bike": "#DD9568",           # warm orange
    "Premier Sedan": "#917FAA",  # muted purple
    "eBike": "#6097BF",          # blue
    "Uber XL": "#D7B048",        # warm yellow
}
WARNA_KENDARAAN_LAIN = ["#3D7869", "#BC7B72", "#7C9284", "#BC9C63"]


def warna_kendaraan(data: pd.DataFrame) -> dict[str, str]:
    """Give unknown categories stable, distinct fallback colors too."""
    result = dict(WARNA_KENDARAAN)
    others = sorted({str(v) for v in data["kendaraan"].dropna()} - set(result))
    for i, nama in enumerate(others):
        result[nama] = WARNA_KENDARAAN_LAIN[i % len(WARNA_KENDARAAN_LAIN)]
    return result


def plot_style(fig, height=390, legend=True):
    """Consistent Plotly design: no tiny/clipped vertical axis titles.

    The panel heading supplies chart meaning and units. Axis tick labels
    remain visible and high contrast.
    """
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", color="#263F30", size=13),
        margin=dict(l=48, r=22, t=48 if legend else 22, b=32),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(color="#254A3A", size=13)),
        legend=(dict(orientation="h", y=1.19, x=0, xanchor="left",
                     title_text="", font=dict(color="#355442", size=12))
                if legend else dict(visible=False)),
        # Titles are deliberately not printed against the plot frame. Their
        # information appears in panel_head and the hover tooltip.
        xaxis=dict(title_text=None, showgrid=False, showline=True,
                   linecolor="#DCE5DC", ticks="outside", ticklen=4,
                   tickcolor="#CADACB", tickfont=dict(size=12, color="#526858"),
                   automargin=True),
        yaxis=dict(title_text=None, gridcolor="#E8EEE8", zeroline=False,
                   tickfont=dict(size=12, color="#526858"), automargin=True),
    )
    return fig


st.markdown(r"""<style>

/* ════════════════════════════════════════════════════════════════════════
   LARAS • Unified product design system
   Core: forest / sage / lime, with green and red only for data status.
   Do not restyle/hide Streamlit's native sidebar toggle or its toolbar.
   ════════════════════════════════════════════════════════════════════════ */
:root{--ink:#192920;--ink2:#254A3A;--muted:#596B5F;--subtle:#7D8F80;
  --bg:#F1F4EE;--paper:#fff;--line:#D9E4D8;--line-dark:#254A3A;
  --lime:#C9E76B;--lime-soft:#EAF3DE;--positive:#39865B;--negative:#C8554F;
  --radius:20px;--shadow:0 8px 24px rgba(34,66,43,.075),0 2px 5px rgba(34,66,43,.035);
  --s2:8px;--s3:12px;--s4:16px;--s5:24px;--s6:32px;--s7:48px;--s8:64px}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--ink)!important}
[data-testid="stMainBlockContainer"]{max-width:1510px!important;padding:3.9rem clamp(1.05rem,3vw,3rem) 4rem!important}
[data-testid="stMainBlockContainer"]>div{gap:.9rem}
/* Buttons, form controls, charts and tables share the same visual grammar. */
.stButton button,.stDownloadButton button{min-height:48px!important;border-radius:13px!important;font-size:.89rem!important;font-weight:740!important;box-shadow:none!important;transition:background .15s ease,border-color .15s ease}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{background:var(--ink)!important;border:1px solid var(--ink)!important;color:#fff!important}
.stButton button:not([kind="primary"]),.stDownloadButton button:not([kind="primary"]){background:#fff!important;border:1px solid #d8ded8!important;color:var(--ink)!important}
.stButton button:focus-visible,.stDownloadButton button:focus-visible{outline:3px solid #94c849!important;outline-offset:2px!important}
.stButton button:hover,.stDownloadButton button:hover{filter:brightness(.965)}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:#fff!important;border:1px solid var(--line)!important;border-radius:var(--radius)!important}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--line);border-radius:var(--radius);padding:12px 15px}
[data-testid="stExpander"]{background:#fff!important;border:1px solid var(--line)!important;border-radius:16px!important;overflow:hidden}
[data-testid="stDataFrame"]{border-radius:15px!important;overflow:hidden}
[data-testid="stDateInput"] input{border-radius:12px!important}
/* Native left sidebar only: never hide collapsed control, header or toolbar. */
section[data-testid="stSidebar"]{background:#fff!important;border-right:1px solid var(--line)!important}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding:2.3rem 1.05rem 1.8rem!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button{width:100%!important;min-height:49px!important;justify-content:flex-start!important;gap:9px!important;padding:11px 14px!important;border-radius:13px!important;font-size:.89rem!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]{background:var(--ink)!important;border:1px solid var(--ink)!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]{background:transparent!important;border:1px solid transparent!important;color:#25302a!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover{background:#f2f6ec!important;border-color:var(--line)!important}
section[data-testid="stSidebar"] hr{border-color:var(--line)!important;margin:19px 0!important}
.ux-sidebar-brand{padding:2px 5px 15px;margin:0 0 12px}
.ux-brand-copy{display:flex;flex-direction:column;gap:7px;min-width:0}
.ux-wordmark{font-family:Arial,Helvetica,sans-serif;font-size:1.7rem;font-weight:900;letter-spacing:-.07em;line-height:1;color:var(--ink)}
.ux-laras-sidebar-expansion{font-size:.71rem;line-height:1.55;font-weight:650;color:#64706a;max-width:232px}
.ux-brand-copy small{font-size:.67rem;line-height:1.45;color:#89918c;letter-spacing:.07em;font-weight:700}
.nav-caption{font-size:.68rem;letter-spacing:.14em;font-weight:850;color:#8b938e;margin:12px 5px 11px}
/* Topbar: one informational row; no duplicate navigation. */
.ux-topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;min-height:48px;padding:0 0 17px;margin:0 0 6px;border-bottom:1px solid var(--line)}
.ux-topbar .ux-brand{display:flex;align-items:baseline;gap:12px;min-width:0}
.ux-topbar .ux-wordmark{font-size:1.45rem}
.ux-brand-subtitle{color:#89918d;font-size:.67rem;letter-spacing:.13em;font-weight:800;white-space:nowrap}
.ux-topbar-meta{display:flex;align-items:center;gap:9px;flex-wrap:wrap;justify-content:flex-end}
.ux-topbar-meta>span{font-size:.67rem;letter-spacing:.055em;font-weight:800;color:#647068;border:1px solid var(--line);border-radius:999px;padding:8px 11px;white-space:nowrap}
.ux-topbar-meta .ux-data-status{background:#eef6df;border-color:#e0ecd0;color:#2b5835}
.ux-topbar-meta .ux-data-status.demo{background:#faf4e7;border-color:#eee5cf;color:#73571e}
/* Shared editorial section hierarchy across all pages. */
.ux-section-head{display:flex;flex-direction:column;gap:6px;margin:47px 0 20px}
.ux-section-index{display:block;color:#6a7b6a;font-size:.70rem;letter-spacing:.135em;font-weight:850;line-height:1.5}
.ux-section-head h2{font-size:clamp(1.7rem,2.35vw,2.4rem)!important;font-weight:880!important;letter-spacing:-.053em!important;line-height:1.17!important;color:var(--ink)!important;margin:0!important}
.ux-section-head p{font-size:.95rem;line-height:1.65;color:#6b746d;max-width:870px;margin:2px 0 0}
.eyebrow{font-size:.70rem;font-weight:850;letter-spacing:.11em;color:#597460;text-transform:uppercase}
/* Two-column editorial hero; never allow gradient overlays to cover copy. */
.ux-home-hero{display:grid;grid-template-columns:minmax(0,1.04fr) minmax(0,.96fr);min-height:440px;background:var(--ink);color:#fff;border-radius:25px;overflow:hidden;position:relative;isolation:isolate}
.ux-home-copy{min-width:0;position:relative;z-index:2;display:flex;flex-direction:column;justify-content:center;padding:clamp(31px,4.6vw,65px)}
.ux-kicker{font-size:.70rem;line-height:1.5;letter-spacing:.13em;color:#c7d2cb;font-weight:850;display:flex;gap:10px;align-items:center}
.ux-dot{width:9px;height:9px;border-radius:50%;background:var(--lime);flex:none}
.ux-home-copy h1{font-size:clamp(2.15rem,3.22vw,3.88rem)!important;line-height:1.095!important;font-weight:890!important;letter-spacing:-.055em!important;margin:24px 0 25px!important;color:#fff!important;overflow-wrap:normal;text-wrap:balance}
.ux-home-copy h1 em{font-style:normal;color:var(--lime)}
.ux-home-copy p{font-size:1.04rem;color:#c5cec8;line-height:1.7;margin:0 0 30px;max-width:530px}
.ux-hero-chips{display:flex;gap:8px;flex-wrap:wrap}
.ux-hero-chips span{font-size:.68rem;letter-spacing:.06em;font-weight:750;color:#e5ebe5;border:1px solid #4e5a50;border-radius:999px;padding:8px 11px}
.ux-home-stage{min-height:440px;position:relative;min-width:0;overflow:hidden;background:#e7eee5;display:grid;place-items:center}
.ux-stage-photo{position:absolute;inset:0;opacity:.23;background-size:cover;background-position:center;filter:saturate(.5)}
.ux-home-stage::after{content:"";position:absolute;inset:0;background:linear-gradient(125deg,#eff5e8aa,#e1eddd88);pointer-events:none}
.ux-device{position:relative;z-index:2;width:min(75%,420px);background:#fff;color:var(--ink);border:1px solid #ebefeb;border-radius:19px;transform:rotate(-3deg) translate(10px,7px);box-shadow:0 24px 60px #182a1e29;overflow:hidden}
.ux-device-top{height:46px;border-bottom:1px solid #e9ede9;padding:0 17px;display:flex;align-items:center;justify-content:space-between}
.ux-device-brand{font-size:.68rem;font-weight:900;letter-spacing:.025em}.ux-device-brand b{font-weight:650;color:#85918a}
.ux-device-balls{display:flex;gap:6px}.ux-device-balls i{display:block;width:7px;height:7px;border-radius:50%;background:#dce3db}
.ux-device-content{padding:25px 26px 26px}.ux-device-mini{font-size:.62rem;color:#8b958e;letter-spacing:.12em;font-weight:850}
.ux-device-value{font-size:clamp(2.3rem,3.45vw,3.55rem);letter-spacing:-.068em;font-weight:900;line-height:1.1;margin:14px 0 20px}.ux-device-value span{display:block;margin-top:6px;font-size:.84rem;letter-spacing:0;color:#7b897e;font-weight:600}
.ux-device-sep{height:1px;background:#e8eee9;margin-bottom:17px}.ux-device-legend,.ux-device-foot{display:flex;align-items:center;justify-content:space-between;gap:9px;color:#727c75;font-size:.78rem}.ux-device-legend b{font-weight:650}.ux-device-legend strong{font-size:1.16rem;color:var(--ink)}
.ux-device-progress{height:11px;background:#ebf0ec;border-radius:30px;overflow:hidden;margin:14px 0 16px}.ux-device-progress span{display:block;width:62%;height:100%;background:#62A474;border-radius:30px}
.ux-device-foot b{color:var(--ink)}
.ux-float-label{position:absolute;z-index:3;right:7%;bottom:11%;background:var(--lime);color:#1d251e;font-size:.69rem;font-weight:900;letter-spacing:.08em;border-radius:12px;padding:12px 14px;transform:rotate(5deg);box-shadow:0 11px 22px #1b261522}.ux-float-label span{font-size:1.05rem;margin-left:10px}
/* CTA row is a peer section, never overlaps hero radius. */
.ux-hero-cta-spacer{height:20px;width:100%;pointer-events:none}
/* Brand story + onboarding are a single editorial board. */
.ux-discover-band{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,.88fr);background:#fff;border:1px solid var(--line);border-radius:24px;overflow:hidden;margin:38px 0 10px}
.ux-discover-copy{padding:clamp(26px,3vw,42px);background:#f0f5eb;display:flex;flex-direction:column;justify-content:center;min-width:0}
.ux-discover-copy h2{font-size:clamp(1.65rem,2.25vw,2.65rem)!important;color:var(--ink)!important;font-weight:880!important;line-height:1.14!important;letter-spacing:-.048em!important;margin:14px 0 15px!important}
.ux-discover-copy h2 em{font-style:normal;color:#466e40}
.ux-discover-copy p{font-size:.92rem;color:#46514b;line-height:1.72;margin:0 0 21px;max-width:580px}.ux-discover-copy p strong{font-weight:900;color:var(--ink)}
.ux-discover-tags{display:flex;gap:7px;flex-wrap:wrap}.ux-discover-tags span{padding:8px 11px;border-radius:999px;border:1px solid #ceddcc;background:#fff;color:#506652;font-size:.69rem;font-weight:750}
.ux-discover-guide{padding:clamp(26px,3vw,42px);display:flex;flex-direction:column;justify-content:center;gap:0;min-width:0}
.ux-discover-guide h3{font-size:1.25rem!important;font-weight:850!important;letter-spacing:-.04em!important;color:var(--ink);margin:11px 0 22px!important}
.ux-guide-step{display:grid;grid-template-columns:30px minmax(0,1fr);gap:17px;align-items:baseline;padding:14px 0;border-top:1px solid var(--line);font-size:.89rem;line-height:1.5;color:#55605a}
.ux-guide-step b{font-size:.72rem;color:#467448;letter-spacing:.04em}.ux-guide-step strong{color:var(--ink);font-weight:760}
/* All secondary pages share the same light editorial header. */
.ux-page-hero{position:relative;overflow:hidden;display:flex;align-items:center;min-height:245px;margin:0 0 21px;border-radius:24px;border:1px solid var(--line);padding:32px clamp(25px,3.5vw,56px);background:#edf2ea}
.ux-air{background:#E8F1E9}.ux-method{background:#EEF2E8}
.ux-page-copy{position:relative;z-index:2;max-width:min(78%,840px);min-width:0}
.ux-page-hero .ux-kicker{color:#667869}
.ux-page-copy h1{font-size:clamp(2.4rem,3.75vw,4rem)!important;color:var(--ink)!important;line-height:1.08!important;letter-spacing:-.055em!important;margin:13px 0 12px!important;font-weight:880!important}
.ux-page-copy p{color:#5d685e;font-size:.97rem;line-height:1.7;margin:0;max-width:640px}
.ux-page-foot{color:#849084;font-size:.65rem;letter-spacing:.09em;font-weight:850;margin-top:22px}.ux-page-foot span{margin:0 9px}
.ux-page-art{position:absolute;right:2%;top:-50px;width:275px;height:310px;display:grid;place-items:center;opacity:.75}
.ux-art-orbit{width:230px;height:230px;border-radius:44px;background:#dceada;display:grid;place-items:center;transform:rotate(-15deg)}.ux-art-orbit span{transform:rotate(15deg);color:#334537}.ux-art-orbit svg{width:103px;height:103px;stroke-width:1.25}
.ux-art-card{position:absolute;bottom:10px;left:0;padding:11px 15px;background:var(--ink);color:#fff;border-radius:13px;letter-spacing:.1em;font-size:.72rem;box-shadow:0 9px 20px #1c291c20}.ux-art-card b{display:block;margin-top:3px;font-size:.61rem;color:var(--lime)}
/* Card family: same surface, radius, spacing, borders, typography. */
.ux-route-card,.ux-source-card,.equal-panel,.method-fact,.method-intro,.info-visual{background:#fff;border:1px solid var(--line);border-radius:20px;box-shadow:none;color:var(--ink)}
.ux-route-card{display:flex;flex-direction:column;min-height:282px;padding:27px 28px 23px;transition:transform .17s ease,border-color .17s ease}
.ux-route-card:hover{transform:translateY(-2px);border-color:#c6d9c0}.ux-route-top{display:flex;justify-content:space-between;align-items:center;font-size:.68rem;letter-spacing:.13em;font-weight:850;color:#89938c}
.ux-route-arrow{font-size:1.62rem;line-height:1;color:var(--ink)}
.ux-route-mark,.ux-source-logo,.panel-icon{width:55px;height:55px;display:grid;place-items:center;border:1px solid #dce6d8;border-radius:15px;background:#edf4e8;color:#293d30}
.ux-route-mark{margin:23px 0 13px}.ux-route-mark svg{width:34px;height:34px}
.ux-route-card h3{font-size:1.31rem!important;letter-spacing:-.041em!important;font-weight:850!important;color:var(--ink)!important;margin:0 0 8px!important}
.ux-route-card p{font-size:.91rem;line-height:1.6;color:#5c6760;margin:0;max-width:365px}.ux-route-note{margin-top:auto;padding-top:20px;font-size:.73rem;line-height:1.45;color:#6f7d72;font-weight:750}
.ux-source-card{min-height:313px;padding:27px 29px 23px;display:flex;flex-direction:column}.ux-source-heading{display:flex;align-items:center;justify-content:space-between;gap:10px}.ux-source-count{font-size:.69rem;letter-spacing:.11em;font-weight:800;color:#8b938b}
.ux-source-title{font-size:1.42rem;font-weight:850;letter-spacing:-.043em;margin-top:18px}.ux-source-body{font-size:.93rem;line-height:1.64;color:#637066;margin:11px 0 21px;max-width:520px}
.ux-source-stat{display:flex;align-items:center;gap:15px;border-top:1px solid var(--line);padding:15px 0;margin-top:auto}.ux-source-stat strong{font-size:1.86rem;letter-spacing:-.065em}.ux-source-stat span{font-size:.69rem;letter-spacing:.07em;color:#89938c;font-weight:780}
.ux-source-foot{color:#6a786e;font-size:.78rem;line-height:1.5}
.metric-visual{min-height:151px;padding:23px 23px 20px;border:1px solid var(--line);border-radius:20px;background:#fff;box-shadow:none;position:relative;overflow:hidden}
.metric-visual::after{display:none}
.metric-top{display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:.81rem;font-weight:720;color:#6f7c71}.metric-icon{color:#607968}
.metric-number{font-size:clamp(1.6rem,2.65vw,2.65rem);font-weight:900;letter-spacing:-.055em;color:var(--ink);margin:18px 0 5px;line-height:1.12;white-space:normal;overflow-wrap:anywhere}
.metric-detail{color:#8b958c;font-size:.78rem;line-height:1.5}
.panel-heading{display:flex;align-items:center;gap:11px;margin:7px 0 15px}.panel-heading h3{font-size:1.16rem!important;color:var(--ink)!important;font-weight:820!important;letter-spacing:-.03em!important;margin:0!important}.panel-heading p{color:#69746b;font-size:.81rem;margin:4px 0 0;line-height:1.5}
.panel-icon{width:45px;height:45px;border-radius:12px;flex:none}.panel-icon svg{width:22px;height:22px}
.info-visual{padding:21px 22px;margin:11px 0;line-height:1.5}.info-visual b{font-size:1rem;font-weight:820}.info-visual p{margin:8px 0 0;color:#677369;font-size:.89rem;line-height:1.6}
.pill-note{background:#f0f5e9;border:1px solid #e3ebdd;color:#506053;border-radius:14px;padding:17px 19px;margin:17px 0;font-size:.87rem;line-height:1.66}
.eyebrow,.method-section-label{font-size:.70rem;letter-spacing:.12em;color:#667a69;font-weight:850}
.ux-booking-progress{padding:12px 0 18px;margin:6px 0 22px}.ux-booking-progress-caption{font-size:.9rem;line-height:1.55;color:#566058;margin:0 0 14px}.ux-booking-progress-caption strong{color:var(--ink);font-weight:850}
.ux-booking-progress-track{background:#e9eee9;height:11px;border-radius:999px;overflow:hidden}.ux-booking-progress-fill{height:100%;border-radius:999px;display:block;background:linear-gradient(90deg,#43875D,#83BA77);transition:width .25s ease}
.ux-context-board{display:flex;flex-direction:column;justify-content:space-between;gap:16px;min-height:275px;background:#e7f3e4;border:1px solid #d6e4d3;border-radius:20px;padding:26px}
.ux-context-top{font-size:.69rem;font-weight:850;letter-spacing:.11em;color:#4a7052}
.ux-context-mid{display:flex;align-items:center;justify-content:center;gap:14px;color:#304637}.ux-context-mid svg{width:53px;height:53px;stroke-width:1.45}
.ux-context-mid .connector{width:55px;height:2px;max-width:18%;background:#a0bba3;position:relative}.ux-context-mid .connector::after{content:'›';position:absolute;right:-4px;top:-16px;font-size:23px}
.ux-context-tags{display:flex;gap:7px;flex-wrap:wrap}.ux-context-tags span{background:#fff;border:1px solid #d3e2d1;border-radius:11px;font-size:.7rem;font-weight:800;color:#48634d;padding:10px 11px}
.ux-context-foot{font-size:.81rem;color:#58745e;line-height:1.55}
.equal-panel,.method-intro{display:flex;flex-direction:column;justify-content:center;padding:clamp(25px,3vw,39px);min-height:300px;gap:10px;height:100%}
.equal-panel h3,.method-intro h3{font-size:clamp(1.55rem,2.15vw,2.3rem)!important;line-height:1.18!important;letter-spacing:-.047em!important;font-weight:850!important;margin:4px 0 10px!important;color:var(--ink)!important}
.equal-panel p,.method-intro p{font-size:.93rem;line-height:1.72;color:#58655d;margin:0}
/* Data pipeline: one continuous dark canvas with an aligned connector rail. */
.ux-journey{background:var(--ink);border-radius:24px;padding:35px 35px 31px;color:#fff;overflow:hidden}
.ux-journey-hd{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:36px}.ux-journey-hd h3{color:#fff!important;font-size:1.55rem!important;letter-spacing:-.04em!important;font-weight:850!important;margin:0!important}.ux-journey-hd span{color:#a4b3a7;font-size:.69rem;font-weight:850;letter-spacing:.12em}
.ux-journey-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid #4a554b;gap:0}
.ux-journey-step{position:relative;min-width:0;display:flex;flex-direction:column;padding:27px clamp(14px,1.8vw,27px) 8px;border-right:1px solid #424c44;min-height:224px}
.ux-journey-step:first-child{padding-left:0}.ux-journey-step:last-child{border-right:0;padding-right:0}
.ux-journey-step::before{content:"";position:absolute;top:-7px;left:clamp(14px,1.8vw,27px);background:var(--lime);border:3px solid var(--ink);height:11px;width:11px;border-radius:50%;box-sizing:content-box}
.ux-journey-step:first-child::before{left:0}.ux-journey-index{font-size:.70rem;letter-spacing:.11em;font-weight:850;color:#c8d4cb;margin:4px 0 22px}
.ux-journey-symbol{color:var(--lime);margin-bottom:16px}.ux-journey-symbol svg{width:32px;height:32px;stroke-width:1.45}
.ux-journey-step h4{font-size:1.12rem;font-weight:820;color:#fff;letter-spacing:-.025em;margin:0 0 10px}.ux-journey-step p{font-size:.84rem;line-height:1.67;color:#b3beb6;margin:0}
.ux-method-identity{display:grid;grid-template-columns:1fr 1fr;gap:20px;padding:28px 33px;background:#fff;border:1px solid var(--line);border-radius:22px;margin:27px 0 7px;align-items:center}
.ux-method-identity h2{font-size:clamp(1.48rem,2vw,2.2rem)!important;line-height:1.18!important;letter-spacing:-.045em!important;color:var(--ink)!important;font-weight:850!important;margin:10px 0!important}.ux-method-identity h2 em{font-style:normal;color:#4e7653}
.ux-method-identity p{font-size:.93rem;line-height:1.7;color:#58645b;margin:0 0 16px}.ux-method-foot{font-size:.70rem;letter-spacing:.11em;color:#718173;font-weight:850}
.ux-process-screen{height:315px;background:#e6f2df;border:1px solid #d9e6d3;border-radius:20px;padding:26px;display:flex;flex-direction:column;gap:14px}
.ux-screenbar{display:flex;align-items:center;gap:6px}.ux-screenbar span{width:7px;height:7px;border-radius:50%;background:#a5b6a3}.ux-screenbar b{margin-left:auto;font-size:.67rem;letter-spacing:.1em;color:#637867}
.ux-process-cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;flex:1}.ux-process-tile{background:#fff;border:1px solid #d8e5d5;border-radius:14px;padding:17px 12px;display:flex;flex-direction:column;justify-content:space-between;min-width:0}
.ux-process-no{font-size:.68rem;font-weight:820;color:#8b9b8b;letter-spacing:.07em}.ux-process-tile b{font-size:1.78rem;letter-spacing:-.055em;color:#1a271c}.ux-process-tile>span:last-child{font-size:.75rem;color:#758476}
.ux-process-rail{height:7px;border-radius:9px;background:#d4e2d1;overflow:hidden}.ux-process-rail i{display:block;height:100%;width:72%;background:#1c2920;border-radius:9px}
.ux-process-caption{color:#677d68;font-size:.75rem;line-height:1.5}
.method-fact{padding:28px 30px;min-height:340px;height:100%}.method-fact h3{font-size:1.3rem!important;font-weight:840!important;letter-spacing:-.04em!important;margin:0 0 16px!important;color:var(--ink)!important}
.method-fact p{color:#657169;font-size:.94rem;line-height:1.65;margin:0 0 10px}.method-fact .stat-row{display:flex;gap:12px;margin:20px 0}.method-fact .stat-chip{flex:1;border-radius:14px;background:#edf4e8;padding:16px 17px}.stat-chip b{font-size:2rem;letter-spacing:-.05em;display:block;color:var(--ink)}.stat-chip span{font-size:.82rem;color:#667b6a}
.method-limit{display:flex;align-items:flex-start;gap:12px;font-size:.9rem;color:#4d5c51;line-height:1.57;margin:0 0 14px}.method-dot{width:25px;height:25px;display:grid;place-items:center;flex:none;border-radius:50%;background:#ecf4e6;color:#3e7746;font-size:.72rem;font-weight:850}
.method-cta{padding:7px 1px 14px}.method-cta h3{font-size:1.4rem!important;letter-spacing:-.04em!important;color:var(--ink)!important;margin:0 0 7px!important}.method-cta p{font-size:.9rem;color:#68756b;margin:0}
.method-process-spacer{height:22px}
/* PM2.5 scenes are deliberately conceptual: one visual family, three levels. */
.ux-air-scene{height:405px;position:relative;overflow:hidden;border:1px solid #d6e3d9;border-radius:20px;padding:25px 27px;display:flex;flex-direction:column;color:#23372d;background:#e4f0e7}
.ux-air-scene.low{background:linear-gradient(160deg,#e2f3e5,#b8e2cb)}.ux-air-scene.medium{background:linear-gradient(160deg,#e9ede7,#cfddd2)}.ux-air-scene.high{background:linear-gradient(160deg,#e0e7e0,#afc0b8)}
.ux-air-visual-top{display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:.67rem;font-weight:820;letter-spacing:.12em;color:#4e7761;position:relative;z-index:2}
.ux-air-visual-top b{font-weight:650;opacity:.7;margin-left:6px}.ux-air-disc{position:absolute;right:7%;top:59px;width:190px;height:190px;border-radius:50%;background:#ffffff60;display:grid;place-items:center;color:#4b816a}.ux-air-disc-ring{position:absolute;inset:16px;border-radius:50%;border:1px solid #ffffffc4}.ux-air-disc span{z-index:1;position:relative}
.ux-air-data{z-index:2;position:relative;display:flex;flex-direction:column;align-items:flex-start;gap:10px;margin-top:75px}.ux-air-pm-label{font-size:.67rem;font-weight:850;letter-spacing:.12em;color:#477b62}
.ux-air-data strong{font-size:clamp(2.25rem,3.9vw,4rem);letter-spacing:-.065em;line-height:1;color:#203b30}.ux-air-data strong small{font-size:1rem;letter-spacing:0;margin-left:7px;font-weight:650}.ux-air-state{background:#ffffffd9;border-radius:999px;font-size:.83rem;padding:8px 12px;font-weight:750}
.ux-air-skyline{display:flex;gap:9px;align-items:flex-end;justify-content:space-around;position:absolute;bottom:0;left:0;right:0;height:105px;padding:0 14px;opacity:.17}.ux-air-skyline i{width:11%;height:51%;background:#2b5c49;border-radius:5px 5px 0 0}.ux-air-skyline i:nth-child(2){height:75%}.ux-air-skyline i:nth-child(3){height:34%}.ux-air-skyline i:nth-child(4){height:61%}.ux-air-skyline i:nth-child(5){height:84%}.ux-air-skyline i:nth-child(6){height:55%}.ux-air-skyline i:nth-child(7){height:69%}.ux-air-skyline i:nth-child(8){height:45%}
.ux-air-disclaimer{position:absolute;bottom:14px;left:26px;font-size:.69rem;color:#426b52;z-index:2}
.img-missing{background:#f1f3ed;border:1px dashed #d6dfd1;border-radius:15px;padding:18px;color:#626b64}
.small-muted{color:#7c867b;font-size:.82rem}
/* Breakpoints avoid cropped headline, sidebar/layout interference, and squashed cards. */
@media(max-width:1170px){.ux-home-hero{grid-template-columns:minmax(0,1fr)}.ux-home-stage{min-height:310px}.ux-discover-band{grid-template-columns:1fr}.ux-page-art{opacity:.34;right:-9%}.ux-page-copy{max-width:85%}.ux-journey-step{padding-right:13px;padding-left:13px}.ux-journey-step::before{left:13px}}
@media(max-width:850px){.ux-method-identity{grid-template-columns:1fr}.ux-journey-grid{grid-template-columns:repeat(2,minmax(0,1fr));border-top:0;row-gap:8px}.ux-journey-step{border-top:1px solid #4a554b;border-right:0;padding:24px 16px 22px!important}.ux-journey-step::before{left:16px!important}.ux-journey-step:nth-child(odd){border-right:1px solid #424c44}.ux-page-art{display:none}.ux-page-copy{max-width:100%}.ux-topbar .ux-brand-subtitle{display:none}}
@media(max-width:590px){[data-testid="stMainBlockContainer"]{padding:3.5rem .9rem 2.7rem!important}.ux-topbar{align-items:flex-start}.ux-topbar-meta>span:first-child{display:none}.ux-home-copy{padding:33px 25px}.ux-home-copy h1{font-size:clamp(2.15rem,8.2vw,3rem)!important}.ux-home-stage{min-height:270px}.ux-device{transform:rotate(-2deg);width:76%}.ux-float-label{right:4%;bottom:6%;font-size:.6rem}.ux-page-hero{padding:25px;min-height:275px}.ux-page-copy h1{font-size:2.35rem!important}.ux-discover-copy,.ux-discover-guide{padding:26px 23px}.ux-journey{padding:27px 24px}.ux-journey-hd{align-items:flex-start;flex-direction:column}.ux-journey-grid{grid-template-columns:1fr}.ux-journey-step:nth-child(odd){border-right:0}.ux-journey-step{min-height:auto!important}.ux-air-scene{height:350px}.ux-air-disc{right:3%;width:150px;height:150px}.ux-air-data{margin-top:86px}.method-fact{padding:23px}.ux-provenance{flex-direction:column;gap:4px}.ux-section-head{margin-top:34px}.metric-number{font-size:1.7rem}}
@media(prefers-reduced-motion:reduce){.ux-route-card,.ux-booking-progress-fill,.stButton button{transition:none!important}}


/* Provenance message: neutral tone matching LARAS, never Streamlit's default blue info. */
.ux-preview-notice{display:flex;align-items:flex-start;gap:22px;margin:20px 0 25px;
  padding:22px 26px;background:#f1f5ec;border:1px solid #e1e8dd;
  border-left:4px solid var(--lime);border-radius:18px;color:var(--ink)}
.ux-preview-notice-label{font-size:.66rem;font-weight:850;letter-spacing:.12em;
  color:#526d4b;white-space:nowrap;padding-top:5px}
.ux-preview-notice p{margin:0!important;font-size:.91rem;line-height:1.75;
  color:#3b4740;flex:1}
@media(max-width:650px){.ux-preview-notice{display:block;padding:18px 20px}
  .ux-preview-notice-label{display:block;margin-bottom:9px}}

/* ═══════════ LARAS Visual System v4 · consistent component finish ═══════════
   Surface 60% sage, brand 30% pine, highlight 10% lime.
   Status red/green and multi-series chart colors are data semantics only. */
* {box-sizing:border-box}
html,body,[data-testid="stAppViewContainer"]{background:#F2F5EF!important;color:#21382B!important}
[data-testid="stMainBlockContainer"]{padding-top:3.4rem!important}
[data-testid="stMainBlockContainer"]>div{gap:1rem}
header[data-testid="stHeader"]{background:rgba(242,245,239,.97)!important;border-bottom:1px solid #DDE7DC!important}
header[data-testid="stHeader"] button,header[data-testid="stHeader"] svg{color:#254A3A!important}
section[data-testid="stSidebar"]{background:#FCFDFB!important}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:2.4rem!important}
.ux-sidebar-brand{padding:5px 6px 17px;border-bottom:1px solid #DDE6DA;margin-bottom:18px}
.ux-laras-sidebar-expansion{font-size:.84rem;font-weight:680;line-height:1.6;color:#315440;max-width:250px}
.ux-sidebar-brand small{color:#4E6953!important}
.ux-topbar{padding:3px 0 20px;margin-bottom:14px;border-bottom:1px solid #D9E4D7}
.ux-topbar .ux-wordmark{font-size:1.85rem;color:#254A3A;letter-spacing:-.075em}
.ux-brand-subtitle{color:#56745C;font-size:.71rem;font-weight:800}
.ux-topbar-meta>span{background:#FFF;border-color:#D9E4D8;color:#416549}
.ux-topbar-meta .ux-data-status{background:#E5F0DF;border-color:#D2E4CA;color:#28583A}
.ux-section-head{gap:9px;margin:50px 0 24px}
.ux-section-head h2{font-size:clamp(1.95rem,2.5vw,2.65rem)!important}
.ux-section-head p{font-size:1rem;color:#506A58;line-height:1.65}
.ux-page-hero{margin:7px 0 28px;padding-top:43px;padding-bottom:43px;min-height:275px}
.ux-page-copy h1{margin:19px 0 18px!important}
.ux-page-foot{color:#506B57;margin-top:25px}
.ux-home-hero,.ux-page-hero,.ux-discover-band,.ux-method-identity,.ux-journey{box-shadow:0 13px 30px #24422C10,0 3px 9px #24422C0A}
.ux-home-copy h1 em{color:#D2ED75}
.ux-device-progress span{background:linear-gradient(90deg,#4A9762,#8FC788)}
.ux-discover-band{margin-top:43px}
.ux-discover-copy h2 em{color:#3F7D50}
.ux-discover-guide{padding:clamp(28px,3.4vw,47px)}
.ux-discover-guide h3{font-size:1.4rem!important}
.ux-guide-step{font-size:.96rem;gap:18px;padding:16px 0}
.ux-route-card,.ux-source-card,.equal-panel,.method-fact,.method-intro,.info-visual,
.ux-context-board,.ux-process-screen,.metric-visual,.ux-insight-card{
  border-color:#DAE5D9;box-shadow:0 9px 24px rgba(34,70,44,.085),0 2px 5px rgba(34,70,44,.035)}
.ux-route-card{min-height:288px;padding:29px 30px 26px;margin-bottom:16px;
  transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}
.ux-route-card:hover{transform:translateY(-4px);box-shadow:0 18px 31px rgba(35,72,46,.15);border-color:#B6D2B9}
.ux-route-card h3{font-size:1.41rem!important;margin:7px 0 12px!important}
.ux-route-card p{font-size:.96rem;line-height:1.65;color:#4F6254}
.ux-route-note{font-size:.81rem;color:#4B7054}
.ux-context-board{min-height:325px;padding:30px;background:#E6F0E4;border-color:#D4E4D2;
  display:flex;flex-direction:column;justify-content:center;gap:17px}
.ux-context-home h3{font-size:1.5rem!important;font-weight:850!important;color:#254A3A!important;
  line-height:1.25!important;letter-spacing:-.035em!important;margin:0!important}
.ux-context-top{font-size:.72rem;color:#3F6949}
.ux-context-mid{justify-content:flex-start;gap:12px}
.ux-context-symbol{display:grid;place-items:center;background:#F8FBF6;border:1px solid #D7E6D2;
  width:66px;height:66px;border-radius:16px;flex:none}
.ux-context-mid svg{width:35px;height:35px;color:#284F3A}
.ux-context-mid .connector{width:36px;max-width:8%;flex:1}
.ux-context-tags{gap:7px}.ux-context-tags span{font-size:.68rem;padding:9px 10px;background:#FCFEFC}
.ux-context-foot{color:#3F6550;font-size:.86rem;line-height:1.5}
.equal-panel{min-height:325px;height:100%;padding:clamp(26px,3vw,40px);background:#FFF}
.equal-panel h3{font-size:clamp(1.7rem,2vw,2.22rem)!important}
.equal-panel p{font-size:.95rem;line-height:1.72;color:#4E6657}
/* Native card containers. No dark hairlines, consistent spacing on filter/CTA. */
[data-testid="stVerticalBlockBorderWrapper"]{border:1px solid #D5E2D3!important;
  border-radius:22px!important;background:#FFF!important;box-shadow:0 9px 22px rgba(40,75,47,.07)!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:transparent!important;border:0!important;
  box-shadow:none!important;border-radius:inherit!important}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"]{row-gap:.9rem}
.panel-heading{align-items:center;gap:15px;margin:5px 0 15px}
.panel-heading h3{font-size:1.28rem!important;font-weight:850!important;color:#24432F!important}
.panel-heading p{font-size:.9rem;color:#566B5A;line-height:1.5;margin-top:6px}
.panel-icon{width:48px;height:48px;background:#EEF5E9;border-color:#D8E8D3;color:#28533A}
.metric-visual{min-height:180px;background:#FFF!important;padding:25px 24px 24px;
  display:flex;flex-direction:column;transition:transform .2s ease,box-shadow .2s ease}
.metric-visual:hover{transform:translateY(-2px);box-shadow:0 16px 30px rgba(34,72,46,.12)}
.metric-top{font-size:.99rem;font-weight:850;color:#315540;line-height:1.35;gap:10px;align-items:flex-start}
.metric-top>span:first-child{max-width:calc(100% - 45px)}
.metric-icon{color:#2A563B;background:#EFF5EA;border:1px solid #DBE9D9;
  width:38px;height:38px;border-radius:12px;flex:none;display:grid;place-items:center}
.metric-number{font-size:clamp(1.92rem,2.55vw,2.65rem);font-weight:900;color:#233A2B;
  overflow-wrap:normal;word-break:normal;margin:18px 0 8px;line-height:1.15}
.metric-unit{display:inline-block;font-size:.54em;letter-spacing:-.02em;margin-left:6px}
.metric-detail{font-size:.82rem;line-height:1.5;color:#5B7160;margin-top:auto}
.metric-visual.positive{border-top:4px solid #39865B;padding-top:22px}
.metric-visual.negative{border-top:4px solid #C8554F;padding-top:22px}
.metric-visual.positive .metric-icon{background:#E5F4E9;color:#39865B}
.metric-visual.negative .metric-icon{background:#FBECEB;color:#C8554F}
.metric-visual.positive .metric-number{color:#2E7B4F}
.metric-visual.negative .metric-number{color:#B74C47}
.metric-gauge{width:46px;height:46px;flex:none;position:relative;display:grid;place-items:center;color:#39865B}
.metric-gauge svg:first-child{width:46px;height:46px}.metric-gauge svg:last-child{position:absolute;width:18px;height:18px}
.metric-gauge .gauge-track,.metric-gauge .gauge-fill{fill:none;stroke-width:6}
.metric-gauge .gauge-track{stroke:#DCEADA}.metric-gauge .gauge-fill{stroke:#39865B;stroke-linecap:round}
.ux-booking-progress{padding:13px 0 24px;margin:6px 0 25px}
.ux-booking-progress-caption{color:#41614C;font-size:.98rem}
.ux-booking-progress-caption strong{color:#28794A}
.ux-booking-progress-track{background:#DDEADD;height:13px}
.ux-booking-progress-fill{background:linear-gradient(90deg,#3F915B,#94C783)}
/* INSIGHT: the right-hand panels show actual information, not icon-only whitespace. */
.ux-insight-card{padding:25px 28px;min-height:240px;border-radius:20px;border:1px solid #CEDFCB;
  background:linear-gradient(145deg,#E4F1E3,#F0F7EA);display:flex;flex-direction:column;justify-content:center;gap:8px}
.ux-insight-eyebrow{display:flex;align-items:center;gap:9px;color:#376345;
  font-size:.72rem;font-weight:850;letter-spacing:.09em}
.ux-insight-eyebrow svg{height:21px;width:21px}
.ux-insight-number{font-size:clamp(2.65rem,3vw,3.25rem);font-weight:900;letter-spacing:-.06em;
  line-height:1.05;color:#234F35;margin-top:13px}
.ux-insight-number span{font-size:.39em;letter-spacing:0;margin-left:7px}
.ux-insight-card h4{font-size:1.06rem;font-weight:800;color:#315A3E;margin:1px 0 0}
.ux-insight-divider{height:1px;background:#C8DEC7;margin:12px 0 6px}
.ux-insight-card p{font-size:.91rem;color:#425F4C;line-height:1.55;margin:0}
.ux-insight-card p strong{color:#254A3A}
.info-visual{padding:22px 24px;margin:13px 0;line-height:1.55;background:#FFF}
.info-visual b{font-size:1.05rem;color:#274733}
.info-visual p{font-size:.91rem;color:#526A59}
.pill-note{background:#E9F2E6;border-color:#D4E7D1;color:#3F6348}
/* Plotly chart surface and tick/legend contrast. Titles are in panel heading. */
[data-testid="stPlotlyChart"]{background:#FFF;border:1px solid #D8E4D8;border-radius:20px;
  padding:14px 14px 10px;box-shadow:0 8px 23px rgba(37,74,49,.075)}
[data-testid="stPlotlyChart"] .xtick text,[data-testid="stPlotlyChart"] .ytick text,
[data-testid="stPlotlyChart"] .legendtext{fill:#526858!important;opacity:1!important;font-size:12px!important}
[data-testid="stPlotlyChart"] .annotation-text{fill:#38664B!important;font-weight:800!important}
/* Buttons and disclosures */
.stButton button,.stDownloadButton button{min-height:48px!important;border-radius:13px!important;
  font-weight:760!important;box-shadow:0 4px 10px #284A3110!important;
  transition:transform .18s ease,box-shadow .18s ease,background-color .18s ease!important}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{
  background:#254A3A!important;border-color:#254A3A!important;color:#FFF!important}
.stButton button:not([kind="primary"]),.stDownloadButton button:not([kind="primary"]){
  background:#FFF!important;border:1px solid #C9DAC9!important;color:#254A3A!important}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-3px)!important;
  box-shadow:0 11px 23px rgba(37,74,49,.16)!important;filter:none!important}
.stButton button:focus-visible,.stDownloadButton button:focus-visible{outline:3px solid #C9E76B!important;outline-offset:3px!important}
.st-key-back_home button{background:#E5F0DF!important;border-color:#BDD6BA!important;min-height:44px!important;
  color:#254A3A!important;justify-content:flex-start!important;padding:8px 18px!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]{
  background:#254A3A!important;border-color:#254A3A!important;color:#FFF!important}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover{
  background:#E7F0E2!important;border-color:#CEDFC8!important}
[data-testid="stExpander"]{background:#FFF!important;border:1px solid #D7E3D5!important;
  border-radius:16px!important;overflow:hidden;box-shadow:0 5px 17px rgba(39,70,45,.055)}
[data-testid="stExpander"] summary{color:#254A3A!important;font-size:.96rem;font-weight:750;
  padding:7px 4px}
[data-testid="stExpander"] summary:hover{background:#F1F6EE!important}
[data-testid="stExpander"] svg{color:#315D40!important}
[data-testid="stRadio"] p,[data-testid="stRadio"] label{color:#254A3A!important;font-weight:750!important}
/* Native captions, tooltips and dividers must not inherit a ghost-white theme. */
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p,
[data-testid="stMainBlockContainer"] .stCaptionContainer{color:#506B59!important;opacity:1!important}
[data-testid="stMarkdownContainer"]>p{color:#526A58!important}
[data-testid="stMainBlockContainer"] hr,[data-testid="stDivider"] hr{
  border-color:#D4E1D4!important;opacity:1!important}
/* Methodology CTA: consistent light surface, no black boundary. */
.method-cta{padding:7px 1px 9px}
.method-cta h3{font-size:1.45rem!important;margin:7px 0!important;color:#254A3A!important}
.method-cta p{color:#536F5C;font-size:.94rem}
.ux-method-foot,.ux-process-caption,.ux-source-foot,.small-muted{color:#536C59}
/* Scene illustration retains data prominence and disclaimer readability. */
.ux-air-scene{box-shadow:0 9px 24px #24442E12;border-color:#D4E2D5;padding-bottom:66px}
.ux-air-skyline{bottom:42px;height:90px;opacity:.12}
.ux-air-disclaimer{bottom:12px;left:18px;right:18px;width:fit-content;
  max-width:calc(100% - 36px);padding:8px 12px;border:1px solid #DDEBDF;
  background:#F9FCF7ED;color:#315B40;font-weight:770;font-size:.73rem;
  line-height:1.45;border-radius:10px}
.ux-air-data{margin-top:65px}
@media(max-width:1170px){.ux-context-board,.equal-panel{min-height:310px}}
@media(max-width:850px){.ux-context-board,.equal-panel{min-height:auto}.ux-context-board{padding:25px}}
@media(max-width:590px){
  [data-testid="stMainBlockContainer"]{padding:3.5rem .95rem 2.7rem!important}
  .ux-topbar{flex-wrap:wrap;gap:10px}.ux-topbar .ux-wordmark{font-size:1.63rem}
  .ux-topbar-meta{justify-content:flex-start}
  .ux-page-hero{padding:26px 23px;min-height:245px;margin-bottom:24px}
  .ux-page-copy h1{font-size:2.2rem!important}
  .metric-visual{min-height:163px}.metric-number{font-size:2.06rem}
  .ux-context-board{padding:25px}.ux-context-home h3{font-size:1.35rem!important}
  .ux-context-symbol{height:54px;width:54px}.ux-context-mid svg{height:28px;width:28px}
  .ux-insight-card{min-height:220px;padding:23px}
  .ux-air-scene{height:365px}.ux-air-data{margin-top:80px}
  .ux-air-disclaimer{font-size:.67rem}
}
@media(prefers-reduced-motion:reduce){
  .stButton button,.stDownloadButton button,.ux-route-card,.metric-visual{transition:none!important}
  .stButton button:hover,.stDownloadButton button:hover,.ux-route-card:hover,.metric-visual:hover{transform:none!important}
}


/* ────────────────────────────────────────────────────────────────────
   LARAS v5 · typography, dates, surfaces, unified method-card grid
   A single final cascade, not an extra style block after the app.
   ──────────────────────────────────────────────────────────────────── */
:root{--laras-bg:#F2F5EF;--laras-ink:#203C2C;--laras-green:#254A3A;
      --laras-muted:#486451;--laras-soft:#EDF4E9;--laras-line:#E4EBE0;
      --laras-shadow:0 10px 28px rgba(31,68,42,.095)}

/* Main navigation and action buttons always have legible text. */
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"],
section[data-testid="stSidebar"] .stButton button[kind="primary"]{
  background:var(--laras-green)!important;color:#fff!important;
  border:0!important;box-shadow:0 6px 16px rgba(25,74,40,.15)!important}
.stButton button[kind="primary"] *, .stDownloadButton button[kind="primary"] *,
section[data-testid="stSidebar"] .stButton button[kind="primary"] *{
  color:#fff!important;opacity:1!important}
.stButton button[kind="primary"] svg, .stDownloadButton button[kind="primary"] svg,
section[data-testid="stSidebar"] .stButton button[kind="primary"] svg{
  fill:none!important;color:#fff!important}
.stButton button:not([kind="primary"]) *, .stDownloadButton button:not([kind="primary"]) *{
  color:var(--laras-green)!important;opacity:1!important}

/* Use single soft surfaces; no double borders or black outlines. */
[data-testid="stVerticalBlockBorderWrapper"]{
  border:0!important;outline:0!important;border-radius:22px!important;
  box-shadow:var(--laras-shadow)!important;background:#fff!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{
  background:transparent!important;border:0!important;outline:0!important;
  box-shadow:none!important}
[data-testid="stVerticalBlockBorderWrapper"]::before,
[data-testid="stVerticalBlockBorderWrapper"]::after{border:0!important}
[data-testid="stExpander"]{border:0!important;outline:0!important;
  box-shadow:0 6px 18px rgba(31,68,42,.065)!important;border-radius:16px!important}
[data-testid="stExpander"] details,[data-testid="stExpander"] summary,
[data-testid="stExpander"] > div{border:0!important;outline:0!important;box-shadow:none!important}
[data-testid="stExpander"] summary{background:#fff!important;padding:11px 9px!important;color:var(--laras-green)!important}
[data-testid="stExpander"] summary:hover{background:#F5F9F3!important}
[data-testid="stExpander"] details,[data-testid="stExpander"] summary{outline:none!important;border:0!important}
[data-testid="stExpander"]:focus-within{outline:2px solid #AFCDB1!important;outline-offset:2px}

/* Period filter: one borderless, pale surface, comfortable vertical rhythm. */
.st-key-filter_booking_panel,.st-key-filter_air_panel{
  background:#fff!important;border:0!important;border-radius:22px!important;
  padding:25px 28px 24px!important;margin:3px 0 24px!important;
  box-shadow:var(--laras-shadow)!important}
.st-key-filter_booking_panel [data-testid="stVerticalBlockBorderWrapper"],
.st-key-filter_air_panel [data-testid="stVerticalBlockBorderWrapper"]{
  border:0!important;box-shadow:none!important}
.st-key-filter_booking_panel .panel-heading,
.st-key-filter_air_panel .panel-heading{margin:0 0 18px!important}
/* Methodology pair: one CSS grid, exact same height, spacing and size. */
.ux-method-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);
  gap:24px;align-items:stretch;margin:4px 0 18px}
.ux-method-card{min-height:375px;height:100%;padding:34px 36px 31px;
  display:flex;flex-direction:column;min-width:0;border:0;border-radius:22px;
  background:#fff;box-shadow:var(--laras-shadow);color:var(--laras-ink)}
.ux-method-card h3{font-size:clamp(1.4rem,1.7vw,1.65rem)!important;
  letter-spacing:-.035em!important;font-weight:850!important;
  line-height:1.25!important;color:var(--laras-ink)!important;
  margin:0 0 21px!important}
.ux-method-card p{font-size:1rem;line-height:1.7;color:#455E4D;margin:0}
.ux-method-card-structure .ux-method-card-top p{max-width:580px}
.ux-method-stats{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:27px 0 20px}
.ux-method-stat{display:flex;flex-direction:column;justify-content:center;gap:9px;
  background:#EEF5E9;border-radius:17px;padding:18px 23px;min-height:130px}
.ux-method-stat strong{font-size:2.38rem;line-height:1;font-weight:900;color:#254A3A;letter-spacing:-.055em}
.ux-method-stat span{font-size:.97rem;color:#496450;font-weight:630}
.ux-method-card-footer{margin-top:auto!important;font-size:.95rem!important}
.ux-method-card-footer strong{color:#254A3A;font-weight:800}
.ux-method-limit-list{margin:0;padding:0;list-style:none;flex:1;
  display:flex;flex-direction:column;justify-content:space-between;gap:16px}
.ux-method-limit-list li{display:grid;grid-template-columns:33px minmax(0,1fr);
  align-items:start;gap:15px;font-size:1rem;line-height:1.57;
  font-weight:520;color:#405947}
.ux-method-limit-list strong{font-weight:810;color:#254A3A}
.ux-limit-no{display:grid;place-items:center;width:32px;height:32px;
  border-radius:11px;background:#E9F3E7;color:#2E7449;font-weight:850;font-size:.86rem}

/* Methodology layout rhythm: clear separation without card outlines. */
.ux-method-grid{margin-bottom:8px!important}
.ux-method-card-gap{display:block;height:46px;min-height:46px}
.ux-method-cta-gap{display:block;height:44px;min-height:44px}
.method-cta{border:0!important;outline:0!important;box-shadow:none!important;
  background:transparent!important;padding:0 2px 10px!important;margin:0 0 8px!important}
.method-cta h3{font-size:clamp(1.5rem,1.8vw,1.85rem)!important;
  color:#203C2C!important;line-height:1.2!important;margin:13px 0 9px!important}
.method-cta p{font-size:.96rem!important;line-height:1.65!important;color:#486451!important}
@media(max-width:590px){.ux-method-card-gap{height:28px;min-height:28px}
  .ux-method-cta-gap{height:30px;min-height:30px}}

/* Plotly panel title already communicates meaning; remove annotation remnants. */
[data-testid="stPlotlyChart"]{border:0!important;box-shadow:var(--laras-shadow)!important;
  padding:14px 13px 11px;border-radius:20px!important}
[data-testid="stPlotlyChart"] .annotation-text{display:none!important}
@media(max-width:990px){
  .ux-method-grid{grid-template-columns:1fr;gap:18px}
  .ux-method-card{height:auto;min-height:0;padding:28px}
  .ux-method-limit-list{gap:21px}
}
@media(max-width:590px){
  .ux-method-card{padding:25px 23px}
  .ux-method-card h3{font-size:1.36rem!important}
  .ux-method-stat{padding:16px;min-height:110px}
  .ux-method-limit-list li{font-size:.94rem}
  .st-key-filter_booking_panel,.st-key-filter_air_panel{padding:19px 17px 18px!important}
}


/* Temporary unmistakable deployed-version indicator. */
.ux-topbar-meta .ux-build-label{background:#254A3A!important;color:#FFFFFF!important;
  border:0!important;font-weight:850!important;letter-spacing:.065em!important;
  padding:9px 13px!important}

/* ── LARAS V8: Kalender terang, kontras konsisten ───────────────────────────
   Input tanggal + portal kalender terpisah dari layout utama di Streamlit.
   Gunakan config.toml (theme.base=light) agar warna sistem portal benar.
   Selector tambahan ini mendukung varian DateInput lama dan baru. */
[data-testid="stDateInput"] label,
[data-testid="stDateInput"] label p{
  color:#254A3A!important;font-size:1rem!important;font-weight:800!important;opacity:1!important;
}
[data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stDateInput"] [data-baseweb="base-input"],
[data-testid="stDateInput"] [data-baseweb="input"]>div,
[data-testid="stDateInput"] [data-baseweb="base-input"]>div,
[data-testid="stDateInput"] [data-baseweb="datepicker"],
[data-testid="stDateInput"] [role="group"],
[data-testid="stDateInput"] input{
  background-color:#FFFFFF!important;
  color:#254A3A!important;
  -webkit-text-fill-color:#254A3A!important;
  border-color:#D8E6D7!important;
  box-shadow:none!important;
}
[data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stDateInput"] [data-baseweb="datepicker"],
[data-testid="stDateInput"] [role="group"]{
  border:1px solid #D8E6D7!important;border-radius:13px!important;
}
[data-testid="stDateInput"] input{
  font-size:1rem!important;font-weight:720!important;caret-color:#254A3A!important;
}
[data-testid="stDateInput"] input::selection{background:#D7EBCF!important;color:#254A3A!important}
[data-testid="stDateInput"] svg,
[data-testid="stDateInput"] button{
  color:#326847!important;opacity:1!important;
}
[data-testid="stDateInput"] button svg{
  stroke:currentColor!important;color:#326847!important;
}
[data-testid="stDateInput"] :is(input,[role="group"]):focus-visible{
  outline:2px solid #6DAC78!important;outline-offset:2px!important;
}
/* Popup kalender BaseWeb, dirender di portal di luar container input. */
[data-baseweb="popover"]:has([data-baseweb="calendar"]),
[data-baseweb="popover"]:has([role="grid"]),
[data-baseweb="calendar"],
[data-baseweb="datepicker"] [data-baseweb="calendar"],
[data-baseweb="calendar"]>div{
  background:#FFFFFF!important;background-color:#FFFFFF!important;
  color:#254A3A!important;
  border-color:#E3EBE2!important;
}
[data-baseweb="calendar"],
[data-baseweb="popover"]:has([data-baseweb="calendar"]){
  border:1px solid #E0E9DE!important;border-radius:16px!important;
  box-shadow:0 18px 40px rgba(27,63,39,.15)!important;
  overflow:hidden;
}
[data-baseweb="calendar"] :is([role="grid"],[role="row"],[role="rowgroup"],
  [role="columnheader"],[role="gridcell"]){
  background-color:#FFFFFF!important;color:#254A3A!important;
}
[data-baseweb="calendar"] :is(button,[role="button"]),
[data-baseweb="calendar"] [role="gridcell"] :is(button,span,div),
[data-baseweb="calendar"] [role="columnheader"]{
  color:#254A3A!important;-webkit-text-fill-color:#254A3A!important;
  opacity:1!important;
}
/* Rentang tanggal: warna ringan, tanggal terpilih hijau solid. */
[data-baseweb="calendar"] [data-highlighted="true"]:not([aria-selected="true"]),
[data-baseweb="calendar"] [data-range-selected="true"]:not([aria-selected="true"]){
  background:#E9F4E7!important;color:#254A3A!important;
}
[data-baseweb="calendar"] :is([aria-selected="true"],[data-selected="true"]),
[data-baseweb="calendar"] :is([aria-selected="true"],[data-selected="true"]) :is(button,span,div){
  background-color:#39865B!important;color:#FFFFFF!important;
  -webkit-text-fill-color:#FFFFFF!important;
}
[data-baseweb="calendar"] [aria-disabled="true"],
[data-baseweb="calendar"] [aria-disabled="true"] *{
  color:#9CAB9C!important;-webkit-text-fill-color:#9CAB9C!important;
}
[data-baseweb="calendar"] [role="gridcell"]:hover:not([aria-disabled="true"]):not([aria-selected="true"]){
  background:#E9F4E7!important;
}
/* Popup kalender React Aria pada rilis Streamlit baru. */
[role="dialog"]:has([role="grid"]):not([data-testid="stDialog"]),
[data-rac] [role="grid"],
[data-rac] [role="gridcell"]{
  background-color:#FFFFFF!important;color:#254A3A!important;
}
[role="dialog"]:has([role="grid"]):not([data-testid="stDialog"]) button{
  color:#254A3A!important;
}
[role="dialog"]:has([role="grid"]):not([data-testid="stDialog"]) [aria-selected="true"]{
  background:#39865B!important;color:#FFFFFF!important;
}
/* Visually separate the input from surrounding card without black outlines. */
.st-key-filter_booking_panel [data-testid="stDateInput"],
.st-key-filter_air_panel [data-testid="stDateInput"]{
  border:0!important;background:transparent!important;
}

</style>""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
# Native Streamlit navigation buttons: keyboard-accessible, with an active state.
# The sidebar open/close controls remain native Streamlit controls.
MENU = (
    ("Beranda / Kenali Data", "Beranda", ":material/home:", "nav_home"),
    ("Overview Booking", "Overview Booking", ":material/directions_car:", "nav_booking"),
    ("Analisis Kualitas Udara", "Analisis Kualitas Udara", ":material/air:", "nav_air"),
    ("Tentang Data & Metodologi", "Tentang Data & Metodologi", ":material/menu_book:", "nav_method"),
)
if st.session_state.get("navigasi_halaman") not in {item[0] for item in MENU}:
    st.session_state["navigasi_halaman"] = MENU[0][0]

st.sidebar.markdown("""<div class='ux-sidebar-brand'><span class='ux-brand-copy'>
<span class='ux-laras-sidebar-expansion'>Layanan Analitik Reservasi dan Atmosfer</span>
<small>STUDI DELHI NCR · 2024</small>
</span></div>""", unsafe_allow_html=True)
st.sidebar.markdown('<div class="nav-caption">MENU ANALISIS</div>', unsafe_allow_html=True)
for target, title, icon, key in MENU:
    st.sidebar.button(
        title,
        icon=icon,
        type="primary" if st.session_state["navigasi_halaman"] == target else "secondary",
        use_container_width=True,
        key=key,
        on_click=pindah_halaman,
        args=(target,),
    )
st.sidebar.divider()
st.sidebar.caption("Studi kasus analitik independen · Data tidak real-time")
st.sidebar.caption(f"Versi tampilan: {APP_UI_BUILD}")

if st.sidebar.button("Periksa koneksi data", type="secondary", use_container_width=True):
    st.cache_data.clear()
    st.rerun()
halaman = st.session_state["navigasi_halaman"]
MODE = jenis_sumber_data()
if MODE == "postgresql":
    mode_label = "DATA WAREHOUSE AKTIF"
    mode_class = ""
elif MODE == "snapshot":
    mode_label = "SNAPSHOT DW 2024"
    mode_class = ""
else:
    mode_label = "DATA BELUM TERHUBUNG"
    mode_class = "demo"

# The brand lives in the topbar; the sidebar keeps its native accessible toggle.
st.markdown(
    f"""<header class='ux-topbar'>
      <div class='ux-brand'><strong class='ux-wordmark'>LARAS</strong>
        <span class='ux-brand-subtitle'>BOOKING &amp; KUALITAS UDARA</span></div>
      <div class='ux-topbar-meta'><span>DELHI NCR / 2024</span>
        <span class='ux-data-status {escape(mode_class)}'>{escape(mode_label)}</span>
        <span class='ux-build-label'>{escape(APP_UI_BUILD)}</span></div>
    </header>""",
    unsafe_allow_html=True,
)
# Visible navigation for users who closed the sidebar. Do not fake HTML buttons.
if halaman != "Beranda / Kenali Data":
    st.button(
        "← Kembali ke Beranda", key="back_home", type="secondary",
        on_click=pindah_halaman, args=("Beranda / Kenali Data",),
    )
if MODE == "none":
    st.warning("Data belum tersedia. Periksa koneksi PostgreSQL atau berkas snapshot pada folder data/.")

# ---------------- PAGE: HOME ----------------
if halaman == "Beranda / Kenali Data":
    render_hero(
        "STUDI KASUS DELHI NCR 2024",
        "Jelajahi Mobilitas dan Kualitas Udara",
        "Analisis data booking perjalanan dan PM2.5 untuk memahami pola mobilitas di Delhi NCR.",
        "hero_home.webp",
    )
    # Jarak eksplisit agar tombol tidak menempel atau menutup sudut hero.
    # Proporsi kolom mengikuti split visual hero (1.04 : 0.96).
    st.markdown('<div class="ux-hero-cta-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
    cta1, cta2 = st.columns([1.04, 0.96], gap="medium")
    with cta1:
        st.button("Jelajahi Overview Booking  →", type="primary", use_container_width=True, on_click=pindah_halaman, args=("Overview Booking",))
    with cta2:
        st.button("Lihat Kualitas Udara  →", use_container_width=True, on_click=pindah_halaman, args=("Analisis Kualitas Udara",))

    st.markdown("""<section class="ux-discover-band" aria-labelledby="ux-discover-title">
      <div class="ux-discover-copy">
        <span class="ux-section-index">01 / MENGENAL LARAS</span>
        <h2 id="ux-discover-title">Dua perspektif data.<br><em>Satu cerita yang jelas.</em></h2>
        <p><strong>LARAS</strong> adalah <b>Layanan Analitik Reservasi dan Atmosfer</b> —
        Studi Delhi NCR 2024. Dashboard ini membantu membaca pola booking perjalanan
        dan konsentrasi PM2.5 secara deskriptif, tanpa menyimpulkan sebab-akibat.</p>
        <div class="ux-discover-tags"><span>Booking 2024</span><span>PM2.5 harian</span><span>Data historis</span></div>
      </div>
      <div class="ux-discover-guide">
        <span class="ux-section-index">PANDUAN CEPAT / 03 LANGKAH</span>
        <h3>Baru pertama kali? Mulai di sini.</h3>
        <div class="ux-guide-step"><b>01</b><span>Buka <strong>Overview Booking</strong> lalu atur rentang tanggal.</span></div>
        <div class="ux-guide-step"><b>02</b><span>Temukan booking selesai dan tidak selesai pada KPI.</span></div>
        <div class="ux-guide-step"><b>03</b><span>Buka <strong>Kualitas Udara</strong> dan jelajahi PM2.5 harian.</span></div>
      </div>
    </section>""", unsafe_allow_html=True)

    section_head("02", "Jelajahi Dashboard", "Tiga jalur untuk memahami aktivitas booking, udara, dan sumber analisis.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        card_illustrated("Analisis Perjalanan", "Booking selesai, pembatalan, dan distribusi jenis kendaraan.", "delhi_road.webp", "car", "Fokus pada pola aktivitas booking.")
        st.button("Buka Overview Booking  →", key="home_card_booking", use_container_width=True, on_click=pindah_halaman, args=("Overview Booking",))
    with c2:
        card_illustrated("Analisis Kualitas Udara", "Pola PM2.5 dan eksplorasi visual harian berdasarkan tanggal.", "air_sensor.webp", "cloud", "Visualisasi bersifat konseptual.")
        st.button("Buka Kualitas Udara  →", key="home_card_air", use_container_width=True, on_click=pindah_halaman, args=("Analisis Kualitas Udara",))
    with c3:
        card_illustrated("Kenali Data", "Metode ETL, struktur warehouse, dan batasan interpretasi hasil.", "woman_office.webp", "database", "Bagian transparansi data dan metodologi.")
        st.button("Buka Metodologi  →", key="home_card_method", use_container_width=True, on_click=pindah_halaman, args=("Tentang Data & Metodologi",))

    section_head("03", "Sekilas Data 2024", "Ringkasan angka historis pada cakupan data yang tersedia.")
    try:
        rk = ringkasan_booking(AWAL_2024, AKHIR_2024, MODE)
        uh = pm25_harian(AWAL_2024, AKHIR_2024, MODE).dropna(subset=["pm25"])
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            metric_box("Booking sampel", rupiah_integer(rk["total"]), "car", "Data booking publik 2024")
        with m2:
            metric_box("Hari pengukuran", rupiah_integer(len(uh)), "calendar", "Tanggal dengan data PM2.5" if MODE in ("postgresql", "snapshot") else "Tanggal PM2.5 tersedia", "soft")
        with m3:
            metric_box("Rata-rata PM2.5 harian", f"{bilangan(uh['pm25'].mean())} µg/m³" if not uh.empty else "–", "cloud", "Seri CPCB ITO Delhi" if MODE in ("postgresql", "snapshot") else "Seri data tidak tersedia")
    except Exception:
        st.info("Ringkasan data belum dapat dimuat. Periksa sumber data.")

    section_head("04", "Dua Sumber, Satu Dashboard", "Data berbeda, dibaca melalui konteks waktu yang sama.")
    left, right = st.columns(2, gap="medium", vertical_alignment="top")
    with left:
        info_panel(
            "Perjalanan bertemu data kualitas udara",
            "DATA & KONTEKS",
            "Data booking membantu membaca aktivitas pemesanan. Pengukuran CPCB menunjukkan konsentrasi PM2.5 di stasiun ITO Delhi. Keduanya dibandingkan berdasarkan tanggal untuk eksplorasi deskriptif, bukan untuk menyimpulkan sebab-akibat.",
        )
    with right:
        st.markdown(f"""<div class='ux-context-board ux-context-home'>
          <div class='ux-context-top'>DUA SUMBER DATA · SATU PERIODE</div>
          <h3>Satu linimasa, dua perspektif.</h3>
          <div class='ux-context-mid'><span class='ux-context-symbol'>{ikon_svg('car',42)}</span>
            <span class='connector'></span><span class='ux-context-symbol'>{ikon_svg('database',42)}</span>
            <span class='connector'></span><span class='ux-context-symbol'>{ikon_svg('cloud',42)}</span></div>
          <div class='ux-context-tags'><span>BOOKING 2024</span><span>PM2.5 HARIAN</span><span>DESKRIPTIF</span></div>
          <div class='ux-context-foot'>Dibaca berdasarkan tanggal yang sama, bukan hubungan sebab-akibat.</div>
          </div>""", unsafe_allow_html=True)

# ---------------- PAGE: BOOKING ----------------
elif halaman == "Overview Booking":
    render_hero(
        "PERJALANAN · DELHI NCR 2024",
        "Overview Booking",
        "Pantau jumlah booking, tingkat penyelesaian, alasan tidak selesai, dan distribusi jenis kendaraan.",
        "hero_booking.webp",
    )
    with st.container(border=False, key="filter_booking_panel"):
        panel_head("calendar", "Filter Periode", "Seluruh KPI dan grafik mengikuti rentang tanggal ini.")
        awal, akhir = filter_periode("booking", "Pilih rentang tanggal booking")
    try:
        r = ringkasan_booking(awal, akhir, MODE)
        total = r["total"]
        selesai = r["selesai"]
        tidak = total - selesai
        pct = (100 * selesai / total) if total else 0

        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1:
            metric_box("Total Booking", rupiah_integer(total), "car", "Dalam periode terpilih")
        with k2:
            metric_box("Booking Selesai", rupiah_integer(selesai), "check", "Perjalanan terselesaikan", "positive")
        with k3:
            metric_box("Tidak Selesai", rupiah_integer(tidak), "alert", "Semua status selain selesai", "negative")
        with k4:
            metric_box("Tingkat Penyelesaian", f"{bilangan(pct)}%", "chart", "Booking selesai ÷ total", "positive", progress=pct)
        # Persentase dinamis: lebar isi bar mengikuti rasio booking selesai pada filter aktif.
        lebar_progress = max(0.0, min(100.0, pct))
        st.markdown(
            f"""<div class='ux-booking-progress'>
              <p class='ux-booking-progress-caption'><strong>{bilangan(pct)}%</strong> booking selesai dari {rupiah_integer(total)} booking</p>
              <div class='ux-booking-progress-track' role='progressbar'
                aria-label='Persentase booking selesai' aria-valuemin='0' aria-valuemax='100'
                aria-valuenow='{lebar_progress:.2f}'>
                <span class='ux-booking-progress-fill' style='width:{lebar_progress:.2f}%'></span>
              </div>
            </div>""",
            unsafe_allow_html=True,
        )

        section_head("01", "Tren & Temuan Booking", "Amati perubahan aktivitas reservasi pada periode yang dipilih.")
        kiri, kanan = st.columns([1.8, 1], gap="medium")
        trend = tren_booking(awal, akhir, MODE)
        with kiri:
            panel_head("chart", "Tren Booking Harian", "Total booking dan booking selesai berdasarkan tanggal.")
            if not trend.empty:
                fig = px.line(
                    trend,
                    x="tanggal",
                    y=["total_booking", "booking_selesai"],
                    color_discrete_map={"total_booking": "#597665", "booking_selesai": "#39865B"},
                    labels={"tanggal": "Tanggal", "value": "Jumlah Booking", "variable": "Status"},
                )
                fig.for_each_trace(lambda t: t.update(name="Total Booking" if t.name == "total_booking" else "Booking Selesai", line=dict(width=3 if t.name == "booking_selesai" else 2.4)))
                plot_style(fig, 410)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Tidak ada booking untuk periode terpilih.")
        with kanan:
            panel_head("car", "Sorotan Periode", "Ringkasan cepat pada rentang tanggal yang sama.")
            st.markdown(f"""<article class='ux-insight-card'>
              <div class='ux-insight-eyebrow'>{ikon_svg('car',19)} BOOKING / RINGKASAN PERIODE</div>
              <div class='ux-insight-number'>{rupiah_integer(tidak)}</div>
              <h4>Booking belum selesai</h4>
              <div class='ux-insight-divider'></div>
              <p><strong>{bilangan(100-pct)}%</strong> dari seluruh booking periode ini.</p>
              </article>""", unsafe_allow_html=True)
            if not trend.empty:
                peak = trend.loc[trend["total_booking"].idxmax()]
                st.markdown(f"<div class='info-visual'><b>Puncak harian: {rupiah_integer(int(peak['total_booking']))} booking</b><p>{peak['tanggal'].strftime('%d %B %Y')}</p></div>", unsafe_allow_html=True)

        section_head("02", "Alasan & Jenis Kendaraan", "Lihat faktor yang tercatat dan distribusi jenis kendaraan.")
        ca, cb = st.columns([1.25, 1], gap="medium")
        alasan = rincian_alasan(awal, akhir, MODE)
        kendaraan = booking_per_kendaraan(awal, akhir, MODE)
        with ca:
            panel_head("alert", "Alasan Booking Tidak Selesai", "Kategori asli berdasarkan data yang tersedia.")
            if not alasan.empty:
                figa = px.bar(
                    alasan,
                    x="jumlah",
                    y="alasan",
                    color="jenis_alasan",
                    orientation="h",
                    color_discrete_sequence=["#254A3A", "#5C9E73", "#B0CB94", "#D1A664"],
                    labels={"jumlah": "Jumlah Booking", "alasan": "Alasan", "jenis_alasan": "Kategori"},
                )
                figa.update_layout(yaxis={"categoryorder": "total ascending", "title": ""}, bargap=.24)
                plot_style(figa, 545)
                figa.update_layout(
                    margin=dict(l=8, r=15, t=15, b=92),
                    legend=dict(orientation="h", y=-.24, x=0, title_text="", font=dict(size=11)),
                )
                st.plotly_chart(figa, use_container_width=True)
            else:
                st.info("Tidak ada rincian alasan.")
            st.caption('“Tidak ada” berarti alasan spesifik tidak tercatat, bukan otomatis pembatalan oleh pihak tertentu.')
        with cb:
            panel_head("car", "Jenis Kendaraan", "Distribusi total booking per jenis kendaraan.")
            if not kendaraan.empty:
                mode_grafik = st.radio(
                    "Tampilan grafik kendaraan", ["Donut", "Batang"],
                    horizontal=True, key="jenis_kendaraan_view",
                )
                warna = warna_kendaraan(kendaraan)
                if mode_grafik == "Donut":
                    figv = px.pie(
                        kendaraan, names="kendaraan", values="jumlah", color="kendaraan",
                        color_discrete_map=warna, hole=0.58,
                    )
                    figv.update_traces(
                        sort=False, textinfo="none",
                        marker=dict(line=dict(color="#FFFFFF", width=2.5)),
                        hovertemplate="<b>%{label}</b><br>%{value:,.0f} booking<br>%{percent}<extra></extra>",
                    )
                    plot_style(figv, 470, False)
                    figv.update_layout(
                        hovermode="closest", showlegend=True,
                        margin=dict(l=12, r=12, t=16, b=98),
                        legend=dict(orientation="h", y=-0.11, x=0.01, xanchor="left",
                                    title_text="", font=dict(size=11, color="#365244")),
                        annotations=[dict(text=f"<b>{rupiah_integer(int(kendaraan['jumlah'].sum()))}</b>"
                                          "<br><span style='font-size:11px'>booking</span>",
                                          x=0.5, y=0.5, font=dict(size=21, color="#254A3A"),
                                          showarrow=False)],
                    )
                    st.plotly_chart(figv, use_container_width=True)
                    st.caption("Donut menunjukkan proporsi kategori terhadap total kendaraan tercatat.")
                else:
                    # Horizontal bars keep long vehicle names and values legible.
                    figv = px.bar(
                        kendaraan, x="jumlah", y="kendaraan", text="jumlah",
                        color="kendaraan", color_discrete_map=warna,
                        orientation="h", labels={"kendaraan": "Jenis Kendaraan", "jumlah": "Jumlah Booking"},
                    )
                    figv.update_traces(textposition="outside", cliponaxis=False,
                                       hovertemplate="%{y}: %{x:,.0f} booking<extra></extra>")
                    plot_style(figv, 470, False)
                    figv.update_layout(
                        showlegend=False,
                        margin=dict(l=16, r=35, t=18, b=35),
                        yaxis=dict(categoryorder="total ascending", title_text=""),
                        xaxis=dict(title_text="Jumlah Booking", range=[0, float(kendaraan["jumlah"].max()) * 1.20]),
                    )
                    st.plotly_chart(figv, use_container_width=True)
                    st.caption("Batang memudahkan perbandingan jumlah antarkategori.")
            else:
                st.info("Tidak ada data kendaraan.")

        with st.expander("Rincian alasan dan unduh CSV"):
            st.dataframe(alasan, use_container_width=True, hide_index=True)
            st.download_button("Unduh rincian alasan (CSV)", alasan.to_csv(index=False).encode("utf-8-sig"), file_name="alasan_booking_tidak_selesai.csv", mime="text/csv")
        with st.expander("Ringkasan status booking"):
            status = pd.DataFrame([
                ("Selesai", r["selesai"]),
                ("Dibatalkan driver", r["batal_driver"]),
                ("Dibatalkan pelanggan", r["batal_pelanggan"]),
                ("Tidak menemukan driver", r["no_driver"]),
                ("Tidak tuntas", r["incomplete"]),
            ], columns=["Status", "Jumlah Booking"])
            st.dataframe(status, use_container_width=True, hide_index=True)
            if int(status["Jumlah Booking"].sum()) != total:
                st.warning("Jumlah status berbeda dari total booking. Periksa kualitas data.")
            if not alasan.empty and int(alasan["jumlah"].sum()) != tidak:
                st.caption("Rincian alasan hanya mencakup status dengan alasan yang tercatat; jumlahnya bisa lebih kecil dari total booking tidak selesai.")
    except Exception as e:
        st.error("Data booking belum dapat dimuat. Periksa Docker, PostgreSQL, dan secrets.toml.")
        with st.expander("Jenis kesalahan"):
            st.code(type(e).__name__)

# ---------------- PAGE: AIR ----------------
elif halaman == "Analisis Kualitas Udara":
    render_hero(
        "PM2.5 · STASIUN ITO DELHI",
        "Analisis Kualitas Udara",
        "Eksplorasi tren konsentrasi PM2.5 dan bandingkan secara deskriptif dengan performa booking.",
        "hero_air.webp",
    )
    with st.container(border=False, key="filter_air_panel"):
        panel_head("calendar", "Ringkasan Periode", "Filter ini mengendalikan KPI dan kedua grafik.")
        awal, akhir = filter_periode("udara", "Pilih rentang tanggal kualitas udara")
    try:
        semua = pm25_harian(awal, akhir, MODE)
        udara = semua.dropna(subset=["pm25"]).copy()
        if udara.empty:
            st.info("Tidak ada pengukuran PM2.5 yang valid dalam periode ini.")
        else:
            rata = float(udara["pm25"].mean())
            puncak = float(udara["pm25"].max())
            peak = udara.loc[udara["pm25"].idxmax()]
            a, b, c = st.columns(3, gap="small")
            with a:
                metric_box("Rata-rata PM2.5 harian", f"{bilangan(rata)} µg/m³", "cloud", "Rata-rata dari rerata harian")
            with b:
                metric_box("PM2.5 harian tertinggi", f"{bilangan(puncak)} µg/m³", "chart", peak["tanggal"].strftime("%d-%m-%Y"), "soft")
            with c:
                metric_box("Hari dengan data PM2.5", rupiah_integer(len(udara)), "calendar", "Hari dengan pembacaan valid" if MODE in ("postgresql", "snapshot") else "Data tidak tersedia")

            section_head("01", "Tren PM2.5", "Baca rata-rata konsentrasi harian pada rentang tanggal aktif.")
            p1, p2 = st.columns([1.8, 1], gap="medium")
            with p1:
                panel_head("chart", "Grafik Konsentrasi Harian", "Rata-rata PM2.5 harian pada periode aktif." if MODE in ("postgresql", "snapshot") else "Data tidak tersedia.")
                fig = px.line(udara, x="tanggal", y="pm25", color_discrete_sequence=["#39865B"], labels={"tanggal": "Tanggal", "pm25": "PM2.5 (µg/m³)"})
                fig.update_traces(line=dict(width=2.8))
                plot_style(fig, 410, False)
                st.plotly_chart(fig, use_container_width=True)
            with p2:
                panel_head("cloud", "Sorotan Periode", "Pengamatan deskriptif dari data terpilih.")
                st.markdown(f"""<article class='ux-insight-card'>
                  <div class='ux-insight-eyebrow'>{ikon_svg('cloud',19)} STASIUN ITO / DELHI</div>
                  <div class='ux-insight-number'>{bilangan(puncak)}<span>µg/m³</span></div>
                  <h4>PM2.5 harian tertinggi</h4>
                  <div class='ux-insight-divider'></div>
                  <p>Terukur pada <strong>{peak['tanggal'].strftime('%d-%m-%Y')}</strong>.</p>
                  </article>""", unsafe_allow_html=True)
                minimum = float(udara["pm25"].min())
                st.markdown(f"<div class='info-visual'><b>Rentang konsentrasi</b><p>{bilangan(minimum)} hingga {bilangan(puncak)} µg/m³ pada periode terpilih.</p></div>", unsafe_allow_html=True)

            section_head("02", "Eksplorasi Harian", "Pilih tanggal untuk melihat visual konseptual; KPI periode tetap.")
            e1, e2 = st.columns([1.15, 1], gap="medium")
            with e2:
                tanggal = st.date_input("Tanggal untuk ilustrasi harian", value=udara["tanggal"].max().date(), min_value=awal, max_value=akhir, format="DD/MM/YYYY", key=f"explore_{awal.isoformat()}_{akhir.isoformat()}")
            hari = udara.loc[udara["tanggal"].dt.date == tanggal]
            if hari.empty:
                st.info("Tidak ada pengukuran PM2.5 valid untuk tanggal ini; pilih hari lain.")
            else:
                val = float(hari.iloc[0]["pm25"])
                kategori, nama, penjelasan = kategori_visual_pm25(val)
                with e1:
                    st.markdown(scene_udara_ui(kategori, val, tanggal), unsafe_allow_html=True)
                with e2:
                    st.markdown(f"<div class='info-visual'><span class='eyebrow'>KONDISI ILUSTRASI · {escape(kategori.upper())}</span><div class='metric-number'>{bilangan(val)} µg/m³</div><p>{escape(penjelasan)}</p></div>", unsafe_allow_html=True)
                    st.markdown("<div class='pill-note'>Tiga tingkat visual: ≤60, >60–90, dan >90 µg/m³. Ini <b>bukan AQI resmi</b>, bukan gambaran langit nyata, dan tampilan bersifat konseptual.</div>", unsafe_allow_html=True)

            section_head("03", "Perbandingan dengan Booking", "Dua rangkaian data harian untuk eksplorasi deskriptif, bukan sebab-akibat.")
            st.caption("Perbandingan dua data berdasarkan tanggal yang sama, bukan pembuktian sebab-akibat.")
            booking = tren_booking(awal, akhir, MODE)
            gabung = pd.merge(booking[["tanggal", "booking_tidak_selesai"]], udara[["tanggal", "pm25"]], on="tanggal", how="inner").dropna() if not booking.empty else pd.DataFrame()
            if gabung.empty:
                st.info("Tidak ada tanggal yang memiliki kedua data sekaligus.")
            else:
                x1, x2 = st.columns(2, gap="medium")
                with x1:
                    panel_head("car", "Booking Tidak Selesai", "Jumlah booking tidak selesai per hari.")
                    f1 = px.line(gabung, x="tanggal", y="booking_tidak_selesai", labels={"tanggal": "Tanggal", "booking_tidak_selesai": "Booking Tidak Selesai"}, color_discrete_sequence=["#C8554F"])
                    plot_style(f1, 360, False)
                    st.plotly_chart(f1, use_container_width=True)
                with x2:
                    panel_head("cloud", "Rata-rata PM2.5", "Konsentrasi PM2.5 harian dari stasiun ITO." if MODE in ("postgresql", "snapshot") else "Data tidak tersedia.")
                    f2 = px.line(gabung, x="tanggal", y="pm25", labels={"tanggal": "Tanggal", "pm25": "PM2.5 (µg/m³)"}, color_discrete_sequence=["#39865B"])
                    plot_style(f2, 360, False)
                    st.plotly_chart(f2, use_container_width=True)
                st.markdown("<div class='pill-note'>Dua grafik memakai skala berbeda. Kemiripan pola tidak menunjukkan polusi menyebabkan booking gagal. Dataset booking merupakan sampel dan pemantauan udara hanya dari satu stasiun.</div>", unsafe_allow_html=True)

            with st.expander("Lihat dan unduh data perbandingan"):
                if not gabung.empty:
                    st.dataframe(gabung, use_container_width=True, hide_index=True)
                    st.download_button("Unduh perbandingan (CSV)", gabung.to_csv(index=False).encode("utf-8-sig"), file_name="perbandingan_booking_pm25.csv", mime="text/csv")
                else:
                    st.info("Tidak ada data yang dapat diunduh untuk periode ini.")
            with st.expander("Lihat data kualitas udara harian"):
                st.dataframe(semua, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error("Data kualitas udara belum dapat dimuat. Periksa sumber data.")
        with st.expander("Jenis kesalahan"):
            st.code(type(e).__name__)

# ---------------- PAGE: METHOD ----------------
elif halaman == "Tentang Data & Metodologi":
    render_hero(
        "TRANSPARANSI DATA · METODOLOGI",
        "Dari Data ke Insight",
        "Kenali sumber data, proses ETL, struktur warehouse, dan batasan analisis studi kasus Delhi NCR 2024.",
        "hero_method.webp",
    )

    if MODE == "snapshot":
        st.markdown(
            """<div class="ux-preview-notice" role="note">
              <span class="ux-preview-notice-label">SUMBER DATA / SNAPSHOT DATA WAREHOUSE</span>
              <p>Versi online menampilkan hasil ekspor agregat PostgreSQL untuk tahun 2024:
              10.000 booking dan seri PM2.5 CPCB ITO Delhi (364 hari valid).
              Data tetap historis, tanpa pembaruan real-time.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    st.markdown("""<section class="ux-method-identity">
      <div><span class="ux-section-index">IDENTITAS / LARAS</span>
        <h2>Layanan Analitik<br><em>Reservasi dan Atmosfer.</em></h2></div>
      <div><p><strong>LARAS</strong> — Studi Delhi NCR 2024, menggabungkan perspektif
      booking perjalanan dan konsentrasi PM2.5 pada dua sumber historis.</p>
      <span class="ux-method-foot">ANALISIS DESKRIPTIF · BUKAN REAL-TIME</span></div>
    </section>""", unsafe_allow_html=True)

    section_head("01", "Sumber Data", "Dua sumber historis yang membentuk analisis LARAS.")
    m1, m2 = st.columns(2, gap="medium")
    with m1:
        source_card(
            "Booking Perjalanan",
            "Sampel publik 10.000 booking tahun 2024, mencakup status booking, jenis kendaraan, dan alasan booking tidak selesai.",
            "perjalanan_terkonfirmasi_di_india_gate.webp", "car",
            "Sampel untuk studi kasus, bukan seluruh operasional Uber.",
        )
    with m2:
        source_card(
            "Kualitas Udara CPCB",
            "Pengukuran PM2.5 dan PM10 dari stasiun ITO Delhi, diolah menjadi ringkasan konsentrasi harian.",
            "pemantauan_kualitas_udara_delhi_ncr.webp", "cloud",
            "Satu stasiun tidak mewakili seluruh wilayah Delhi NCR.",
        )

    section_head("02", "Alur Pengolahan Data", "Dari sumber historis hingga menjadi metrik dan visualisasi.")
    st.markdown(f"""<div class='ux-journey'>
       <div class='ux-journey-hd'><h3>Dari data menjadi insight.</h3><span>PIPELINE / 04 TAHAP</span></div>
       <div class='ux-journey-grid'>
         <div class='ux-journey-step'><span class='ux-journey-index'>01 / INPUT</span><div class='ux-journey-symbol'>{ikon_svg('database',31)}</div><h4>Data Mentah</h4><p>Booking perjalanan dan pengukuran CPCB tahun 2024</p></div>
         <div class='ux-journey-step'><span class='ux-journey-index'>02 / PROCESS</span><div class='ux-journey-symbol'>{ikon_svg('check',31)}</div><h4>ETL</h4><p>Ekstraksi, pemeriksaan, pembersihan, dan transformasi data</p></div>
         <div class='ux-journey-step'><span class='ux-journey-index'>03 / STORE</span><div class='ux-journey-symbol'>{ikon_svg('database',31)}</div><h4>Data Warehouse</h4><p>PostgreSQL dengan pemodelan Galaxy Schema</p></div>
         <div class='ux-journey-step'><span class='ux-journey-index'>04 / EXPLORE</span><div class='ux-journey-symbol'>{ikon_svg('chart',31)}</div><h4>Dashboard BI</h4><p>KPI, tren, perbandingan, dan eksplorasi visual Streamlit</p></div>
       </div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="method-process-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)

    process_l, process_r = st.columns([1, 1.12], gap="medium", vertical_alignment="center")
    with process_l:
        st.markdown("""<div class='method-intro'>
         <span class='method-section-label'>PROSES YANG DAPAT DITELUSURI</span>
         <h3>Data yang terstruktur, analisis yang transparan.</h3>
         <p>Dashboard membaca tabel fakta dan dimensi yang sudah diolah.
         Pengguna dapat menelusuri angka pada KPI melalui grafik dan tabel pendukung.</p>
         <p style='font-size:.82rem;color:#667B6A'>Data historis 2024 · Bukan layanan pemantauan langsung.</p>
         </div>""", unsafe_allow_html=True)
    with process_r:
        st.markdown("""<div class='ux-process-screen'><div class='ux-screenbar'><span></span><span></span><span></span><b>WAREHOUSE / MODEL</b></div>
          <div class='ux-process-cols'>
            <div class='ux-process-tile'><span class='ux-process-no'>SOURCE</span><b>02</b><span>Sumber data</span></div>
            <div class='ux-process-tile'><span class='ux-process-no'>DIMENSIONS</span><b>09</b><span>Tabel dimensi</span></div>
            <div class='ux-process-tile'><span class='ux-process-no'>FACTS</span><b>04</b><span>Tabel fakta</span></div>
          </div><div class='ux-process-rail'><i></i></div>
          <span class='ux-process-caption'>Dari sumber historis ke analisis yang dapat ditelusuri</span>
         </div>""", unsafe_allow_html=True)

    section_head("03", "Struktur & Batasan Analisis", "Cakupan dan batasan yang perlu diketahui saat membaca hasil.")
    # Satu grid HTML memastikan kedua card memiliki tinggi dan padding identik.
    st.markdown("""<section class='ux-method-grid' aria-label='Struktur dan batasan analisis'>
      <article class='ux-method-card ux-method-card-structure'>
        <div class='ux-method-card-top'>
          <h3>Struktur Data Warehouse</h3>
          <p>Model Galaxy Schema memisahkan pengukuran utama ke tabel fakta dan konteks analisis ke tabel dimensi.</p>
        </div>
        <div class='ux-method-stats' aria-label='Jumlah tabel data warehouse'>
          <div class='ux-method-stat'><strong>9</strong><span>Tabel dimensi</span></div>
          <div class='ux-method-stat'><strong>4</strong><span>Tabel fakta</span></div>
        </div>
        <p class='ux-method-card-footer'>Total <strong>13 tabel analitis</strong> yang saling terhubung.</p>
      </article>
      <article class='ux-method-card ux-method-card-limits'>
        <h3>Batasan Interpretasi</h3>
        <ol class='ux-method-limit-list'>
          <li><span class='ux-limit-no'>1</span><span>Data booking adalah <strong>sampel 10.000 booking</strong>, bukan total transaksi layanan.</span></li>
          <li><span class='ux-limit-no'>2</span><span>PM2.5 berasal dari <strong>satu stasiun pengamatan</strong>, yakni ITO Delhi.</span></li>
          <li><span class='ux-limit-no'>3</span><span>Perbandingan hanya <strong>deskriptif</strong>; tidak membuktikan polusi menyebabkan booking gagal.</span></li>
          <li><span class='ux-limit-no'>4</span><span>Ilustrasi kondisi udara adalah simbol visual, bukan klasifikasi AQI resmi.</span></li>
        </ol>
      </article>
    </section>""", unsafe_allow_html=True)

    st.markdown('<div class="ux-method-card-gap" aria-hidden="true">&nbsp;</div>', unsafe_allow_html=True)

    with st.expander("Lihat daftar tabel warehouse"):
        st.markdown("**Fakta:** `fact_perjalanan_selesai`, `fact_pembatalan`, `fact_air_quality`, `fact_ringkasan_harian`.")
        st.markdown("**Dimensi:** `dim_date`, `dim_datetime_15min`, `dim_customer`, `dim_vehicle_type`, `dim_location`, `dim_booking_status`, `dim_payment_method`, `dim_reason`, `dim_station`.")

    # CTA bebas frame/border: area ini memisahkan diri lewat whitespace, bukan garis hitam.
    st.markdown('<div class="ux-method-cta-gap" aria-hidden="true">&nbsp;</div>', unsafe_allow_html=True)
    st.markdown("<div class='method-cta'><span class='eyebrow'>LANJUTKAN EKSPLORASI</span><h3>Mulai eksplorasi data</h3><p>Pilih topik dan lanjutkan membaca temuan berdasarkan data historis.</p></div>", unsafe_allow_html=True)
    link1, link2 = st.columns(2, gap="medium")
    with link1:
        st.button("Jelajahi Overview Booking", type="primary", use_container_width=True, on_click=pindah_halaman, args=("Overview Booking",))
    with link2:
        st.button("Jelajahi Kualitas Udara", use_container_width=True, on_click=pindah_halaman, args=("Analisis Kualitas Udara",))

st.divider()
st.caption("LARAS · Analitik Booking & Kualitas Udara · Studi kasus akademik independen, Delhi NCR 2024 · Bukan layanan resmi Uber · Perbandingan bersifat deskriptif.")
