import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "output_model_1"

FEATURES = ["avg_speed_kmph", "density_veh_per_km", "avg_wait_time_s",
            "occupancy_pct", "flow_veh_per_hr", "queue_length_veh"]
FLABEL = {
    "avg_speed_kmph": ("Kecepatan rata-rata", "km/jam"),
    "density_veh_per_km": ("Kepadatan", "kendaraan/km"),
    "avg_wait_time_s": ("Waktu tunggu rata-rata", "detik"),
    "occupancy_pct": ("Okupansi jalan", "%"),
    "flow_veh_per_hr": ("Arus kendaraan", "kendaraan/jam"),
    "queue_length_veh": ("Panjang antrean", "kendaraan"),
}
CLASSES = ["Free-flow", "Moderate", "Heavy", "Gridlock"]
ID_NAME = {"Free-flow": "Lancar", "Moderate": "Sedang", "Heavy": "Padat", "Gridlock": "Macet total"}
COLORS = {"Free-flow": "#3E7C59", "Moderate": "#C9A227", "Heavy": "#C8702A", "Gridlock": "#A63A3A"}
INK, PAPER, ACCENT = "#16202E", "#F5F3EE", "#D9A441"

st.set_page_config(page_title="Klasifikasi Tingkat Kemacetan", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@500;600;700&display=swap');
html, body, .stApp, [class*="css"] {{ font-family:'Inter',sans-serif; }}
.stApp {{ background:{PAPER}; color:{INK}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display:none; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:2rem; max-width:1240px; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background:{INK}; width:320px !important; }}
section[data-testid="stSidebar"] * {{ color:#D5DCE4; }}
.brand {{ padding:.6rem .4rem 1.4rem .4rem; border-bottom:1px solid rgba(255,255,255,.12); margin-bottom:1.2rem; }}
.brand b {{ font-family:'Source Serif 4',serif; font-size:1.45rem; color:#fff !important; line-height:1.2; display:block; }}
.brand span {{ font-size:.85rem; color:#8EA0B3 !important; }}
.menu-cap {{ font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; color:#8EA0B3 !important; margin:0 0 .5rem .4rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap:.3rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    width:100%; padding:.95rem 1.1rem; border-radius:4px; cursor:pointer; margin:0;
    border-left:4px solid transparent; transition:background .15s; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size:1.1rem; font-weight:500; margin:0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background:rgba(255,255,255,.07); }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background:rgba(255,255,255,.12); border-left-color:{ACCENT}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{ color:#fff; font-weight:600; }}
.side-foot {{ margin-top:2rem; padding:.9rem .4rem 0 .4rem; border-top:1px solid rgba(255,255,255,.12); font-size:.8rem; line-height:1.6; color:#8EA0B3 !important; }}

/* konten */
.ph {{ border-bottom:1px solid #D8D3C8; margin-bottom:1.6rem; padding-bottom:1rem; }}
.ph h1 {{ font-family:'Source Serif 4',serif; font-size:2.2rem; font-weight:600; margin:0; letter-spacing:-.01em; }}
.ph p {{ margin:.35rem 0 0 0; color:#55616E; font-size:1.02rem; max-width:820px; }}
h3, h4 {{ font-family:'Source Serif 4',serif !important; font-weight:600 !important; }}
.kpis {{ display:flex; border-top:2px solid {INK}; border-bottom:1px solid #D8D3C8; margin-bottom:1.8rem; background:#FBFAF7; }}
.k {{ flex:1; padding:1rem 1.2rem; border-right:1px solid #E4DFD5; }}
.k:last-child {{ border-right:none; }}
.k span {{ display:block; font-size:.76rem; letter-spacing:.08em; text-transform:uppercase; color:#68737F; }}
.k b {{ display:block; font-family:'Source Serif 4',serif; font-size:2rem; font-weight:600; margin:.1rem 0; }}
.k i {{ font-style:normal; font-size:.8rem; color:#7A8490; }}
.note {{ background:#FBFAF7; border-left:4px solid {ACCENT}; padding:.9rem 1.1rem; margin:.5rem 0 1.2rem 0; font-size:.94rem; line-height:1.6; }}
.find {{ border-top:1px solid #D8D3C8; padding:.85rem 0; font-size:.97rem; line-height:1.6; }}
.find b {{ font-family:'Source Serif 4',serif; font-size:1.05rem; }}
.result {{ padding:1.4rem 1.6rem; color:#fff; border-radius:4px; }}
.result small {{ letter-spacing:.1em; text-transform:uppercase; opacity:.85; font-size:.74rem; }}
.result h2 {{ color:#fff; font-family:'Source Serif 4',serif; font-size:2.2rem; margin:.2rem 0; }}
.stButton > button {{ border-radius:4px; font-weight:500; }}
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────── PEMUAT DATA ─────────────────────────
@st.cache_data
def csv(rel, **kw):
    p = DATA / rel
    try:
        return pd.read_csv(p, **kw) if p.exists() else None
    except Exception:
        return None


@st.cache_data
def load_preds():
    p = DATA / "predictions_all.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    for c in d.select_dtypes("float64").columns:
        d[c] = d[c].astype("float32")
    return d


@st.cache_data
def load_meta():
    p = DATA / "model_metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_resource
def load_model():
    p = DATA / "rf_traffic_model.joblib"
    return joblib.load(p) if p.exists() else None


META = load_meta()


def pct(v, d=2):
    return "—" if v is None else f"{v * 100:.{d}f}%".replace(".", ",")


def num(v):
    return f"{int(v):,}".replace(",", ".")


def head(title, sub):
    st.markdown(f'<div class="ph"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def kpis(items):
    html = "".join(f'<div class="k"><span>{a}</span><b>{b}</b><i>{c}</i></div>' for a, b, c in items)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13, color=INK), title=dict(font=dict(size=15)),
        legend=dict(orientation="h", y=-0.18, title=None),
    )
    fig.update_xaxes(gridcolor="#E4DFD5", zeroline=False, linecolor="#C9C3B6")
    fig.update_yaxes(gridcolor="#E4DFD5", zeroline=False, linecolor="#C9C3B6")
    return fig


def show(fig, h=380):
    st.plotly_chart(style(fig, h), width="stretch", config={"displayModeBar": False})


def missing(name):
    st.info(f"Berkas {name} tidak ditemukan di folder output_model_1.")


# ───────────────────────── HALAMAN ─────────────────────────
def page_ringkasan():
    head("Ringkasan Model", "Random Forest untuk mengklasifikasikan empat tingkat kemacetan dari enam indikator lalu lintas VANET.")
    mt = META.get("metrics_test", {})
    kpis([
        ("Accuracy", pct(mt.get("accuracy")), "data uji 20%"),
        ("Macro F1", pct(mt.get("f1_macro")), "rata-rata 4 kelas"),
        ("MCC", f"{mt['mcc']:.4f}".replace(".", ",") if "mcc" in mt else "—", "korelasi prediksi–aktual"),
        ("Kappa berbobot", f"{mt['cohen_kappa_quadratic']:.4f}".replace(".", ",") if mt else "—", "salah jauh dihukum lebih berat"),
        ("ROC-AUC", f"{mt['roc_auc_ovr_macro']:.4f}".replace(".", ",") if mt else "—", "one-vs-rest, macro"),
    ])
    a, b = st.columns([1.25, 1], gap="large")
    with a:
        st.subheader("Temuan utama")
        st.markdown(
            """
<div class="find"><b>Skor tinggi dan stabil.</b><br>Akurasi data uji 99,03%. Saat diuji pada ruas jalan yang belum pernah dilihat dan pada blok waktu baru, hasilnya tetap sekitar 99%.</div>
<div class="find"><b>Satu fitur hampir cukup sendirian.</b><br>Tiap fitur, bila dipakai sendiri, sudah mencapai 98,95–99,03%. Label kemungkinan dibentuk dari aturan atas variabel-variabel ini, jadi model terutama mempelajari ulang aturan pelabelan.</div>
<div class="find"><b>Kesalahan selalu bertetangga.</b><br>Dari 39.143 data uji, 379 salah, dan semuanya hanya selisih satu tingkat (misalnya Moderate dengan Heavy). Tidak ada kesalahan yang loncat jauh.</div>
<div class="find"><b>Data tersusun menurut waktu.</b><br>Proporsi kelas berubah drastis antar tanggal, ciri data simulasi. Grafik per jam tidak boleh dibaca sebagai pola jam sibuk.</div>
""",
            unsafe_allow_html=True,
        )
    with b:
        st.subheader("Konfigurasi")
        bp, sp, env = META.get("best_params", {}), META.get("split", {}), META.get("environment", {})
        rows = [
            ("Algoritma", "Random Forest dalam Pipeline"),
            ("Praproses", "Imputasi median → batas fisik → StandardScaler"),
            ("Data latih / uji", f"{num(sp.get('train', 0))} / {num(sp.get('test', 0))}" if sp else "—"),
            ("Jumlah pohon", bp.get("n_estimators", "—")),
            ("Kedalaman maksimum", bp.get("max_depth", "—")),
            ("Min. sampel per daun", bp.get("min_samples_leaf", "—")),
            ("max_features", bp.get("max_features", "—")),
            ("scikit-learn", env.get("scikit_learn", "—")),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Komponen", "Nilai"]).astype(str), width="stretch", hide_index=True)
        ex = META.get("excluded_columns", {})
        if ex:
            note("<b>Kolom tidak dipakai sebagai fitur:</b> timestamp (label sangat terkait waktu pengambilan data) "
                 "dan road_segment_id (500 nilai berbeda, berisiko dihafal).")


def page_eksplorasi():
    head("Eksplorasi Data", "Gambaran dataset: sebaran kelas, profil tiap kelas, hubungan antarfitur, dan kualitas data.")
    cd = csv("tables/class_distribution.csv")
    prof = csv("tables/class_feature_profile.csv", index_col=0)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if cd is not None:
            fig = px.bar(cd, x="label", y="count", color="label", color_discrete_map=COLORS, text="percent",
                         category_orders={"label": CLASSES}, title="Distribusi kelas")
            fig.update_traces(texttemplate="%{text}%", textposition="outside")
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title="Jumlah data")
            show(fig, 380)
        else:
            missing("tables/class_distribution.csv")
    with c2:
        if prof is not None:
            z = (prof - prof.mean()) / prof.std()
            names = [FLABEL.get(c, (c,))[0] for c in prof.columns]
            fig = go.Figure(go.Heatmap(z=z.values, x=names, y=list(prof.index), text=prof.round(1).values,
                                       texttemplate="%{text}", colorscale=[[0, "#F5F3EE"], [1, INK]], showscale=False))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Rata-rata fitur per kelas")
            show(fig, 380)

    st.subheader("Sebaran fitur per kelas")
    pr = load_preds()
    if pr is not None:
        f = st.selectbox("Pilih fitur", FEATURES, format_func=lambda k: f"{FLABEL[k][0]} ({FLABEL[k][1]})")
        s = pr.sample(min(30000, len(pr)), random_state=1)
        fig = px.box(s, x="actual_label", y=f, color="actual_label", color_discrete_map=COLORS,
                     category_orders={"actual_label": CLASSES}, points=False)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title=None)
        show(fig, 360)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        corr = csv("tables/correlation_matrix.csv", index_col=0)
        if corr is not None:
            corr = corr.loc[FEATURES, FEATURES]
            nm = [FLABEL[k][0] for k in corr.columns]
            fig = go.Figure(go.Heatmap(z=corr.values, x=nm, y=nm, zmin=-1, zmax=1, colorscale="RdBu_r",
                                       text=corr.round(2).values, texttemplate="%{text}"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Korelasi antarfitur")
            show(fig, 430)
    with c4:
        bd = csv("tables/class_share_by_date.csv", index_col=0)
        if bd is not None:
            d = bd.reset_index().melt(bd.index.name or "timestamp", var_name="Kelas", value_name="Persen")
            fig = px.bar(d, x=d.columns[0], y="Persen", color="Kelas", color_discrete_map=COLORS,
                         category_orders={"Kelas": CLASSES}, title="Proporsi kelas per tanggal (%)")
            fig.update_xaxes(title=None, type="category")
            show(fig, 430)
    note("Hampir semua data 28 September adalah Free-flow dan hampir semua data 30 September adalah Gridlock. "
         "Kelas ditentukan oleh tanggal pengambilan data, bukan pola harian lalu lintas.")

    with st.expander("Kualitas data dan praproses"):
        q = csv("tables/preprocessing_data_quality_summary.csv", index_col=0)
        v = csv("tables/preprocessing_physical_bound_violations.csv", index_col=0)
        o = csv("tables/preprocessing_outliers_iqr.csv")
        for t, d in [("Ringkasan", q), ("Pelanggaran batas fisik (di-clip)", v), ("Outlier aturan IQR (tidak dibuang)", o)]:
            if d is not None:
                st.markdown(f"**{t}**")
                st.dataframe(d, width="stretch")


def page_evaluasi():
    head("Evaluasi Model", "Kinerja pada data uji 20% yang tidak dipakai saat pelatihan.")
    mt = csv("tables/metrics_train_vs_test.csv", index_col=0)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if mt is not None:
            d = mt[["train", "test"]].drop(index="log_loss", errors="ignore").rename_axis("Metrik").reset_index()
            d = d.melt("Metrik", var_name="Data", value_name="Skor")
            fig = px.bar(d, x="Metrik", y="Skor", color="Data", barmode="group", title="Training vs testing",
                         color_discrete_sequence=[INK, ACCENT])
            fig.update_yaxes(range=[0.97, 1.002], title=None)
            fig.update_xaxes(title=None, tickangle=-35)
            show(fig, 400)
    with c2:
        mode = st.radio("Confusion matrix", ["Jumlah data", "Proporsi per kelas aktual"], horizontal=True)
        cm = csv("tables/confusion_matrix_test.csv" if mode == "Jumlah data" else "tables/confusion_matrix_test_normalized.csv",
                 index_col=0)
        if cm is not None:
            cm.index = [i.replace("true_", "") for i in cm.index]
            cm.columns = [c.replace("pred_", "") for c in cm.columns]
            txt = cm.round(0).astype(int).astype(str) if mode == "Jumlah data" else (cm * 100).round(2).astype(str) + "%"
            fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index), text=txt.values,
                                       texttemplate="%{text}", colorscale=[[0, "#F5F3EE"], [1, INK]], showscale=False))
            fig.update_yaxes(autorange="reversed", title="Aktual")
            fig.update_xaxes(title="Prediksi")
            show(fig, 350)
    if mt is not None:
        st.dataframe(mt.style.format("{:.4f}"), width="stretch")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        roc = csv("tables/roc_curve_points.csv")
        if roc is not None:
            fig = px.line(roc, x="fpr", y="tpr", color="class", color_discrete_map=COLORS, title="Kurva ROC (one-vs-rest)")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#9AA3AD"))
            fig.update_xaxes(title="False positive rate")
            fig.update_yaxes(title="True positive rate")
            show(fig, 380)
    with c4:
        rep = csv("tables/classification_report_test.csv", index_col=0)
        if rep is not None:
            r = rep.loc[[c for c in CLASSES if c in rep.index], ["precision", "recall", "f1-score"]]
            d = r.rename_axis("Kelas").reset_index().melt("Kelas", var_name="Metrik", value_name="Skor")
            fig = px.bar(d, x="Kelas", y="Skor", color="Metrik", barmode="group", title="Skor per kelas",
                         color_discrete_sequence=[INK, ACCENT, "#7C8A99"])
            fig.update_yaxes(range=[0.98, 0.9975], title=None)
            fig.update_xaxes(title=None)
            show(fig, 380)
    if rep is not None:
        st.dataframe(rep.style.format("{:.4f}"), width="stretch")

    err = csv("tables/ordinal_error_distribution.csv")
    if err is not None:
        ok = int(err.loc[err.selisih_tingkat == 0, "jumlah"].sum())
        e1 = int(err.loc[err.selisih_tingkat == 1, "jumlah"].sum())
        e2 = int(err.loc[err.selisih_tingkat >= 2, "jumlah"].sum())
        st.subheader("Seberapa jauh kesalahan prediksi")
        kpis([("Tepat", num(ok), "selisih 0 tingkat"), ("Meleset 1 tingkat", num(e1), "kelas bertetangga"),
              ("Meleset 2 tingkat atau lebih", num(e2), "kesalahan jauh")])


def page_ketahanan():
    head("Uji Ketahanan", "Pemeriksaan apakah akurasi tinggi berarti model benar-benar belajar, bukan menghafal atau memanfaatkan jalan pintas.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        bl = csv("tables/baseline_metrics.csv")
        if bl is not None:
            fig = px.bar(bl, x="model", y="accuracy", text_auto=".4f", title="Pembanding sederhana (akurasi)",
                         color_discrete_sequence=[INK])
            fig.update_xaxes(title=None)
            fig.update_yaxes(range=[0, 1.05], title=None)
            show(fig, 350)
    with c2:
        sf = csv("tables/single_feature_accuracy.csv")
        if sf is not None:
            sf["Fitur"] = sf["feature"].map(lambda k: FLABEL.get(k, (k,))[0])
            fig = px.bar(sf.sort_values("single_feature_accuracy"), x="single_feature_accuracy", y="Fitur", orientation="h",
                         text_auto=".4f", title="Akurasi memakai satu fitur saja", color_discrete_sequence=[ACCENT])
            fig.update_xaxes(range=[0.98, 0.9925], title=None)
            fig.update_yaxes(title=None)
            show(fig, 350)
    note("Regresi logistik sederhana sudah 99,03%, dan setiap fitur sendirian hampir sama baiknya. "
         "Kelas sangat mudah dipisahkan, sehingga Random Forest tidak memberi keunggulan berarti dibanding model sederhana.")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        rb = csv("tables/robustness_checks.csv")
        if rb is not None:
            fig = px.bar(rb, x="fold", y="accuracy", color="uji", barmode="group", text_auto=".4f",
                         title="Ruas jalan baru dan blok waktu baru", color_discrete_sequence=[INK, ACCENT])
            fig.update_yaxes(range=[0.985, 0.9925], title=None)
            fig.update_xaxes(title="Lipatan (fold)", type="category")
            show(fig, 380)
    with c4:
        ab = csv("tables/ablation_features.csv")
        if ab is not None:
            fig = px.bar(ab, x="macro_f1", y="skenario", orientation="h", text_auto=".4f",
                         title="Membuang satu fitur (macro F1)", color_discrete_sequence=[INK])
            fig.update_xaxes(range=[0.98, 0.9925], title=None)
            fig.update_yaxes(autorange="reversed", title=None)
            show(fig, 380)
    note("Membuang satu fitur tidak mengubah skor. Keenam fitur redundan (korelasi 0,92–0,99), jadi nilai importance "
         "yang rendah tidak berarti fitur tersebut tidak berguna, dan tidak bisa ditafsirkan sebagai penyebab kemacetan.")

    c5, c6 = st.columns(2, gap="large")
    with c5:
        lc = csv("tables/learning_curve.csv")
        if lc is not None:
            fig = go.Figure()
            fig.add_scatter(x=lc.train_size, y=lc.train_f1_macro, name="Training", mode="lines+markers", line=dict(color=INK))
            fig.add_scatter(x=lc.train_size, y=lc.val_f1_macro, name="Validasi", mode="lines+markers", line=dict(color=ACCENT))
            fig.update_layout(title="Learning curve (macro F1)")
            fig.update_xaxes(title="Jumlah data latih")
            fig.update_yaxes(range=[0.985, 0.992], title=None)
            show(fig, 360)
    with c6:
        pt = csv("tables/pure_temporal_split_class_distribution.csv", index_col=0)
        if pt is not None:
            d = pt.rename_axis("Kelas").reset_index().melt("Kelas", var_name="Periode", value_name="Jumlah")
            fig = px.bar(d, x="Periode", y="Jumlah", color="Kelas", color_discrete_map=COLORS,
                         category_orders={"Kelas": CLASSES}, title="Split waktu murni: isi tiap periode")
            fig.update_xaxes(title=None)
            show(fig, 360)
    note("Jika data dibagi murni menurut waktu, periode uji hampir semuanya Gridlock sedangkan periode latih nyaris tidak memilikinya. "
         "Uji itu tidak informatif, sehingga dipakai blocked time CV. Model belum terbukti mampu memprediksi kondisi lalu lintas dari situasi yang benar-benar baru.")


def page_ruas():
    head("Analisis Ruas Jalan", "Ringkasan per ruas jalan berdasarkan prediksi model pada seluruh data.")
    seg = csv("dashboard_segment_summary.csv")
    sa = csv("dashboard_segment_accuracy_test.csv")
    if seg is None:
        return missing("dashboard_segment_summary.csv")
    kpis([("Ruas jalan", num(len(seg)), "ID unik"),
          ("Rata-rata observasi", num(seg.n_obs.mean()), "per ruas"),
          ("Keparahan rata-rata", f"{seg.mean_severity.mean():.2f}".replace(".", ","), "skala 0 (lancar) – 3 (macet total)")])
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = px.histogram(seg, x="mean_severity", nbins=30, title="Sebaran keparahan rata-rata antar ruas",
                           color_discrete_sequence=[INK])
        fig.update_xaxes(title="Keparahan rata-rata")
        fig.update_yaxes(title="Jumlah ruas")
        show(fig, 370)
    with c2:
        fig = px.scatter(seg, x="mean_speed", y="mean_density", color="mean_severity", title="Kecepatan dan kepadatan per ruas",
                         color_continuous_scale=[COLORS["Free-flow"], COLORS["Moderate"], COLORS["Heavy"], COLORS["Gridlock"]],
                         labels={"mean_speed": "Kecepatan rata-rata (km/jam)", "mean_density": "Kepadatan rata-rata", "mean_severity": "Keparahan"},
                         hover_name="road_segment_id")
        show(fig, 370)

    st.subheader("Daftar ruas")
    q = st.text_input("Cari ID ruas (contoh: S090)")
    v = seg[seg.road_segment_id.str.contains(q.strip(), case=False)] if q.strip() else seg
    st.dataframe(v.sort_values("mean_severity", ascending=False), width="stretch", hide_index=True, height=340)

    if sa is not None:
        c3, c4 = st.columns([1, 1], gap="large")
        with c3:
            fig = px.histogram(sa, x="accuracy_test", nbins=25, title="Akurasi data uji per ruas", color_discrete_sequence=[ACCENT])
            fig.update_xaxes(title="Akurasi")
            fig.update_yaxes(title="Jumlah ruas")
            show(fig, 340)
        with c4:
            st.markdown("**Ruas dengan akurasi terendah**")
            st.dataframe(sa.sort_values("accuracy_test").head(10), width="stretch", hide_index=True)

    st.subheader("Komposisi waktu")
    hr, ts = csv("dashboard_hourly_counts.csv"), csv("dashboard_timeseries.csv")
    c5, c6 = st.columns(2, gap="large")
    with c5:
        if hr is not None:
            d = hr.melt("hour", var_name="Kelas", value_name="Jumlah")
            fig = px.bar(d, x="hour", y="Jumlah", color="Kelas", color_discrete_map=COLORS, category_orders={"Kelas": CLASSES},
                         title="Prediksi per jam")
            fig.update_xaxes(title="Jam")
            show(fig, 350)
    with c6:
        if ts is not None:
            ts["waktu"] = pd.to_datetime(ts["date"]) + pd.to_timedelta(ts["hour"], unit="h")
            d = ts.melt("waktu", value_vars=[c for c in CLASSES if c in ts.columns], var_name="Kelas", value_name="Jumlah")
            fig = px.area(d, x="waktu", y="Jumlah", color="Kelas", color_discrete_map=COLORS, category_orders={"Kelas": CLASSES},
                          title="Prediksi sepanjang periode data")
            fig.update_xaxes(title=None)
            show(fig, 350)
    note("Grafik waktu mengikuti cara data tersusun, bukan perilaku lalu lintas harian. Jangan ditafsirkan sebagai jam sibuk.")


def page_prediksi():
    head("Penelusuran Prediksi", "Telusuri hasil prediksi model untuk setiap baris data, lengkap dengan tingkat keyakinannya.")
    pr = load_preds()
    if pr is None:
        return missing("predictions_all.csv")
    c = st.columns(4)
    sp = c[0].selectbox("Bagian data", ["test", "train", "semua"])
    fa = c[1].multiselect("Kelas aktual", CLASSES)
    fp = c[2].multiselect("Kelas prediksi", CLASSES)
    fs = c[3].selectbox("Status", ["Semua", "Benar", "Salah"])
    c = st.columns([1, 2])
    seg = c[0].text_input("ID ruas jalan")
    conf = c[1].slider("Keyakinan model (%)", 0, 100, (0, 100))
    v = pr
    if sp != "semua": v = v[v.split == sp]
    if fa: v = v[v.actual_label.isin(fa)]
    if fp: v = v[v.predicted_label.isin(fp)]
    if fs != "Semua": v = v[v.correct == (1 if fs == "Benar" else 0)]
    if seg.strip(): v = v[v.road_segment_id.str.contains(seg.strip(), case=False)]
    v = v[(v.confidence * 100 >= conf[0]) & (v.confidence * 100 <= conf[1])]
    n_wrong = int((v.correct == 0).sum())
    kpis([("Baris terpilih", num(len(v)), ""), ("Prediksi salah", num(n_wrong), pct(n_wrong / len(v)) if len(v) else "—"),
          ("Keyakinan rata-rata", pct(v.confidence.mean()) if len(v) else "—", "")])
    if len(v):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            vv = v.sample(min(20000, len(v)), random_state=1).assign(Status=lambda d: d.correct.map({1: "Benar", 0: "Salah"}))
            fig = px.histogram(vv, x="confidence", color="Status", nbins=30, barmode="overlay", opacity=.75,
                               color_discrete_map={"Benar": INK, "Salah": COLORS["Gridlock"]}, title="Sebaran keyakinan model")
            fig.update_xaxes(title="Keyakinan")
            show(fig, 330)
        with c2:
            w = v[v.correct == 0]
            if len(w):
                pairs = (w.actual_label + " → " + w.predicted_label).value_counts().rename_axis("Pola").reset_index(name="Jumlah")
                fig = px.bar(pairs.sort_values("Jumlah"), x="Jumlah", y="Pola", orientation="h", title="Pola kesalahan",
                             color_discrete_sequence=[COLORS["Gridlock"]])
                fig.update_yaxes(title=None)
                show(fig, 330)
            else:
                st.info("Tidak ada prediksi salah pada filter ini.")
    cols = ["timestamp", "road_segment_id", "actual_label", "predicted_label", "confidence", "split"] + FEATURES
    st.dataframe(v[cols].head(1500), width="stretch", hide_index=True, height=360)
    st.download_button("Unduh hasil filter (CSV)", v[cols].to_csv(index=False).encode(), "hasil_filter.csv", "text/csv")


def page_uji():
    head("Uji Coba Model", "Masukkan data kondisi ruas jalan sendiri, tekan Klasifikasi, lalu lihat tingkat kemacetan yang diprediksi model.")
    model = load_model()
    if model is None:
        return missing("rf_traffic_model.joblib")
    prof = csv("tables/class_feature_profile.csv", index_col=0)
    desc = csv("tables/eda_describe.csv", index_col=0)
    pr = load_preds()
    features = META.get("features", FEATURES)
    ub = {k: v for k, v in META.get("preprocessing", {}).get("upper_bounds", {}).items() if v is not None}

    def apply(vals, truth=None):
        for f, v in zip(features, vals):
            st.session_state[f"in_{f}"] = float(v)
        st.session_state["truth"] = truth

    def apply_class(k):
        apply([prof.loc[k, f] for f in features])

    def apply_random():
        r = pr[pr.split == "test"].sample(1).iloc[0]
        apply([r[f] for f in features], (tuple(round(float(r[f]), 2) for f in features), r["actual_label"]))

    st.markdown("**Isi cepat**")
    b = st.columns(5)
    if prof is not None:
        for col, k in zip(b[:4], CLASSES):
            col.button(f"Contoh {ID_NAME[k]}", on_click=apply_class, args=(k,), width="stretch")
    if pr is not None:
        b[4].button("Ambil dari data uji", on_click=apply_random, width="stretch")

    def clear():
        for f in features:
            st.session_state[f"in_{f}"] = None
        st.session_state["hasil"] = None
        st.session_state["truth"] = None

    form, out = st.columns([1.2, 1], gap="large")
    vals, outside = {}, []
    with form:
        st.markdown("**Data yang akan diklasifikasikan**")
        g = st.columns(2)
        for i, f in enumerate(features):
            nm, un = FLABEL[f]
            kw = dict(min_value=0.0, step=1.0, key=f"in_{f}", value=None, placeholder=f"Masukkan angka ({un})")
            hi = ub.get(f)
            if hi is not None:
                kw["max_value"] = float(hi)
            lo_d = hi_d = None
            if desc is not None and f in desc.index:
                lo_d, hi_d = max(0.0, float(desc.loc[f, "min"])), float(desc.loc[f, "max"])
                kw["help"] = f"Rentang data latih: {lo_d:,.2f} – {hi_d:,.2f}"
            vals[f] = g[i % 2].number_input(f"{nm} ({un})", **kw)
            if vals[f] is not None and lo_d is not None and not (lo_d <= vals[f] <= hi_d):
                outside.append(nm)
        bt = st.columns(2)
        go_btn = bt[0].button("Klasifikasi", type="primary", width="stretch")
        bt[1].button("Kosongkan isian", on_click=clear, width="stretch")

    cur = tuple(vals[f] for f in features)
    filled = all(v is not None for v in cur)
    with out:
        if go_btn:
            if filled:
                X = pd.DataFrame([vals])[features]
                st.session_state["hasil"] = {"cur": cur, "proba": model.predict_proba(X)[0], "outside": list(outside)}
            else:
                st.session_state["hasil"] = None
                st.warning("Lengkapi keenam isian terlebih dahulu.")
        h = st.session_state.get("hasil")
        if h and h["cur"] == cur:
            proba = h["proba"]
            classes = list(model.classes_)
            labels = META.get("label_order", CLASSES)
            if all(isinstance(c, (int, np.integer)) for c in classes):
                classes = [labels[int(c)] for c in classes]
            top = classes[int(proba.argmax())]
            st.markdown(
                f'<div class="result" style="background:{COLORS.get(top, INK)}"><small>Hasil klasifikasi</small>'
                f'<h2>{top} · {ID_NAME.get(top, "")}</h2><small>Keyakinan model {proba.max() * 100:.1f}%</small></div>',
                unsafe_allow_html=True)
            d = pd.DataFrame({"Kelas": classes, "Probabilitas": proba * 100})
            fig = px.bar(d, x="Probabilitas", y="Kelas", orientation="h", color="Kelas", color_discrete_map=COLORS,
                         category_orders={"Kelas": CLASSES}, text=d["Probabilitas"].map("{:.1f}%".format))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(range=[0, 108], title=None)
            fig.update_yaxes(autorange="reversed", title=None)
            show(fig, 250)
            truth = st.session_state.get("truth")
            if truth and truth[0] == tuple(round(v, 2) for v in cur):
                st.success(f"Label sebenarnya pada baris data uji ini: {truth[1]}")
            if h["outside"]:
                st.warning("Di luar rentang data latih: " + ", ".join(h["outside"]) + ". Interpretasikan dengan hati-hati.")
            note("Pipeline sama seperti saat pelatihan: nilai negatif dibatasi ke 0 dan okupansi maksimal 100%.")
        elif h:
            st.info("Isian sudah diubah. Tekan Klasifikasi lagi untuk memperbarui hasil.")
        elif not go_btn:
            st.markdown('<div class="note">Isi keenam data di sebelah kiri, lalu tekan <b>Klasifikasi</b>. '
                        'Hasil akan tampil di sini.</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Prediksi massal dari CSV")
    st.caption("Berkas harus memiliki kolom: " + ", ".join(features))
    up = st.file_uploader("Unggah CSV", type="csv", label_visibility="collapsed")
    if up:
        df = pd.read_csv(up)
        miss = [c for c in features if c not in df.columns]
        if miss:
            st.error("Kolom belum lengkap: " + ", ".join(miss))
        else:
            res = df.copy()
            p = model.predict_proba(df[features])
            res["prediksi_kelas"] = [classes[i] for i in p.argmax(axis=1)]
            res["keyakinan_pct"] = (p.max(axis=1) * 100).round(2)
            st.dataframe(res.head(500), width="stretch", hide_index=True)
            st.download_button("Unduh hasil prediksi", res.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")


# ───────────────────────── NAVIGASI ─────────────────────────
PAGES = {
    "Ringkasan": page_ringkasan,
    "Eksplorasi Data": page_eksplorasi,
    "Evaluasi Model": page_evaluasi,
    "Uji Ketahanan": page_ketahanan,
    "Analisis Ruas Jalan": page_ruas,
    "Penelusuran Prediksi": page_prediksi,
    "Uji Coba Model": page_uji,
}

with st.sidebar:
    st.markdown('<div class="brand"><b>Klasifikasi Tingkat Kemacetan</b><span>Random Forest · Data VANET</span></div>'
                '<div class="menu-cap">Menu</div>', unsafe_allow_html=True)
    choice = st.radio("Menu", list(PAGES), label_visibility="collapsed", key="nav")
    env = META.get("environment", {})
    st.markdown(f'<div class="side-foot">6 fitur · 4 kelas<br>Split 80 : 20 (stratified)<br>scikit-learn {env.get("scikit_learn", "—")}</div>',
                unsafe_allow_html=True)

PAGES[choice]()
