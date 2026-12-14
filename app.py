import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ───────────────────────── KONFIGURASI ─────────────────────────
TITLE = "Klasifikasi Tingkat Kemacetan Lalu Lintas"
SUBTITLE = "Dashboard informasi dan uji coba model Random Forest"
FOOTER = "Dashboard Machine Learning · Random Forest · Data vanet_traffic_data.csv"
# Tambahkan nama kelompok / mata kuliah di FOOTER jika diperlukan.

DATA = Path(__file__).parent / "output_model_1"   # folder hasil notebook

FEATURES = {
    "avg_speed_kmph": ("Kecepatan rata-rata", "km/jam"),
    "density_veh_per_km": ("Kepadatan", "kendaraan/km"),
    "avg_wait_time_s": ("Waktu tunggu rata-rata", "detik"),
    "occupancy_pct": ("Okupansi jalan", "%"),
    "flow_veh_per_hr": ("Arus kendaraan", "kendaraan/jam"),
    "queue_length_veh": ("Panjang antrean", "kendaraan"),
}
CLASSES = ["Free-flow", "Moderate", "Heavy", "Gridlock"]
COLORS = {"Free-flow": "#2F9E6E", "Moderate": "#E3AE22", "Heavy": "#E07A2D", "Gridlock": "#C23B3F"}
ID_NAME = {"Free-flow": "Lancar", "Moderate": "Sedang", "Heavy": "Padat", "Gridlock": "Macet total"}
METRIC_NAMES = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)", "mcc": "MCC",
    "cohen_kappa_quadratic": "Cohen's Kappa (kuadratik)", "roc_auc_ovr_macro": "ROC-AUC (OvR macro)",
    "log_loss": "Log loss",
}
# rentang data training (cadangan jika tables/eda_describe.csv tidak terbaca); nilai sudah dibatasi 0..100 untuk okupansi
RANGES = {
    "avg_speed_kmph": (1.03, 77.97), "density_veh_per_km": (1.10, 101.20),
    "avg_wait_time_s": (0.0, 137.87), "occupancy_pct": (1.39, 100.0),
    "flow_veh_per_hr": (41.12, 2153.18), "queue_length_veh": (0.0, 72.99),
}
PRESETS = {
    "Lancar": [70, 10, 5, 10, 2000, 2],
    "Sedang": [45, 30, 20, 40, 1500, 10],
    "Padat": [25, 60, 50, 70, 800, 30],
    "Macet total": [5, 90, 120, 95, 100, 60],
}
MENU = [
    "Ringkasan",
    "Evaluasi Model",
    "Validasi & Ketahanan",
    "Fitur & Data",
    "Analisis Prediksi",
    "Waktu & Ruas Jalan",
    "Uji Coba Model",
    "Catatan",
]
MENU_DESC = {
    "Ringkasan": "Skor utama model pada data testing dan konfigurasinya.",
    "Evaluasi Model": "Confusion matrix, skor per kelas, kurva ROC, dan seberapa jauh kesalahan prediksi.",
    "Validasi & Ketahanan": "Apakah model benar-benar belajar, bukan menghafal? Baseline, cross-validation, uji ruas/waktu baru, learning curve.",
    "Fitur & Data": "Hasil preprocessing, feature importance, distribusi fitur per kelas, dan korelasi.",
    "Analisis Prediksi": "Telusuri prediksi pada data testing, terutama yang salah.",
    "Waktu & Ruas Jalan": "Pola kelas menurut waktu pengambilan data dan perbandingan antar ruas jalan.",
    "Uji Coba Model": "Coba prediksi dari input manual atau berkas CSV.",
    "Catatan": "Keterbatasan data dan model, serta status berkas.",
}

st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 0 2.5rem 2rem 2.5rem; max-width: 1280px; }
.hero { background: linear-gradient(135deg,#0F2338 0%,#16405C 100%); margin: 0 -2.5rem 1.4rem -2.5rem;
        padding: 3rem 2.5rem 1.8rem 2.5rem; border-bottom: 4px solid #0E8A93; }
.hero h1 { color:#fff; font-size:1.85rem; font-weight:700; margin:0 0 .25rem 0; letter-spacing:-.01em; }
.hero p { color:#B9CAD9; margin:0 0 1rem 0; font-size:.98rem; }
.chip { display:inline-block; background:rgba(255,255,255,.1); color:#DCE8F2; border:1px solid rgba(255,255,255,.18);
        padding:.22rem .7rem; border-radius:99px; font-size:.78rem; margin-right:.45rem; margin-bottom:.25rem; }
.page-title { color:#0F2338; font-size:1.35rem; font-weight:700; margin:0 0 .1rem 0; }
.page-desc { color:#5B6B7B; font-size:.92rem; margin:0 0 1.1rem 0; }
.kpi { background:#fff; border:1px solid #E1E7EE; border-radius:10px; padding:1rem 1.15rem; border-top:3px solid #0E8A93; }
.kpi-l { color:#5B6B7B; font-size:.76rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
.kpi-v { color:#0F2338; font-size:1.85rem; font-weight:700; margin:.15rem 0; }
.kpi-n { color:#7B8A99; font-size:.78rem; }
.panel { background:#fff; border:1px solid #E1E7EE; border-radius:10px; padding:1.1rem 1.3rem; margin-bottom:1rem; }
.panel h4 { margin:0 0 .4rem 0; color:#0F2338; font-size:1rem; }
.result { border-radius:10px; padding:1.3rem 1.5rem; color:#fff; }
.result small { opacity:.85; text-transform:uppercase; letter-spacing:.06em; font-size:.74rem; }
.result h2 { color:#fff; margin:.1rem 0 0 0; font-size:2rem; }
.note { background:#FFF8E6; border-left:4px solid #E3AE22; padding:.8rem 1rem; border-radius:6px; font-size:.9rem; color:#4A3C10; margin-bottom:.8rem; }
.good { background:#EAF6F0; border-left:4px solid #2F9E6E; padding:.8rem 1rem; border-radius:6px; font-size:.9rem; color:#16402E; margin-bottom:.8rem; }
.foot { text-align:center; color:#8A97A5; font-size:.78rem; margin-top:2.2rem; padding-top:1rem; border-top:1px solid #E1E7EE; }
section[data-testid="stSidebar"] { background: #0F2338; }
section[data-testid="stSidebar"] * { color: #DCE8F2; }
.side-title { font-size:1.05rem; font-weight:700; color:#fff !important; margin:.2rem 0 0 0; line-height:1.3; }
.side-sub { font-size:.78rem; color:#8FA7BC !important; margin:0 0 1rem 0; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }
section[data-testid="stSidebar"] div[role="radiogroup"] label { padding:.35rem .5rem; border-radius:6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.08); }
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────── PEMUAT DATA ─────────────────────────
@st.cache_data
def read_csv(name):
    p = DATA / name
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


@st.cache_data
def read_json(name):
    p = DATA / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


@st.cache_resource
def load_model():
    """Kembalikan (model, pesan_error)."""
    p = DATA / "rf_traffic_model.joblib"
    if not p.exists():
        return None, "Berkas rf_traffic_model.joblib tidak ditemukan di folder output_model_1/."
    try:
        m = joblib.load(p)
        if isinstance(m, dict):
            m = m.get("model") or m.get("pipeline") or next(iter(m.values()))
        return m, None
    except Exception as e:  # biasanya karena versi scikit-learn/numpy berbeda
        return None, f"{type(e).__name__}: {e}"


def pick(df, *keys):
    """Cari kolom berdasarkan nama persis, lalu berdasarkan kata kunci."""
    if df is None:
        return None
    low = {str(c).lower().strip(): c for c in df.columns}
    for k in keys:
        if k in low:
            return low[k]
    for k in keys:
        for l, c in low.items():
            if k in l:
                return c
    return None


def with_index(df):
    """Kolom pertama (tanpa nama) dari CSV hasil df.to_csv() dijadikan index."""
    if df is None:
        return None
    return df.set_index(df.columns[0])


def fmt(v, pct=True, d=2):
    if v is None:
        return "—"
    return f"{v * 100:.{d}f}%" if pct else f"{v:.4f}"


def idn(n):
    return f"{int(n):,}".replace(",", ".")


def kpi(label, value, note=""):
    return f'<div class="kpi"><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div><div class="kpi-n">{note}</div></div>'


def style(fig, h=360):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", size=12, color="#33414E"),
        title=dict(font=dict(size=14, color="#0F2338")), legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor="#E9EEF3", zeroline=False)
    fig.update_yaxes(gridcolor="#E9EEF3", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def class_names(model):
    """Model baru dilatih dengan label angka 0..3 -> ubah ke nama kelas."""
    out = []
    for c in model.classes_:
        out.append(c if isinstance(c, str) else CLASSES[int(c)])
    return out


# ───────────────────────── MUAT BERKAS ─────────────────────────
meta = read_json("model_metadata.json") or {}
mt = meta.get("metrics_test", {})
mtr = meta.get("metrics_train", {})
bp = meta.get("best_params", {})
split = meta.get("split", {})
env = meta.get("environment", {})
n_total = (split.get("train", 0) + split.get("test", 0)) or None

train_test = with_index(read_csv("tables/metrics_train_vs_test.csv"))
class_dist = read_csv("tables/class_distribution.csv")
report = read_csv("tables/classification_report_test.csv")
importance = read_csv("tables/feature_importance.csv")
describe = read_csv("tables/eda_describe.csv")
preds_all = read_csv("predictions_all.csv")
model, model_err = load_model()

# rentang fitur untuk peringatan di Uji Coba
rng = dict(RANGES)
if describe is not None:
    fcol = describe.columns[0]
    for _, r in describe.iterrows():
        if r[fcol] in rng:
            lo_, hi_ = float(r["min"]), float(r["max"])
            rng[r[fcol]] = (max(lo_, 0.0), min(hi_, 100.0) if r[fcol] == "occupancy_pct" else hi_)

preds_test = None
if preds_all is not None:
    preds_test = preds_all[preds_all["split"] == "test"].copy()


# ───────────────────────── HEADER & SIDEBAR ─────────────────────────
trees = bp.get("n_estimators", "—")
st.markdown(
    f"""<div class="hero"><h1>{TITLE}</h1><p>{SUBTITLE}</p>
    <span class="chip">Random Forest · {trees} pohon</span><span class="chip">{len(FEATURES)} fitur numerik</span>
    <span class="chip">4 kelas kemacetan</span><span class="chip">Split 80 : 20</span>
    <span class="chip">{idn(n_total) if n_total else '—'} observasi</span></div>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="side-title">Dashboard Kemacetan</div><div class="side-sub">Random Forest · VANET</div>',
                unsafe_allow_html=True)
    page = st.radio("Menu", MENU, label_visibility="collapsed")
    st.divider()
    if mt:
        st.caption(f"Accuracy testing: **{mt.get('accuracy', 0) * 100:.2f}%**")
        st.caption(f"F1 macro: **{mt.get('f1_macro', 0) * 100:.2f}%**")

st.markdown(f'<div class="page-title">{page}</div><div class="page-desc">{MENU_DESC[page]}</div>', unsafe_allow_html=True)

if not meta:
    st.error("Folder output_model_1/ atau model_metadata.json tidak ditemukan. Pastikan folder hasil notebook "
             "berada di samping app.py.")

# ───────────────────────── 1. RINGKASAN ─────────────────────────
if page == "Ringkasan":
    cols = st.columns(5)
    items = [
        ("Accuracy", fmt(mt.get("accuracy")), "data testing"),
        ("F1-score Macro", fmt(mt.get("f1_macro")), "rata-rata 4 kelas"),
        ("Balanced Accuracy", fmt(mt.get("balanced_accuracy")), "adil antar kelas"),
        ("MCC", fmt(mt.get("mcc"), pct=False), "korelasi prediksi–aktual"),
        ("ROC-AUC", fmt(mt.get("roc_auc_ovr_macro")), "multiclass, OvR"),
    ]
    for c, (a, b, n) in zip(cols, items):
        c.markdown(kpi(a, b, n), unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi("Cohen's Kappa", fmt(mt.get("cohen_kappa_quadratic"), pct=False), "berbobot kuadratik (kelas berurutan)"),
                unsafe_allow_html=True)
    c2.markdown(kpi("Log Loss", fmt(mt.get("log_loss"), pct=False), "semakin kecil semakin baik"), unsafe_allow_html=True)
    gap = (mtr.get("accuracy", 0) - mt.get("accuracy", 0)) if mt and mtr else None
    c3.markdown(kpi("Selisih akurasi train − test", "—" if gap is None else f"{gap * 100:+.2f} poin",
                    "mendekati 0 = tidak overfitting"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2)
    with left:
        if class_dist is not None:
            fig = px.pie(class_dist, names="label", values="count", hole=0.6, color="label",
                         color_discrete_map=COLORS, title="Distribusi kelas pada dataset")
            fig.update_traces(textinfo="percent", sort=False)
            show(style(fig, 360))
        else:
            st.info("tables/class_distribution.csv tidak ditemukan.")
    with right:
        if train_test is not None:
            keep = [k for k in ["accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc_ovr_macro"] if k in train_test.index]
            d = train_test.loc[keep, ["train", "test"]].rename(index=METRIC_NAMES).reset_index()
            d = d.rename(columns={d.columns[0]: "Metrik", "train": "Training", "test": "Testing"}).melt("Metrik")
            fig = px.bar(d, x="Metrik", y="value", color="variable", barmode="group", title="Performa training vs testing",
                         color_discrete_sequence=["#16405C", "#0E8A93"], text_auto=".3f")
            fig.update_yaxes(range=[0.9, 1.01], title=None)
            fig.update_xaxes(title=None)
            fig.update_layout(legend_title=None)
            show(style(fig, 360))

    st.markdown('<div class="panel"><h4>Konfigurasi model</h4>', unsafe_allow_html=True)
    prep = " → ".join(meta.get("preprocessing", {}).get("steps", [])) or "—"
    cfg = pd.DataFrame(
        {
            "Komponen": ["Algoritma", "Jumlah pohon", "Kedalaman maksimum", "Min. sampel per daun", "Min. sampel untuk split",
                         "Fitur per split", "Bobot kelas", "Praproses", "Pembagian data", "Target"],
            "Nilai": [
                "Random Forest Classifier", str(bp.get("n_estimators", "—")),
                "tanpa batas" if bp.get("max_depth") is None else str(bp.get("max_depth")),
                str(bp.get("min_samples_leaf", "—")), str(bp.get("min_samples_split", "—")),
                str(bp.get("max_features", "—")), "seimbang" if bp.get("class_weight") == "balanced" else "tanpa bobot",
                prep,
                f"80% training ({idn(split.get('train', 0))}) : 20% testing ({idn(split.get('test', 0))}), stratified",
                "label — Free-flow, Moderate, Heavy, Gridlock",
            ],
        }
    )
    st.dataframe(cfg, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Hyperparameter dipilih lewat RandomizedSearchCV pada data training saja (scoring: macro-F1).")

# ───────────────────────── 2. EVALUASI ─────────────────────────
elif page == "Evaluasi Model":
    a, b = st.columns([1.1, 1])
    with a:
        mode = st.radio("Tampilan confusion matrix", ["Jumlah data", "Proporsi per kelas aktual"], horizontal=True)
        cm = with_index(read_csv("tables/confusion_matrix_test.csv" if mode == "Jumlah data"
                                 else "tables/confusion_matrix_test_normalized.csv"))
        if cm is not None:
            cm.index = [str(i).replace("true_", "") for i in cm.index]
            cm.columns = [str(c).replace("pred_", "") for c in cm.columns]
            txt = cm.round(0).astype(int).astype(str) if mode == "Jumlah data" else (cm * 100).round(2).astype(str) + "%"
            fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index), text=txt.values,
                                       texttemplate="%{text}", colorscale=[[0, "#F2F6FA"], [1, "#16405C"]], showscale=False))
            fig.update_yaxes(autorange="reversed", title="Aktual")
            fig.update_xaxes(title="Prediksi", side="bottom")
            fig.update_layout(title="Confusion matrix (data testing)")
            show(style(fig, 430))
        else:
            st.info("File confusion matrix tidak ditemukan.")
    with b:
        if report is not None:
            r = report.rename(columns={report.columns[0]: "Kelas"})
            r_cls = r[r["Kelas"].isin(CLASSES)]
            pc, rc, fc = pick(r, "precision"), pick(r, "recall"), pick(r, "f1")
            if pc and rc and fc and not r_cls.empty:
                d = r_cls.melt("Kelas", [pc, rc, fc], var_name="Metrik", value_name="Skor")
                fig = px.bar(d, x="Kelas", y="Skor", color="Metrik", barmode="group", title="Skor per kelas",
                             color_discrete_sequence=["#16405C", "#0E8A93", "#E3AE22"])
                lo = max(0.9, float(d["Skor"].min()) - 0.01)
                fig.update_yaxes(range=[lo, 1.0], title=None)
                fig.update_xaxes(title=None)
                fig.update_layout(legend_title=None)
                show(style(fig, 430))
    if report is not None:
        st.markdown("**Classification report (data testing)**")
        r = report.rename(columns={report.columns[0]: "Kelas"})
        fmts = {c: "{:.4f}" for c in r.select_dtypes("number").columns}
        if "support" in fmts:
            fmts["support"] = "{:,.0f}"
        st.dataframe(r.style.format(fmts), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        roc = read_csv("tables/roc_curve_points.csv")
        if roc is not None:
            fig = px.line(roc, x="fpr", y="tpr", color="class", color_discrete_map=COLORS,
                          category_orders={"class": CLASSES}, title="Kurva ROC one-vs-rest")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="#8A97A5"))
            fig.update_xaxes(title="False positive rate")
            fig.update_yaxes(title="True positive rate")
            fig.update_layout(legend_title=None)
            show(style(fig, 380))
    with c2:
        oe = read_csv("tables/ordinal_error_distribution.csv")
        if oe is not None:
            oe = oe.copy()
            oe["selisih_tingkat"] = oe["selisih_tingkat"].map(lambda x: "Tepat" if x == 0 else f"Meleset {int(x)} tingkat")
            fig = px.bar(oe, x="selisih_tingkat", y="jumlah", title="Seberapa jauh prediksi meleset?",
                         color_discrete_sequence=["#0E8A93"], text_auto=True)
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 380))
            if len(oe) == 2:
                st.caption("Kelas berurutan: Free-flow < Moderate < Heavy < Gridlock. Seluruh kesalahan hanya "
                           "meleset ke kelas bersebelahan; tidak pernah melompat jauh (mis. Lancar ↔ Macet total).")
    if train_test is not None:
        with st.expander("Seluruh metrik evaluasi (training vs testing)"):
            t = train_test.rename(index=METRIC_NAMES).reset_index().rename(columns={train_test.index.name or "index": "Metrik"})
            t = t.rename(columns={t.columns[0]: "Metrik"})
            st.dataframe(t, width="stretch", hide_index=True)

# ───────────────────────── 3. VALIDASI & KETAHANAN ─────────────────────────
elif page == "Validasi & Ketahanan":
    st.markdown(
        '<div class="note"><b>Mengapa halaman ini penting.</b> Akurasi ~99% saja belum membuktikan model benar-benar belajar. '
        'Di bawah ini model dibandingkan dengan baseline, diuji pada <b>ruas jalan</b> dan <b>blok waktu</b> yang belum pernah dilihat, '
        'serta diperiksa kemungkinan overfitting.</div>', unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        base = read_csv("tables/baseline_metrics.csv")
        if base is not None and mt:
            d = pd.concat([base, pd.DataFrame([{"model": "Random Forest (model final)", "accuracy": mt["accuracy"],
                                                "macro_f1": mt["f1_macro"]}])], ignore_index=True)
            dm = d.melt("model", ["accuracy", "macro_f1"], var_name="Metrik", value_name="Skor")
            dm["Metrik"] = dm["Metrik"].map({"accuracy": "Accuracy", "macro_f1": "F1 macro"})
            fig = px.bar(dm, x="model", y="Skor", color="Metrik", barmode="group", title="Model final vs baseline",
                         color_discrete_sequence=["#16405C", "#0E8A93"], text_auto=".3f")
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None, range=[0, 1.08])
            fig.update_layout(legend_title=None)
            show(style(fig, 360))
            st.caption("Dummy = selalu menebak kelas terbanyak. Regresi logistik (model linear sederhana) sudah ±99% — "
                       "tanda bahwa kelas memang mudah dipisahkan.")
    with b:
        lc = read_csv("tables/learning_curve.csv")
        if lc is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=lc["train_size"], y=lc["train_f1_macro"], mode="lines+markers", name="Training",
                                     line=dict(color="#16405C")))
            fig.add_trace(go.Scatter(x=lc["train_size"], y=lc["val_f1_macro"], mode="lines+markers", name="Validasi",
                                     line=dict(color="#0E8A93"),
                                     error_y=dict(type="data", array=lc["val_std"], visible=True)))
            fig.update_layout(title="Learning curve (macro-F1)")
            fig.update_xaxes(title="Jumlah data latih")
            fig.update_yaxes(title=None)
            show(style(fig, 360))
            st.caption("Skor validasi datar sejak data sedikit dan skor training mendekatinya: tidak ada tanda overfitting; "
                       "menambah data tidak lagi memperbaiki model.")

    cv = read_csv("tables/cv_summary.csv")
    if cv is not None:
        st.markdown("**Cross-validation pada data training**")
        cvv = cv.rename(columns={"metric": "Metrik", "train_mean": "Skor training", "val_mean": "Skor validasi",
                                 "val_std": "Simpangan baku validasi", "gap_train_minus_val": "Selisih"})
        cvv["Metrik"] = cvv["Metrik"].map({"accuracy": "Accuracy", "f1_macro": "F1 macro"}).fillna(cvv["Metrik"])
        st.dataframe(cvv.style.format({c: "{:.4f}" for c in cvv.columns if c != "Metrik"}), width="stretch", hide_index=True)

    rob = read_csv("tables/robustness_checks.csv")
    if rob is not None:
        st.markdown("**Uji ketahanan: data yang benar-benar baru**")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = px.bar(rob, x="fold", y="macro_f1", color="uji", barmode="group", title="Macro-F1 per fold",
                         color_discrete_sequence=["#16405C", "#0E8A93"], text_auto=".4f")
            fig.update_yaxes(range=[max(0, rob["macro_f1"].min() - 0.01), 1.0], title=None)
            fig.update_xaxes(title="Fold", dtick=1)
            fig.update_layout(legend_title=None)
            show(style(fig, 350))
        with c2:
            agg = rob.groupby("uji")[["accuracy", "macro_f1", "mcc"]].mean().reset_index().rename(
                columns={"uji": "Uji", "accuracy": "Accuracy", "macro_f1": "F1 macro", "mcc": "MCC"})
            st.dataframe(agg.style.format({"Accuracy": "{:.4f}", "F1 macro": "{:.4f}", "MCC": "{:.4f}"}),
                         width="stretch", hide_index=True)
            st.caption("GroupKFold: model diuji pada ruas jalan yang belum pernah dilihat. Blocked time CV: diuji pada "
                       "blok waktu yang tidak ikut training. Skor tetap sama tinggi → model tidak sekadar menghafal ruas/waktu.")

    c1, c2 = st.columns(2)
    with c1:
        sf = read_csv("tables/single_feature_accuracy.csv")
        if sf is not None:
            sf = sf.copy()
            sf["Fitur"] = sf["feature"].map(lambda x: FEATURES.get(x, (x,))[0])
            fig = px.bar(sf.sort_values("single_feature_accuracy"), x="single_feature_accuracy", y="Fitur", orientation="h",
                         title="Akurasi jika hanya memakai SATU fitur", color_discrete_sequence=["#E07A2D"], text_auto=".3f")
            fig.update_xaxes(range=[0.9, 1.0], title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 340))
            st.caption("Setiap fitur sendirian sudah ±99%: fitur-fitur saling menggantikan dan kelas sangat mudah dipisahkan.")
    with c2:
        pt = read_csv("tables/pure_temporal_split_class_distribution.csv")
        if pt is not None:
            d = pt.melt(pt.columns[0], var_name="Periode", value_name="Jumlah").rename(columns={pt.columns[0]: "Kelas"})
            fig = px.bar(d, x="Periode", y="Jumlah", color="Kelas", color_discrete_map=COLORS,
                         category_orders={"Kelas": CLASSES}, title="Kenapa split temporal murni tidak dipakai")
            fig.update_xaxes(title=None)
            show(style(fig, 340))
            st.caption("Periode uji hampir seluruhnya Gridlock yang nyaris tak ada di periode latih — uji tersebut tidak "
                       "informatif, sehingga dipakai blocked time CV.")

    abl = read_csv("tables/ablation_features.csv")
    tune = read_csv("tables/tuning_results.csv")
    if abl is not None:
        with st.expander("Ablation: model dilatih tanpa satu fitur"):
            st.dataframe(abl.style.format({"accuracy": "{:.4f}", "macro_f1": "{:.4f}", "mcc": "{:.4f}"}),
                         width="stretch", hide_index=True)
            st.caption("Membuang satu fitur tidak mengubah skor karena fitur lain membawa informasi yang sama.")
    if tune is not None:
        with st.expander("Hasil tuning hyperparameter (RandomizedSearchCV)"):
            st.dataframe(tune, width="stretch", hide_index=True)

# ───────────────────────── 4. FITUR & DATA ─────────────────────────
elif page == "Fitur & Data":
    q = read_csv("tables/preprocessing_data_quality_summary.csv")
    viol = read_csv("tables/preprocessing_physical_bound_violations.csv")
    outl = read_csv("tables/preprocessing_outliers_iqr.csv")
    with st.expander("Hasil preprocessing data", expanded=False):
        st.markdown("Tahapan: hapus duplikat → isi missing value dengan median → batasi nilai tak wajar secara fisik → "
                    "standardisasi (z-score). Outlier hanya dilaporkan, tidak dibuang, karena nilai besar adalah kondisi macet yang asli.")
        c1, c2, c3 = st.columns(3)
        if q is not None:
            qq = q.rename(columns={q.columns[0]: "Ringkasan", q.columns[1]: "Nilai"})
            qq["Ringkasan"] = qq["Ringkasan"].map({
                "rows_awal": "Baris awal", "duplikat_dihapus": "Duplikat dihapus", "label_kosong_dibuang": "Label kosong dibuang",
                "fitur_kosong": "Nilai fitur kosong", "rows_akhir": "Baris akhir"}).fillna(qq["Ringkasan"])
            c1.markdown("**Kualitas data**")
            c1.dataframe(qq, width="stretch", hide_index=True)
        if viol is not None:
            v = viol.rename(columns={viol.columns[0]: "Fitur", "di_bawah_batas": "Di bawah batas", "di_atas_batas": "Di atas batas"})
            v["Fitur"] = v["Fitur"].map(lambda x: FEATURES.get(x, (x,))[0])
            c2.markdown("**Nilai tak wajar (di-clip)**")
            c2.dataframe(v, width="stretch", hide_index=True)
        if outl is not None:
            o = outl.rename(columns={"feature": "Fitur", "n_outlier_iqr": "Outlier (IQR)", "persen": "%"})
            o["Fitur"] = o["Fitur"].map(lambda x: FEATURES.get(x, (x,))[0])
            c3.markdown("**Outlier (tidak dibuang)**")
            c3.dataframe(o, width="stretch", hide_index=True)

    a, b = st.columns([1, 1.2])
    with a:
        if importance is not None:
            kind = st.radio("Jenis importance", ["Impurity (bawaan Random Forest)", "Permutation (penurunan F1)"], horizontal=False)
            col = "importance_impurity" if kind.startswith("Impurity") else "importance_permutation"
            d = importance[["feature", col]].set_axis(["Fitur", "Importance"], axis=1).sort_values("Importance")
            d["Fitur"] = d["Fitur"].map(lambda x: FEATURES.get(x, (x,))[0])
            fig = px.bar(d, x="Importance", y="Fitur", orientation="h", title="Feature importance",
                         color_discrete_sequence=["#0E8A93"], text_auto=".3f")
            fig.update_yaxes(title=None)
            show(style(fig, 340))
            st.caption("Keenam fitur sangat berkorelasi sehingga saling menggantikan. Importance (terutama permutation yang ≈ 0) "
                       "tidak boleh dibaca sebagai 'penyebab' kemacetan.")
    with b:
        if preds_all is not None:
            samp = preds_all.sample(min(20000, len(preds_all)), random_state=1)
            feat = st.selectbox("Distribusi fitur per kelas", list(FEATURES),
                                format_func=lambda x: f"{FEATURES[x][0]} ({FEATURES[x][1]})")
            fig = px.box(samp, x="actual_label", y=feat, color="actual_label", color_discrete_map=COLORS,
                         category_orders={"actual_label": CLASSES}, points=False)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=None)
            show(style(fig, 380))

    if preds_all is not None:
        samp = preds_all.sample(min(20000, len(preds_all)), random_state=1)
        c1, c2 = st.columns(2)
        with c1:
            x = st.selectbox("Sumbu X", list(FEATURES), 0, format_func=lambda k: FEATURES[k][0], key="sx")
            y = st.selectbox("Sumbu Y", list(FEATURES), 1, format_func=lambda k: FEATURES[k][0], key="sy")
            s = samp.sample(min(4000, len(samp)), random_state=1)
            fig = px.scatter(s, x=x, y=y, color="actual_label", color_discrete_map=COLORS, category_orders={"actual_label": CLASSES},
                             opacity=0.55, title="Sebaran data (sampel)")
            fig.update_layout(legend_title=None)
            show(style(fig, 390))
        with c2:
            corr = samp[list(FEATURES)].corr()
            names = [FEATURES[k][0] for k in corr.columns]
            fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu_r",
                                       text=corr.round(2).values, texttemplate="%{text}"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Korelasi antarfitur")
            show(style(fig, 470))
        st.markdown("**Rata-rata fitur per kelas**")
        m = preds_all.groupby("actual_label")[list(FEATURES)].mean().reindex(CLASSES).round(2)
        m.columns = [FEATURES[k][0] for k in m.columns]
        st.dataframe(m, width="stretch")

# ───────────────────────── 5. ANALISIS PREDIKSI ─────────────────────────
elif page == "Analisis Prediksi":
    if preds_test is None:
        st.info("predictions_all.csv tidak ditemukan.")
    else:
        p = preds_test.copy()
        p["Status"] = p["correct"].map({1: "Benar", 0: "Salah"})
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Data testing", idn(len(p)), "baris"), unsafe_allow_html=True)
        k2.markdown(kpi("Prediksi benar", idn((p["Status"] == "Benar").sum()), ""), unsafe_allow_html=True)
        k3.markdown(kpi("Prediksi salah", idn((p["Status"] == "Salah").sum()), "perlu ditelaah"), unsafe_allow_html=True)
        k4.markdown(kpi("Keyakinan rata-rata", f"{p['confidence'].mean() * 100:.1f}%", "probabilitas kelas terpilih"),
                    unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1, 1.2])
        with a:
            err = p[p["Status"] == "Salah"]
            if len(err):
                pairs = (err["actual_label"] + " → " + err["predicted_label"]).value_counts().rename_axis(
                    "Aktual → Prediksi").reset_index(name="Jumlah")
                fig = px.bar(pairs.sort_values("Jumlah"), x="Jumlah", y="Aktual → Prediksi", orientation="h",
                             title="Pola kesalahan prediksi", color_discrete_sequence=["#C23B3F"])
                fig.update_yaxes(title=None)
                show(style(fig, 330))
            fig = px.histogram(p, x="confidence", color="Status", nbins=30, barmode="overlay", opacity=0.75,
                               color_discrete_map={"Benar": "#0E8A93", "Salah": "#C23B3F"},
                               title="Keyakinan model: prediksi benar vs salah")
            fig.update_xaxes(title="Keyakinan (probabilitas kelas terpilih)")
            fig.update_yaxes(title=None)
            fig.update_layout(legend_title=None)
            show(style(fig, 300))
            st.caption("Prediksi yang salah cenderung memiliki keyakinan lebih rendah — nilai ini bisa dipakai sebagai penanda "
                       "kasus yang perlu dicek ulang.")
        with b:
            st.markdown("**Telusuri hasil prediksi (data testing)**")
            f1, f2, f3 = st.columns(3)
            fa = f1.multiselect("Kelas aktual", CLASSES)
            fp = f2.multiselect("Kelas prediksi", CLASSES)
            fs = f3.selectbox("Status", ["Semua", "Benar", "Salah"], index=2)
            v = p
            if fa:
                v = v[v["actual_label"].isin(fa)]
            if fp:
                v = v[v["predicted_label"].isin(fp)]
            if fs != "Semua":
                v = v[v["Status"] == fs]
            view = v[["timestamp", "road_segment_id", "actual_label", "predicted_label", "confidence", "Status"]
                     + list(FEATURES)].rename(columns={"road_segment_id": "ruas", "actual_label": "aktual",
                                                       "predicted_label": "prediksi", "confidence": "keyakinan"})
            st.caption(f"{idn(len(view))} baris ditampilkan")
            st.dataframe(view.head(1000), width="stretch", hide_index=True, height=520)
            st.download_button("Unduh hasil filter (CSV)", view.to_csv(index=False).encode(), "hasil_filter.csv", "text/csv")

# ───────────────────────── 6. WAKTU & RUAS JALAN ─────────────────────────
elif page == "Waktu & Ruas Jalan":
    st.markdown(
        '<div class="note"><b>Baca dengan hati-hati.</b> Pada dataset ini kelas kemacetan berubah menurut <i>tanggal pengambilan data</i> '
        '(hari pertama hampir semua Free-flow, hari terakhir hampir semua Gridlock) dan hampir identik antar ruas jalan. '
        'Ini ciri data yang tersusun per kondisi/simulasi, <b>bukan</b> pola jam sibuk atau ruas rawan macet yang sebenarnya.</div>',
        unsafe_allow_html=True)

    by_date = read_csv("tables/class_share_by_date.csv")
    ts = read_csv("dashboard_timeseries.csv")
    c1, c2 = st.columns(2)
    with c1:
        if by_date is not None:
            d = by_date.melt(by_date.columns[0], var_name="Kelas", value_name="Persen").rename(columns={by_date.columns[0]: "Tanggal"})
            fig = px.bar(d, x="Tanggal", y="Persen", color="Kelas", color_discrete_map=COLORS, category_orders={"Kelas": CLASSES},
                         title="Proporsi kelas per tanggal (%)")
            fig.update_xaxes(type="category", title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 360))
    with c2:
        if ts is not None:
            t = ts.copy()
            t["Waktu"] = pd.to_datetime(t["date"].astype(str)) + pd.to_timedelta(t["hour"], unit="h")
            d = t.melt("Waktu", CLASSES, var_name="Kelas", value_name="Jumlah")
            fig = px.area(d, x="Waktu", y="Jumlah", color="Kelas", color_discrete_map=COLORS, category_orders={"Kelas": CLASSES},
                          title="Jumlah observasi per jam menurut kelas prediksi")
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 360))

    seg = read_csv("dashboard_segment_summary.csv")
    acc = read_csv("dashboard_segment_accuracy_test.csv")
    if seg is not None:
        st.markdown("**Perbandingan antar ruas jalan**")
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi("Jumlah ruas", idn(len(seg)), "ruas jalan"), unsafe_allow_html=True)
        k2.markdown(kpi("Rentang skor keparahan", f"{seg['mean_severity'].min():.3f} – {seg['mean_severity'].max():.3f}",
                        "skala 0 (Free-flow) – 3 (Gridlock)"), unsafe_allow_html=True)
        k3.markdown(kpi("Simpangan baku antar ruas", f"{seg['mean_severity'].std():.4f}", "kecil = ruas hampir sama"),
                    unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1.2, 1])
        with a:
            top = seg.sort_values("mean_severity", ascending=False).head(10).sort_values("mean_severity")
            fig = px.bar(top, x="mean_severity", y="road_segment_id", orientation="h",
                         title="10 ruas dengan skor keparahan tertinggi", color_discrete_sequence=["#E07A2D"], text_auto=".3f")
            fig.update_xaxes(range=[0, 3], title="Skor keparahan rata-rata (0–3)")
            fig.update_yaxes(title=None, type="category")
            show(style(fig, 380))
            st.caption("Sumbu dimulai dari 0 dan berakhir di 3 agar perbedaan tidak terlihat dilebih-lebihkan; "
                       "selisih antar ruas sangat kecil.")
        with b:
            pick_seg = st.selectbox("Lihat detail ruas", seg["road_segment_id"].sort_values().tolist())
            r = seg[seg["road_segment_id"] == pick_seg].iloc[0]
            shares = pd.DataFrame({"Kelas": CLASSES, "Share": [r[f"share_{c}"] for c in CLASSES]})
            fig = px.pie(shares, names="Kelas", values="Share", hole=0.55, color="Kelas", color_discrete_map=COLORS,
                         title=f"Komposisi kelas prediksi — {pick_seg}")
            fig.update_traces(textinfo="percent", sort=False)
            show(style(fig, 300))
            extra = ""
            if acc is not None and pick_seg in set(acc["road_segment_id"]):
                ar = acc[acc["road_segment_id"] == pick_seg].iloc[0]
                extra = f" · akurasi testing {ar['accuracy_test'] * 100:.1f}% ({int(ar['n_test'])} data)"
            st.caption(f"{int(r['n_obs'])} observasi{extra}")
        with st.expander("Tabel seluruh ruas jalan"):
            st.dataframe(seg.sort_values("mean_severity", ascending=False), width="stretch", hide_index=True)

# ───────────────────────── 7. UJI COBA ─────────────────────────
elif page == "Uji Coba Model":
    if model is None:
        st.error("Model tidak dapat dimuat.")
        if model_err:
            st.code(model_err)
        st.caption("Jika pesannya terkait versi scikit-learn/numpy, samakan versi di requirements.txt dengan "
                   "requirements_snapshot.txt dari folder output_model_1/ dan pilih versi Python yang sama.")
    else:
        order = list(getattr(model, "feature_names_in_", FEATURES))
        for f, v in zip(FEATURES, PRESETS["Sedang"]):
            st.session_state.setdefault(f"in_{f}", float(v))

        def apply(vals):
            for f, v in zip(FEATURES, vals):
                st.session_state[f"in_{f}"] = float(v)

        st.markdown("**Masukkan kondisi ruas jalan**")
        pc_ = st.columns(len(PRESETS) + 1)
        pc_[0].caption("Contoh cepat")
        for c, (n, vals) in zip(pc_[1:], PRESETS.items()):
            c.button(n, on_click=apply, args=(vals,), width="stretch")

        form, out = st.columns([1.25, 1])
        with form:
            vals, outside = {}, []
            g = st.columns(2)
            for i, (f, (nm, un)) in enumerate(FEATURES.items()):
                lo, hi = rng[f]
                vals[f] = g[i % 2].number_input(f"{nm} ({un})", min_value=0.0, step=1.0, key=f"in_{f}",
                                                help=f"Rentang data training: {lo:,.2f} – {hi:,.2f}")
                if vals[f] < lo or vals[f] > hi:
                    outside.append(nm)
        X = pd.DataFrame([vals])[order]
        proba = model.predict_proba(X)[0]
        classes = class_names(model)
        top = classes[int(proba.argmax())]
        with out:
            st.markdown(
                f"""<div class="result" style="background:{COLORS.get(top,'#16405C')}"><small>Prediksi tingkat kemacetan</small>
                <h2>{top} · {ID_NAME.get(top,'')}</h2><small>Keyakinan model {proba.max()*100:.1f}%</small></div>""",
                unsafe_allow_html=True,
            )
            pdf = pd.DataFrame({"Kelas": classes, "Probabilitas": proba * 100})
            pdf["Kelas"] = pd.Categorical(pdf["Kelas"], CLASSES, ordered=True)
            pdf = pdf.sort_values("Kelas")
            fig = px.bar(pdf, x="Probabilitas", y="Kelas", orientation="h", color="Kelas",
                         color_discrete_map=COLORS, text=pdf["Probabilitas"].map("{:.1f}%".format))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(range=[0, 105], title=None)
            fig.update_yaxes(autorange="reversed", title=None)
            show(style(fig, 240))
            if outside:
                st.warning("Di luar rentang data training: " + ", ".join(outside) + ". Interpretasikan dengan hati-hati.")
        st.caption("Pipeline model otomatis mengisi nilai kosong dengan median dan membatasi nilai tak wajar "
                   "(negatif atau okupansi > 100%) sebelum prediksi.")

        st.divider()
        st.markdown("**Prediksi massal dari berkas CSV**")
        st.caption("Berkas harus memiliki kolom: " + ", ".join(FEATURES))
        up = st.file_uploader("Unggah CSV", type="csv", label_visibility="collapsed")
        if up:
            df = pd.read_csv(up)
            miss = [c for c in FEATURES if c not in df.columns]
            if miss:
                st.error("Kolom belum lengkap: " + ", ".join(miss))
            else:
                res = df.copy()
                num = df[order].apply(pd.to_numeric, errors="coerce")
                pr = model.predict_proba(num)
                res["prediksi_kelas"] = [classes[i] for i in pr.argmax(axis=1)]
                res["keyakinan_pct"] = (pr.max(axis=1) * 100).round(2)
                st.dataframe(res.head(500), width="stretch", hide_index=True)
                st.download_button("Unduh hasil prediksi", res.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")

# ───────────────────────── 8. CATATAN ─────────────────────────
elif page == "Catatan":
    sf = read_csv("tables/single_feature_accuracy.csv")
    sf_txt = ""
    if sf is not None:
        sf_txt = (f" Bahkan satu fitur saja sudah mencapai {sf['single_feature_accuracy'].min() * 100:.1f}–"
                  f"{sf['single_feature_accuracy'].max() * 100:.1f}% akurasi.")
    acc_t = mt.get("accuracy")
    acc_tr = mtr.get("accuracy")
    head = ""
    if acc_t is not None and acc_tr is not None:
        head = (f"Akurasi training {acc_tr * 100:.2f}% dan testing {acc_t * 100:.2f}% (selisih sangat kecil, tidak overfitting). ")
    st.markdown(
        f"""<div class="note"><b>Catatan metodologis.</b> {head}Skor tinggi ini perlu dibaca dengan hati-hati:
        <ul style="margin:.4rem 0 0 0">
        <li>Keenam fitur sangat berkorelasi (|r| ≈ 0,92–0,99) dan saling menggantikan.{sf_txt}</li>
        <li>Rata-rata fitur tiap kelas terpisah sangat rapi, sehingga label kemungkinan dibentuk dari aturan atas fitur-fitur ini;
        model pada dasarnya mempelajari ulang aturan pelabelan tersebut.</li>
        <li>Kelas sangat terkait waktu pengambilan data dan hampir identik antar ruas jalan, ciri data tersusun/simulasi.
        Karena itu fitur waktu dan ID ruas tidak dipakai dalam model.</li>
        <li>Uji pada ruas jalan baru dan blok waktu baru tetap tinggi, tetapi semuanya masih berasal dari dataset yang sama.</li></ul>
        <b>Kesimpulan:</b> model mampu mempelajari pola dataset ini dengan baik, namun skor ini bukan bukti bahwa model akurat untuk
        lalu lintas nyata atau situasi yang berbeda dari data ini.</div>""",
        unsafe_allow_html=True,
    )

    # Cek kecocokan versi library (penyebab umum error saat joblib.load)
    try:
        import sklearn
        trained = env.get("scikit_learn")
        if trained and trained != sklearn.__version__:
            st.warning(f"Versi scikit-learn berbeda: model dilatih dengan {trained}, aplikasi memakai {sklearn.__version__}. "
                       "Samakan versi di requirements.txt agar prediksi tetap benar.")
        elif trained:
            st.markdown(f'<div class="good">Versi scikit-learn cocok dengan saat model dilatih ({trained}).</div>', unsafe_allow_html=True)
    except Exception:
        pass

    st.markdown("**Status berkas data**")
    files = ["rf_traffic_model.joblib", "model_metadata.json", "predictions_all.csv", "dashboard_hourly_counts.csv",
             "dashboard_segment_summary.csv", "dashboard_segment_accuracy_test.csv", "dashboard_timeseries.csv",
             "tables/metrics_train_vs_test.csv", "tables/classification_report_test.csv", "tables/confusion_matrix_test.csv",
             "tables/confusion_matrix_test_normalized.csv", "tables/feature_importance.csv", "tables/class_distribution.csv",
             "tables/eda_describe.csv", "tables/roc_curve_points.csv", "tables/ordinal_error_distribution.csv",
             "tables/baseline_metrics.csv", "tables/cv_summary.csv", "tables/robustness_checks.csv", "tables/learning_curve.csv",
             "tables/single_feature_accuracy.csv", "tables/pure_temporal_split_class_distribution.csv",
             "tables/ablation_features.csv", "tables/tuning_results.csv", "tables/class_share_by_date.csv",
             "tables/preprocessing_data_quality_summary.csv", "tables/preprocessing_physical_bound_violations.csv",
             "tables/preprocessing_outliers_iqr.csv"]
    st.dataframe(pd.DataFrame({"Berkas": files, "Status": ["Tersedia" if (DATA / f).exists() else "Tidak ada" for f in files]}),
                 width="stretch", hide_index=True)
    if meta:
        with st.expander("Isi model_metadata.json"):
            st.json(meta)

st.markdown(f'<div class="foot">{FOOTER}</div>', unsafe_allow_html=True)
