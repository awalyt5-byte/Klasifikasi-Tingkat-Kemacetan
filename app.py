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

DATA = Path(__file__).parent / "output_model"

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
# rentang data training (dari notebook) sebagai cadangan jika feature_ranges.csv tidak terbaca
RANGES = {
    "avg_speed_kmph": (1.03, 77.97), "density_veh_per_km": (1.10, 101.20),
    "avg_wait_time_s": (0.0, 137.87), "occupancy_pct": (1.39, 103.49),
    "flow_veh_per_hr": (41.12, 2153.18), "queue_length_veh": (0.0, 72.99),
}
PRESETS = {
    "Lancar": [70, 10, 5, 10, 2000, 2],
    "Sedang": [45, 30, 20, 40, 1500, 10],
    "Padat": [25, 60, 50, 70, 800, 30],
    "Macet total": [5, 90, 120, 95, 100, 60],
}

st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding: 0 2.5rem 2rem 2.5rem; max-width: 1280px; }
.hero { background: linear-gradient(135deg,#0F2338 0%,#16405C 100%); margin: 0 -2.5rem 1.6rem -2.5rem;
        padding: 2.2rem 2.5rem 1.8rem 2.5rem; border-bottom: 4px solid #0E8A93; }
.hero h1 { color:#fff; font-size:1.85rem; font-weight:700; margin:0 0 .25rem 0; letter-spacing:-.01em; }
.hero p { color:#B9CAD9; margin:0 0 1rem 0; font-size:.98rem; }
.chip { display:inline-block; background:rgba(255,255,255,.1); color:#DCE8F2; border:1px solid rgba(255,255,255,.18);
        padding:.22rem .7rem; border-radius:99px; font-size:.78rem; margin-right:.45rem; }
.kpi { background:#fff; border:1px solid #E1E7EE; border-radius:10px; padding:1rem 1.15rem; border-top:3px solid #0E8A93; }
.kpi-l { color:#5B6B7B; font-size:.76rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
.kpi-v { color:#0F2338; font-size:1.85rem; font-weight:700; margin:.15rem 0; }
.kpi-n { color:#7B8A99; font-size:.78rem; }
.panel { background:#fff; border:1px solid #E1E7EE; border-radius:10px; padding:1.1rem 1.3rem; margin-bottom:1rem; }
.panel h4 { margin:0 0 .4rem 0; color:#0F2338; font-size:1rem; }
.result { border-radius:10px; padding:1.3rem 1.5rem; color:#fff; }
.result small { opacity:.85; text-transform:uppercase; letter-spacing:.06em; font-size:.74rem; }
.result h2 { color:#fff; margin:.1rem 0 0 0; font-size:2rem; }
.note { background:#FFF8E6; border-left:4px solid #E3AE22; padding:.8rem 1rem; border-radius:6px; font-size:.9rem; color:#4A3C10; }
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid #D9E0E8; }
.stTabs [data-baseweb="tab"] { font-weight:600; padding:.55rem 1.1rem; }
.foot { text-align:center; color:#8A97A5; font-size:.78rem; margin-top:2.2rem; padding-top:1rem; border-top:1px solid #E1E7EE; }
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
        import json
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


@st.cache_resource
def load_model():
    p = DATA / "best_model_random_forest.joblib"
    if not p.exists():
        return None
    m = joblib.load(p)
    if isinstance(m, dict):
        m = m.get("model") or m.get("pipeline") or next(iter(m.values()))
    return m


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


def load_cm(name):
    df = read_csv(name)
    if df is None:
        return None
    if df.shape[1] == len(CLASSES) + 1:
        df = df.set_index(df.columns[0])
    df = df.apply(pd.to_numeric, errors="coerce")
    if isinstance(df.index, pd.RangeIndex):
        df.index = df.columns
    return df


def metric(df, *names):
    if df is None:
        return None
    if df.shape[0] == 1:  # format lebar
        df = df.melt(var_name="Metrik", value_name="Nilai")
    nc = next((c for c in df.columns if df[c].dtype == object), df.columns[0])
    vc = next((c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])), df.columns[-1])
    keys = df[nc].astype(str).str.lower().str.strip()
    for n in names:
        hit = df[keys == n]
        if not hit.empty:
            return float(hit[vc].iloc[0])
    for n in names:
        hit = df[keys.str.contains(n, regex=False)]
        if not hit.empty:
            return float(hit[vc].iloc[0])
    return None


def fmt(v, pct=True, d=2):
    if v is None:
        return "—"
    return f"{v * 100:.{d}f}%" if pct else f"{v:.4f}"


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


metrics = read_csv("metrics.csv")
train_test = read_csv("train_vs_test.csv")
class_sum = read_csv("class_summary.csv")
report = read_csv("classification_report.csv")
importance = read_csv("feature_importance.csv")
ranges_df = read_csv("feature_ranges.csv")
sample = read_csv("dashboard_data_sample.csv")
preds = read_csv("predictions_test.csv")
wrong = read_csv("wrong_predictions.csv")
info = read_json("model_info.json")
model = load_model()

# rentang fitur
rng = dict(RANGES)
if ranges_df is not None:
    fc, lo, hi = pick(ranges_df, "fitur", "feature"), pick(ranges_df, "min"), pick(ranges_df, "max")
    if fc and lo and hi:
        for _, r in ranges_df.iterrows():
            if r[fc] in rng:
                rng[r[fc]] = (float(r[lo]), float(r[hi]))

n_test = len(preds) if preds is not None else None

# ───────────────────────── HEADER ─────────────────────────
st.markdown(
    f"""<div class="hero"><h1>{TITLE}</h1><p>{SUBTITLE}</p>
    <span class="chip">Random Forest · 100 pohon</span><span class="chip">6 fitur numerik</span>
    <span class="chip">4 kelas kemacetan</span><span class="chip">Split 80 : 20</span>
    <span class="chip">195.714 observasi</span></div>""",
    unsafe_allow_html=True,
)

t1, t2, t3, t4, t5, t6 = st.tabs(
    ["Ringkasan", "Evaluasi Model", "Fitur & Data", "Analisis Prediksi", "Uji Coba Model", "Catatan"]
)

# ───────────────────────── 1. RINGKASAN ─────────────────────────
with t1:
    cols = st.columns(5)
    items = [
        ("Accuracy", fmt(metric(metrics, "accuracy")), "data testing"),
        ("F1-score Macro", fmt(metric(metrics, "f1-score macro", "f1 macro", "f1")), "rata-rata 4 kelas"),
        ("ROC-AUC", fmt(metric(metrics, "roc-auc macro (ovr)", "roc")), "multiclass, OvR"),
        ("Balanced Accuracy", fmt(metric(metrics, "balanced accuracy", "balanced")), "adil antar kelas"),
        ("Log Loss", fmt(metric(metrics, "log loss"), pct=False), "semakin kecil semakin baik"),
    ]
    for c, (a, b, n) in zip(cols, items):
        c.markdown(kpi(a, b, n), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2)
    with left:
        dist = None
        if class_sum is not None:
            lc, cc = pick(class_sum, "label", "kelas", "class"), pick(class_sum, "jumlah", "count")
            if lc and cc:
                dist = class_sum[[lc, cc]].set_axis(["Kelas", "Jumlah"], axis=1)
        if dist is None and sample is not None and pick(sample, "label"):
            dist = sample[pick(sample, "label")].value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
        if dist is not None:
            fig = px.pie(dist, names="Kelas", values="Jumlah", hole=0.6, color="Kelas", color_discrete_map=COLORS,
                         title="Distribusi kelas pada dataset")
            fig.update_traces(textinfo="percent", sort=False)
            show(style(fig, 360))
        else:
            st.info("class_summary.csv tidak ditemukan.")
    with right:
        if train_test is not None:
            mc, tr, te = pick(train_test, "metrik", "metric"), pick(train_test, "train"), pick(train_test, "test")
            if mc and tr and te:
                d = train_test[[mc, tr, te]].set_axis(["Metrik", "Training", "Testing"], axis=1).melt("Metrik")
                fig = px.bar(d, x="Metrik", y="value", color="variable", barmode="group", title="Performa training vs testing",
                             color_discrete_sequence=["#16405C", "#0E8A93"], text_auto=".3f")
                fig.update_yaxes(range=[0.9, 1.01], title=None)
                fig.update_xaxes(title=None)
                fig.update_layout(legend_title=None)
                show(style(fig, 360))

    st.markdown('<div class="panel"><h4>Konfigurasi model</h4>', unsafe_allow_html=True)
    cfg = pd.DataFrame(
        {
            "Komponen": ["Algoritma", "Jumlah pohon", "Kriteria split", "Praproses", "Pembagian data", "Target"],
            "Nilai": ["Random Forest Classifier", "100 (random_state = 42)", "Gini, tanpa batas kedalaman",
                      "Imputasi median (dipelajari dari data training)", "80% training : 20% testing, stratified",
                      "label — Free-flow, Moderate, Heavy, Gridlock"],
        }
    )
    st.dataframe(cfg, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ───────────────────────── 2. EVALUASI ─────────────────────────
with t2:
    a, b = st.columns([1.1, 1])
    with a:
        mode = st.radio("Tampilan confusion matrix", ["Jumlah data", "Proporsi per kelas aktual"], horizontal=True)
        cm = load_cm("confusion_matrix.csv" if mode == "Jumlah data" else "confusion_matrix_normalized.csv")
        if cm is not None:
            txt = cm.round(0).astype(int).astype(str) if mode == "Jumlah data" else (cm * 100).round(2).astype(str) + "%"
            fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index), text=txt.values,
                                       texttemplate="%{text}", colorscale=[[0, "#F2F6FA"], [1, "#16405C"]],
                                       showscale=False))
            fig.update_yaxes(autorange="reversed", title="Aktual")
            fig.update_xaxes(title="Prediksi", side="bottom")
            fig.update_layout(title="Confusion matrix")
            show(style(fig, 430))
        else:
            st.info("File confusion matrix tidak ditemukan.")
    with b:
        if report is not None:
            r = report.copy()
            r = r.rename(columns={r.columns[0]: "Kelas"})
            r_cls = r[r["Kelas"].isin(CLASSES)]
            pc, rc, fc = pick(r, "precision"), pick(r, "recall"), pick(r, "f1")
            if pc and rc and fc and not r_cls.empty:
                d = r_cls.melt("Kelas", [pc, rc, fc], var_name="Metrik", value_name="Skor")
                fig = px.bar(d, x="Kelas", y="Skor", color="Metrik", barmode="group", title="Skor per kelas",
                             color_discrete_sequence=["#16405C", "#0E8A93", "#E3AE22"])
                fig.update_yaxes(range=[0.97, 1.0], title=None)
                fig.update_xaxes(title=None)
                fig.update_layout(legend_title=None)
                show(style(fig, 430))
    if report is not None:
        st.markdown("**Classification report**")
        num = report.select_dtypes("number").columns
        st.dataframe(report.rename(columns={report.columns[0]: "Kelas"}).style.format({c: "{:.4f}" for c in num}),
                     width="stretch", hide_index=True)
    if metrics is not None:
        with st.expander("Seluruh metrik evaluasi"):
            st.dataframe(metrics, width="stretch", hide_index=True)

# ───────────────────────── 3. FITUR & DATA ─────────────────────────
with t3:
    a, b = st.columns([1, 1.2])
    with a:
        if importance is not None:
            fc, vc = pick(importance, "fitur", "feature"), pick(importance, "importance")
            d = importance[[fc, vc]].set_axis(["Fitur", "Importance"], axis=1).sort_values("Importance")
            d["Fitur"] = d["Fitur"].map(lambda x: FEATURES.get(x, (x,))[0])
            fig = px.bar(d, x="Importance", y="Fitur", orientation="h", title="Feature importance",
                         color_discrete_sequence=["#0E8A93"], text_auto=".3f")
            fig.update_yaxes(title=None)
            show(style(fig, 380))
    with b:
        if sample is not None and pick(sample, "label"):
            lab = pick(sample, "label")
            feat = st.selectbox("Distribusi fitur per kelas", list(FEATURES), format_func=lambda x: f"{FEATURES[x][0]} ({FEATURES[x][1]})")
            fig = px.box(sample, x=lab, y=feat, color=lab, color_discrete_map=COLORS, category_orders={lab: CLASSES},
                         points=False)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title=None)
            show(style(fig, 330))

    if sample is not None and pick(sample, "label"):
        lab = pick(sample, "label")
        c1, c2 = st.columns(2)
        with c1:
            x = st.selectbox("Sumbu X", list(FEATURES), 0, format_func=lambda k: FEATURES[k][0], key="sx")
            y = st.selectbox("Sumbu Y", list(FEATURES), 1, format_func=lambda k: FEATURES[k][0], key="sy")
            s = sample.sample(min(4000, len(sample)), random_state=1)
            fig = px.scatter(s, x=x, y=y, color=lab, color_discrete_map=COLORS, category_orders={lab: CLASSES},
                             opacity=0.55, title="Sebaran data (sampel)")
            fig.update_layout(legend_title=None)
            show(style(fig, 390))
        with c2:
            corr = sample[list(FEATURES)].corr()
            names = [FEATURES[k][0] for k in corr.columns]
            fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu_r",
                                       text=corr.round(2).values, texttemplate="%{text}"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Korelasi antarfitur")
            show(style(fig, 470))
        st.markdown("**Rata-rata fitur per kelas**")
        m = sample.groupby(lab)[list(FEATURES)].mean().reindex(CLASSES).round(2)
        m.columns = [FEATURES[k][0] for k in m.columns]
        st.dataframe(m, width="stretch")

# ───────────────────────── 4. ANALISIS PREDIKSI ─────────────────────────
with t4:
    if preds is None:
        st.info("predictions_test.csv tidak ditemukan.")
    else:
        ac, pc = pick(preds, "aktual", "actual", "true"), pick(preds, "prediksi", "pred")
        p = preds.copy()
        p["Status"] = (p[ac] == p[pc]).map({True: "Benar", False: "Salah"})
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi("Data testing", f"{len(p):,}".replace(",", "."), "baris"), unsafe_allow_html=True)
        k2.markdown(kpi("Prediksi benar", f"{(p['Status']=='Benar').sum():,}".replace(",", "."), ""), unsafe_allow_html=True)
        k3.markdown(kpi("Prediksi salah", f"{(p['Status']=='Salah').sum():,}".replace(",", "."), "perlu ditelaah"), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1, 1.2])
        with a:
            err = p[p["Status"] == "Salah"]
            if len(err):
                pairs = (err[ac] + " → " + err[pc]).value_counts().rename_axis("Aktual → Prediksi").reset_index(name="Jumlah")
                fig = px.bar(pairs.sort_values("Jumlah"), x="Jumlah", y="Aktual → Prediksi", orientation="h",
                             title="Pola kesalahan prediksi", color_discrete_sequence=["#C23B3F"])
                fig.update_yaxes(title=None)
                show(style(fig, 400))
        with b:
            st.markdown("**Telusuri hasil prediksi**")
            f1, f2, f3 = st.columns(3)
            fa = f1.multiselect("Kelas aktual", CLASSES)
            fp = f2.multiselect("Kelas prediksi", CLASSES)
            fs = f3.selectbox("Status", ["Semua", "Benar", "Salah"], index=2)
            v = p
            if fa: v = v[v[ac].isin(fa)]
            if fp: v = v[v[pc].isin(fp)]
            if fs != "Semua": v = v[v["Status"] == fs]
            st.caption(f"{len(v):,} baris ditampilkan".replace(",", "."))
            st.dataframe(v.head(1000), width="stretch", hide_index=True, height=320)
            st.download_button("Unduh hasil filter (CSV)", v.to_csv(index=False).encode(), "hasil_filter.csv", "text/csv")

# ───────────────────────── 5. UJI COBA ─────────────────────────
with t5:
    if model is None:
        st.error("Berkas best_model_random_forest.joblib tidak ditemukan di folder output_model/.")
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
        classes = list(model.classes_)
        top = classes[int(proba.argmax())]
        with out:
            st.markdown(
                f"""<div class="result" style="background:{COLORS.get(top,'#16405C')}"><small>Prediksi tingkat kemacetan</small>
                <h2>{top} · {ID_NAME.get(top,'')}</h2><small>Keyakinan model {proba.max()*100:.1f}%</small></div>""",
                unsafe_allow_html=True,
            )
            pdf = pd.DataFrame({"Kelas": classes, "Probabilitas": proba * 100})
            pdf["Kelas"] = pd.Categorical(pdf["Kelas"], CLASSES, ordered=True)
            fig = px.bar(pdf.sort_values("Kelas"), x="Probabilitas", y="Kelas", orientation="h", color="Kelas",
                         color_discrete_map=COLORS, text=pdf.sort_values("Kelas")["Probabilitas"].map("{:.1f}%".format))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(range=[0, 105], title=None)
            fig.update_yaxes(autorange="reversed", title=None)
            show(style(fig, 240))
            if outside:
                st.warning("Di luar rentang data training: " + ", ".join(outside) + ". Interpretasikan dengan hati-hati.")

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
                res["prediksi_kelas"] = model.predict(df[order])
                res["keyakinan_pct"] = (model.predict_proba(df[order]).max(axis=1) * 100).round(2)
                st.dataframe(res.head(500), width="stretch", hide_index=True)
                st.download_button("Unduh hasil prediksi", res.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")

# ───────────────────────── 6. CATATAN ─────────────────────────
with t6:
    st.markdown(
        """<div class="note"><b>Catatan metodologis.</b> Akurasi training mencapai 100% dan testing sekitar 99%. Rata-rata fitur pada
        tiap kelas terpisah sangat rapi, sehingga label kemacetan kemungkinan dibentuk dari aturan atas fitur-fitur ini.
        Skor tinggi menunjukkan model mampu mempelajari pola dataset, bukan bukti bahwa model akurat untuk lalu lintas nyata
        atau ruas jalan baru.</div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("**Status berkas data**")
    files = ["best_model_random_forest.joblib", "metrics.csv", "train_vs_test.csv", "class_summary.csv",
             "classification_report.csv", "confusion_matrix.csv", "confusion_matrix_normalized.csv",
             "feature_importance.csv", "feature_ranges.csv", "dashboard_data_sample.csv", "predictions_test.csv",
             "wrong_predictions.csv", "model_info.json"]
    st.dataframe(pd.DataFrame({"Berkas": files, "Status": ["Tersedia" if (DATA / f).exists() else "Tidak ada" for f in files]}),
                 width="stretch", hide_index=True)
    if info:
        with st.expander("Isi model_info.json"):
            st.json(info)

st.markdown(f'<div class="foot">{FOOTER}</div>', unsafe_allow_html=True)
