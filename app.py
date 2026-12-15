"""
Klasifikasi Iris & Balance Scale dengan Naive Bayes dan KNN (Streamlit)
Perhitungan sama dengan notebook: nbiris, nbbalance, skenario1_1 (KNN Iris), skenario1 (KNN Balance).
Tampilan mengikuti alur notebook regresi: 1 Info dataset -> 9 Kesimpulan.
Jalankan:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Klasifikasi NB & KNN", page_icon="📊", layout="wide")
DATA_DIR = Path(__file__).parent / "data"

# ---------------------------------------------------------------------------
# Konfigurasi (nilai default = nilai yang dipakai di notebook)
# ---------------------------------------------------------------------------
DS = {
    "Iris": dict(
        file="datasetIRIS.xlsx", target_idx=4, feat_idx=(0, 4),
        goal="Mengklasifikasikan spesies bunga iris (setosa / versicolor / virginica) dari ukuran kelopak dan mahkota.",
        who="Membantu botanis / pemula machine learning mengenali spesies bunga secara otomatis.",
        nb=dict(test=0.4, rs=9, example=[8.3, 2.9, 7.3, 1.8]),
        knn=dict(test=0.2, rs=0, example=[6.7, 3.0, 5.2, 2.3], splits=[0.2])),
    "Balance Scale": dict(
        file="balance-scale.csv", target_idx=0, feat_idx=(1, 5),
        goal="Memprediksi arah timbangan: miring kiri (L), kanan (R), atau seimbang (B), dari berat dan jarak beban kiri-kanan.",
        who="Studi kasus klasifikasi dengan kelas tidak seimbang (B hanya 49 dari 625 data).",
        nb=dict(test=0.4, rs=9, example=[1, 1, 1, 5]),
        knn=dict(test=0.2, rs=0, example=[2, 5, 1, 1], splits=[0.2, 0.3, 0.4])),
}
PAGES = ["🏠 Beranda", "Naive Bayes — Iris", "Naive Bayes — Balance Scale",
         "KNN — Iris", "KNN — Balance Scale", "📈 Perbandingan Model"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def read_any(src, name):
    if name.lower().endswith(".csv"):
        return pd.read_csv(src, sep=None, engine="python")
    return pd.read_excel(src)


def get_data(file):
    up = None
    p = DATA_DIR / file
    if not p.exists():
        up = st.file_uploader(f"File `{file}` tidak ditemukan di folder data/. Upload di sini:",
                              type=["csv", "xlsx", "xls"], key=file)
        if up is None:
            return None
        return read_any(up, up.name)
    return read_any(p, p.name)


def split_xy(df, cfg):
    a, b = cfg["feat_idx"]
    feats = list(df.columns[a:b])
    target = df.columns[cfg["target_idx"]]
    X = df[feats].to_numpy(dtype=float)
    y = np.asarray(df[target].astype(str).tolist())
    return feats, target, X, y


def run_model(algo, X, y, test, rs, k=5, scale=False):
    """Persis alur notebook. Scaler di-fit pada seluruh data (seperti notebook KNN)."""
    scaler = MinMaxScaler().fit(X) if scale else None
    Xs = scaler.transform(X) if scaler else X
    xtr, xte, ytr, yte = train_test_split(Xs, y, test_size=test, random_state=rs)
    model = GaussianNB() if algo == "Naive Bayes" else KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(xtr, ytr)
    return dict(model=model, scaler=scaler, xtr=xtr, xte=xte, ytr=ytr, yte=yte, ypred=model.predict(xte))


def knn_k_curve(X, y, test, rs, kmax=20):
    Xs = MinMaxScaler().fit_transform(X)
    xtr, xte, ytr, yte = train_test_split(Xs, y, test_size=test, random_state=rs)
    return [accuracy_score(yte, KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(xtr, ytr).predict(xte))
            for k in range(1, kmax + 1)]


def notebook_defaults(algo, cfg):
    """Akurasi bawaan notebook untuk halaman perbandingan."""
    return cfg["nb"] if algo == "Naive Bayes" else cfg["knn"]


# ---------------------------------------------------------------------------
# Halaman model (alur 1-9 seperti notebook regresi)
# ---------------------------------------------------------------------------
def page_model(algo, dname):
    cfg = DS[dname]
    d = notebook_defaults(algo, cfg)
    st.title(f"Klasifikasi {dname} — {algo}")

    df = get_data(cfg["file"])
    if df is None:
        return
    feats, target, X, y = split_xy(df, cfg)
    classes = sorted(set(y))

    # --- pengaturan di sidebar
    st.sidebar.subheader("Pengaturan model")
    test = st.sidebar.slider("Porsi data test", 0.1, 0.5, float(d["test"]), 0.05)
    rs = int(st.sidebar.number_input("random_state", 0, 9999, d["rs"]))
    k, scale = 5, False
    if algo == "KNN":
        scale = st.sidebar.checkbox("MinMax scaling (feature scaling)", True)
        k = st.sidebar.slider("Jumlah tetangga (K)", 1, 30, 5)
    r = run_model(algo, X, y, test, rs, k, scale)
    acc = accuracy_score(r["yte"], r["ypred"])
    rep = pd.DataFrame(classification_report(r["yte"], r["ypred"], output_dict=True, zero_division=0)).T
    n_tr, n_te = len(r["xtr"]), len(r["xte"])

    # ============ 1
    st.header("1. Informasi dan Karakteristik Dataset")
    st.markdown(f"**Apa yang mau diprediksi?** {cfg['goal']}  \n"
                f"**Jenis masalah?** Klasifikasi (target `{target}` berupa kategori)  \n"
                f"**Tujuan?** {cfg['who']}")
    st.write(f"Dataset: `{cfg['file']}` — **{df.shape[0]} baris × {df.shape[1]} kolom**")
    st.dataframe(df, height=250, width="stretch")
    a, b = st.columns(2)
    a.write("**describe()** — ringkasan statistik")
    a.dataframe(df[feats].describe().T, width="stretch")
    b.write("**info()** — tipe data & data kosong")
    b.dataframe(pd.DataFrame({"kolom": df.columns, "non-null": df.notna().sum().values,
                              "dtype": df.dtypes.astype(str).values}), hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Nilai kosong", int(df.isna().sum().sum()))
    c2.metric("Baris duplikat", int(df.duplicated().sum()))
    c3.metric("Jumlah kelas", len(classes))
    st.write(f"**value_counts() kolom `{target}`**")
    vc = df[target].value_counts()
    a, b = st.columns([1, 2]); a.dataframe(vc); b.bar_chart(vc)
    with st.expander("Kode notebook"):
        st.code(f"df = pd.read_{'csv' if cfg['file'].endswith('csv') else 'excel'}('{cfg['file']}')\n"
                f"df.info()\ndf['{target}'].value_counts()", "python")

    # ============ 2
    st.header("2. Penentuan Variabel X dan y")
    st.markdown(f"y = `{target}` (yang diprediksi) = dependen  \n"
                f"X = {', '.join(f'`{f}`' for f in feats)} = independen  \n"
                f"Karena y berupa kategori, kasus ini **klasifikasi** (bukan regresi).")
    a, b = st.columns(2)
    a.write(f"**X** — shape {X.shape}"); a.dataframe(pd.DataFrame(X[:8], columns=feats), width="stretch")
    b.write(f"**y** — shape {y.shape}"); b.dataframe(pd.DataFrame({target: y[:8]}), width="stretch")
    with st.expander("Kode notebook"):
        a_, b_ = cfg["feat_idx"]
        st.code(f"X = df.iloc[:, {a_}:{b_}].values\ny = df.iloc[:, {cfg['target_idx']}].values", "python")

    # ============ 3
    st.header("3. Hasil Eksplorasi Data dan Visualisasi")
    st.write("**Rata-rata tiap fitur per kelas**")
    st.dataframe(df.groupby(target)[feats].mean().round(3), width="stretch")
    a, b = st.columns(2)
    fx = a.selectbox("Fitur sumbu X", feats, 0); fy = b.selectbox("Fitur sumbu Y", feats, min(2, len(feats) - 1))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    jit = 0.12 if dname == "Balance Scale" else 0.0
    rng = np.random.default_rng(0)
    for cl in classes:
        m = y == cl
        ax.scatter(df[fx][m] + rng.normal(0, jit, m.sum()), df[fy][m] + rng.normal(0, jit, m.sum()),
                   label=cl, alpha=.65)
    ax.set(xlabel=fx, ylabel=fy, title=f"{fx} vs {fy}"); ax.legend()
    st.pyplot(fig)
    st.caption("Pada Balance Scale nilai fitur berupa bilangan bulat 1–5, sehingga titik diberi sedikit jitter agar tidak menumpuk.")

    # ============ 4
    st.header(f"4. Implementasi Model {algo}")
    st.markdown(f"Data dibagi 2:  \n- Data train = {(1 - test) * 100:.0f}% (**{n_tr}** data) = melatih model  \n"
                f"- Data test = {test * 100:.0f}% (**{n_te}** data) = menguji model  \n"
                f"`random_state = {rs}` = acakan dikunci supaya hasil selalu sama.")
    if algo == "Naive Bayes":
        st.write("Model **GaussianNB** mempelajari rata-rata (θ) dan varians tiap fitur untuk setiap kelas, "
                 "lalu memakai teorema Bayes untuk memilih kelas dengan probabilitas tertinggi.")
        m = r["model"]
        a, b = st.columns(2)
        a.write("**Rata-rata fitur per kelas (theta_)**")
        a.dataframe(pd.DataFrame(m.theta_, index=m.classes_, columns=feats).round(4), width="stretch")
        b.write("**Varians fitur per kelas (var_)**")
        b.dataframe(pd.DataFrame(m.var_, index=m.classes_, columns=feats).round(4), width="stretch")
        st.write("**Prior kelas:**", {c: round(float(p), 4) for c, p in zip(m.classes_, m.class_prior_)})
        code = ("x_train, x_test, y_train, y_test = train_test_split(X, y, "
                f"test_size={test}, random_state={rs})\nnb_clf = GaussianNB()\nnb_clf.fit(x_train, y_train)")
    else:
        st.write(f"Model **KNN** memilih kelas mayoritas dari **K = {k}** tetangga terdekat "
                 f"(jarak Euclidean). Fitur diskalakan dengan **MinMaxScaler** (0–1) agar semua fitur sama pentingnya."
                 if scale else f"Model **KNN** dengan K = {k}, jarak Euclidean, **tanpa** scaling.")
        code = ("scaler = MinMaxScaler()\nx = scaler.fit_transform(x)\n" if scale else "") + \
               (f"x_train, x_test, y_train, y_test = train_test_split(x, y, test_size={test}, random_state={rs})\n"
                f"knn = KNeighborsClassifier(n_neighbors={k}, metric='euclidean').fit(x_train, y_train)")
    with st.expander("Kode notebook"):
        st.code(code, "python")

    # ============ 5
    st.header("5. Hasil Prediksi Model")
    st.write(f"Setelah dilatih, model menebak **{n_te}** data test dengan `predict`.")
    cmp = pd.DataFrame({"Actual": r["yte"], "Predicted": r["ypred"]})
    cmp["Benar?"] = np.where(cmp.Actual == cmp.Predicted, "✅", "❌")
    st.dataframe(cmp.head(20), width="stretch")
    st.subheader("Coba data baru")
    cols = st.columns(len(feats)); vals = []
    for i, f in enumerate(feats):
        vals.append(cols[i].number_input(f, value=float(d["example"][i]),
                                         step=1.0 if dname == "Balance Scale" else 0.1,
                                         help=f"min {df[f].min()} · max {df[f].max()}"))
    x_new = np.array([vals])
    x_new_in = r["scaler"].transform(x_new) if r["scaler"] else x_new
    pred = r["model"].predict(x_new_in)[0]
    st.success(f"Hasil prediksi data baru {vals}: **{pred}**")
    proba = pd.Series(r["model"].predict_proba(x_new_in)[0], index=r["model"].classes_, name="probabilitas")
    st.bar_chart(proba)
    out = [f for f, v in zip(feats, vals) if not (df[f].min() <= v <= df[f].max())]
    if out:
        st.warning("Nilai di luar rentang data latih: " + ", ".join(out))

    # ============ 6
    st.header("6. Nilai Akurasi, Precision, Recall, dan F1-score")
    st.markdown("- **Accuracy** = persentase tebakan benar dari seluruh data test  \n"
                "- **Precision** = dari semua tebakan suatu kelas, berapa yang benar  \n"
                "- **Recall** = dari semua data asli suatu kelas, berapa yang berhasil ditebak  \n"
                "- **F1-score** = rata-rata harmonik precision dan recall")
    st.metric("Accuracy", f"{acc:.4f}")
    st.dataframe(rep.round(3), width="stretch")
    with st.expander("Kode notebook"):
        st.code("print('Accuracy:', metrics.accuracy_score(y_test, y_pred))\n"
                "print(metrics.classification_report(y_test, y_pred))", "python")

    # ============ 7
    st.header("7. Visualisasi Evaluasi")
    a, b = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(r["yte"], r["ypred"], ax=ax, colorbar=False)
    a.write("**Confusion matrix** (baris = aktual, kolom = prediksi)"); a.pyplot(fig)
    if algo == "KNN":
        sc = d["splits"] if test not in d["splits"] else d["splits"]
        sel = b.multiselect("Skenario porsi test untuk mencari K terbaik", [0.2, 0.3, 0.4],
                            default=sc, format_func=lambda t: f"{round((1 - t) * 100)}:{round(t * 100)}")
        if sel:
            res = {f"{round((1 - t) * 100)}:{round(t * 100)}": knn_k_curve(X, y, t, rs) for t in sel}
            rek = pd.DataFrame(res, index=pd.Index(range(1, 21), name="K"))
            fig, ax = plt.subplots(figsize=(6, 4))
            for c in rek: ax.plot(rek.index, rek[c], marker="o", label=c)
            ax.set(xlabel="Nilai K", ylabel="Akurasi", title="Akurasi KNN vs K"); ax.grid(True); ax.legend()
            ax.set_xticks(range(1, 21, 2))
            b.pyplot(fig)
            st.write("**Rekapitulasi K terbaik**")
            st.dataframe(pd.DataFrame({"K terbaik": rek.idxmax(), "Akurasi": rek.max().round(4)}), width="stretch")
            with st.expander("Tabel akurasi semua K"):
                st.dataframe(rek.round(4), width="stretch")
    else:
        b.write("**Distribusi kelas data test**")
        b.bar_chart(pd.Series(r["yte"]).value_counts())

    # ============ 8
    st.header("8. Interpretasi Hasil Evaluasi")
    per = rep.loc[[c for c in classes if c in rep.index]]
    weak = per[per["recall"] < 0.5]
    lines = [f"Akurasi **{acc * 100:.2f}%** — dari {n_te} data test, **{int(round(acc * n_te))}** ditebak benar."]
    best_c, worst_c = per["recall"].idxmax(), per["recall"].idxmin()
    lines.append(f"Kelas paling mudah dikenali: **{best_c}** (recall {per.loc[best_c, 'recall']:.2f}); "
                 f"paling sulit: **{worst_c}** (recall {per.loc[worst_c, 'recall']:.2f}).")
    for c in weak.index:
        sup = int(per.loc[c, "support"])
        lines.append(f"Kelas **{c}** hanya punya {sup} data di data test (kelas minoritas), sehingga model hampir "
                     f"tidak pernah menebaknya — inilah sebab accuracy tinggi belum tentu berarti semua kelas terkenali. "
                     f"Perhatikan juga macro avg ({rep.loc['macro avg', 'f1-score']:.2f}) dibanding weighted avg "
                     f"({rep.loc['weighted avg', 'f1-score']:.2f}).")
    if not len(weak):
        lines.append(f"Macro avg F1 = {rep.loc['macro avg', 'f1-score']:.2f}, menunjukkan performa merata antar kelas.")
    st.markdown("\n".join(f"- {l}" for l in lines))

    # ============ 9
    st.header("9. Kesimpulan")
    verdict = "sangat baik" if acc >= .95 else "baik" if acc >= .85 else "cukup" if acc >= .7 else "kurang"
    knn_txt = f" dengan K = {k}" + (" dan MinMax scaling" if scale else "") if algo == "KNN" else ""
    st.markdown(f"1. Kasus ini **klasifikasi** {len(classes)} kelas: {', '.join(classes)}, memakai {len(feats)} fitur.\n"
                f"2. Model **{algo}**{knn_txt} dengan split {(1 - test) * 100:.0f}:{test * 100:.0f} menghasilkan "
                f"akurasi **{acc * 100:.2f}%** — performanya **{verdict}**.\n"
                f"3. Hasil akan berubah bila porsi test, `random_state`, atau (untuk KNN) nilai K diubah di sidebar.")


# ---------------------------------------------------------------------------
# Beranda & Perbandingan
# ---------------------------------------------------------------------------
def page_home():
    st.title("📊 Klasifikasi Iris & Balance Scale")
    st.write("Aplikasi web (Streamlit) dari notebook **Naive Bayes** dan **KNN**. Setiap halaman mengikuti "
             "alur yang sama seperti notebook regresi: **1** Info dataset → **2** Variabel X & y → "
             "**3** Eksplorasi → **4** Implementasi model → **5** Prediksi → **6** Metrik → "
             "**7** Visualisasi → **8** Interpretasi → **9** Kesimpulan.")
    st.dataframe(pd.DataFrame([
        ["Naive Bayes — Iris", "GaussianNB", "60:40, rs=9", "nbiris.ipynb"],
        ["Naive Bayes — Balance Scale", "GaussianNB", "60:40, rs=9", "nbbalance.ipynb"],
        ["KNN — Iris", "KNN + MinMaxScaler, K=5", "80:20, rs=0", "skenario1_1.ipynb"],
        ["KNN — Balance Scale", "KNN + MinMaxScaler, K=5", "80:20 / 70:30 / 60:40, rs=0", "skenario1.ipynb"],
    ], columns=["Halaman", "Model", "Split", "Notebook"]), hide_index=True, width="stretch")
    st.info("Pilih halaman di sidebar. Parameter (porsi test, random_state, K) bisa diubah langsung.")


def page_compare():
    st.title("📈 Perbandingan Model")
    rows = []
    for dn, cfg in DS.items():
        df = get_data(cfg["file"])
        if df is None:
            return
        _, _, X, y = split_xy(df, cfg)
        for algo in ["Naive Bayes", "KNN"]:
            d = notebook_defaults(algo, cfg)
            r = run_model(algo, X, y, d["test"], d["rs"], 5, algo == "KNN")
            rows.append([dn, algo, f"{round((1 - d['test']) * 100)}:{round(d['test'] * 100)}",
                         accuracy_score(r["yte"], r["ypred"])])
    t = pd.DataFrame(rows, columns=["Dataset", "Model", "Split", "Akurasi"])
    st.write("Akurasi dengan pengaturan default notebook (KNN memakai K=5).")
    st.dataframe(t.round(4), hide_index=True, width="stretch")
    st.bar_chart(t.pivot(index="Dataset", columns="Model", values="Akurasi"))
    st.caption("Catatan: split dan random_state default berbeda antara NB (60:40) dan KNN (80:20), "
               "jadi bandingkan dengan hati-hati. Ubah keduanya di halaman masing-masing agar setara.")


choice = st.sidebar.radio("Navigasi", PAGES)
if choice == PAGES[0]: page_home()
elif choice == PAGES[-1]: page_compare()
else:
    a, d = choice.split(" — ")
    page_model(a, d)
