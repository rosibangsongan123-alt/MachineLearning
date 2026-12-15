import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Web Klasifikasi KNN - Dataset Iris",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inisialisasi state agar Nilai K (Manual) selalu aktif & tidak pernah terkunci
if "gunakan_k_terbaik" not in st.session_state:
    st.session_state.gunakan_k_terbaik = False
if "nilai_k_manual" not in st.session_state:
    st.session_state.nilai_k_manual = 5

def on_manual_k_change():
    st.session_state.gunakan_k_terbaik = False

# Custom CSS untuk gaya visual
st.markdown("""
    <style>
    .stApp {
        background-color: #F8FAFC;
    }
    .main-title {
        font-size: 28px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 2px;
    }
    .sub-title {
        font-size: 14px;
        color: #64748B;
        margin-bottom: 20px;
    }
    .section-header {
        font-size: 16px;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 12px;
    }
    .metric-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
    }
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #22C55E;
    }
    .prediction-card {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 16px;
        margin-top: 10px;
    }
    .prediction-title {
        font-weight: 700;
        color: #15803D;
        font-size: 16px;
    }
    .prediction-sub {
        color: #166534;
        font-size: 13px;
    }
    </style>
""", unsafe_allow_html=True)

# --- LOAD DATASET IRIS (150 BARIS) ---
@st.cache_data
def load_iris_data():
    try:
        df = pd.read_excel('datasetIRIS.xlsx')
    except Exception:
        from sklearn.datasets import load_iris
        iris = load_iris()
        df = pd.DataFrame(
            iris.data,
            columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
        )
        target_map = {0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'}
        df['Species'] = [target_map[t] for t in iris.target]
    return df

df_full = load_iris_data()

# Acak 150 baris dataset secara konsisten:
# - 100 baris pertama untuk pool Train & Test (maksimal 100)
# - 50 baris sisanya untuk tambahan Data Baru / Prediksi (Uji) pada Evaluasi Model
df_shuffled = df_full.sample(frac=1.0, random_state=42).reset_index(drop=True)
df_pool = df_shuffled.iloc[:100].reset_index(drop=True)
df_extra = df_shuffled.iloc[100:].reset_index(drop=True)

# --- SIDEBAR: PANEL KONTROL ---
with st.sidebar:
    st.title("Panel Kontrol")
    st.divider()

    st.markdown("### 📥 INPUT DATA (Manual)")

    # 1. Input Manual Jumlah Data Train
    train_size = st.number_input(
        "Jumlah Data Train (Latih)",
        min_value=10,
        max_value=95,
        value=80,
        step=1,
        help="Masukkan jumlah data latih (10 - 95)"
    )

    # Batas maksimal Data Test agar Train + Test maksimal 100
    maks_test = 100 - int(train_size)

    # 2. Input Manual Jumlah Data Test
    test_size = st.number_input(
        "Jumlah Data Test (Uji)",
        min_value=5,
        max_value=maks_test,
        value=min(20, maks_test),
        step=1,
        help=f"Masukkan jumlah data uji (maksimal {maks_test} agar Train + Test ≤ 100)"
    )

    # 3. Pencarian Nilai K Terbaik (Grid Search)
    batas_k = st.number_input(
        "Batas Pencarian Nilai K Terbaik (1 - Max K)",
        min_value=2,
        max_value=int(train_size),
        value=min(20, int(train_size)),
        step=1,
        help="Sistem akan menguji nilai K dari 1 sampai batas ini untuk menemukan K dengan akurasi tertinggi"
    )
    slot_hasil_k_terbaik = st.empty()
    gunakan_k_terbaik = st.checkbox(
        "Otomatis Gunakan Nilai K Terbaik",
        key="gunakan_k_terbaik",
        help="Centang jika ingin model otomatis memakai nilai K terbaik hasil pencarian"
    )

    # 4. Input Manual Data Baru / Prediksi (Uji)
    jumlah_uji_baru = st.number_input(
        "Data Baru / Prediksi (Uji)",
        min_value=0,
        max_value=len(df_extra),
        value=10,
        step=1,
        help="Tambahan sampel uji untuk evaluasi model (0 - 50)"
    )

    total_train_test = int(train_size) + int(test_size)
    total_eval = int(test_size) + int(jumlah_uji_baru)
    st.caption(
        f"Train + Test: {total_train_test}/100 | "
        f"Total Evaluasi: {total_eval} sampel ({int(test_size)} Test + {int(jumlah_uji_baru)} Uji Baru)"
    )
    st.divider()

    st.markdown("### ⚙️ PARAMETER KNN")

    # Pastikan nilai K manual tidak melebihi jumlah data train
    if st.session_state.nilai_k_manual > int(train_size):
        st.session_state.nilai_k_manual = int(train_size)

    # Kotak Nilai K (Manual) selalu aktif dan bisa diklik kapan saja
    nilai_k_manual = st.number_input(
        "Nilai K (Manual)",
        min_value=1,
        max_value=int(train_size),
        step=1,
        key="nilai_k_manual",
        on_change=on_manual_k_change,
        help="Ketik angka K secara manual (1 sampai jumlah Data Train)"
    )

    metrik = st.selectbox(
        "Metrik",
        options=["Euclidean Distance", "Manhattan Distance"],
        index=0
    )

    normalisasi = st.checkbox(
        "Normalisasi Fitur (MinMaxScaler)",
        value=True
    )

    btn_latih = st.button("Jalankan Perhitungan KNN", type="primary", use_container_width=True)

# --- KONVERSI KE NUMPY ARRAY MURNI (BEBAS ERROR PYARROW) ---
X_pool = df_pool[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].to_numpy(dtype=float)
y_pool = df_pool['Species'].astype(str).to_numpy()

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_pool, y_pool,
        train_size=int(train_size),
        test_size=int(test_size),
        random_state=42,
        stratify=y_pool
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X_pool, y_pool,
        train_size=int(train_size),
        test_size=int(test_size),
        random_state=42
    )

# Gabungkan Data Test + Data Baru / Prediksi (Uji) untuk Evaluasi Model
if int(jumlah_uji_baru) > 0:
    X_uji_tambahan = df_extra[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].iloc[:int(jumlah_uji_baru)].to_numpy(dtype=float)
    y_uji_tambahan = df_extra['Species'].astype(str).iloc[:int(jumlah_uji_baru)].to_numpy()
    X_eval = np.vstack([X_test, X_uji_tambahan])
    y_eval = np.concatenate([y_test, y_uji_tambahan])
else:
    X_eval = X_test
    y_eval = y_test

# Normalisasi fitur
scaler = MinMaxScaler()
if normalisasi:
    X_train_scaled = scaler.fit_transform(X_train)
    X_eval_scaled = scaler.transform(X_eval)
else:
    X_train_scaled = X_train
    X_eval_scaled = X_eval

# --- PROSES MENCARI NILAI K TERBAIK (GRID SEARCH 1 .. BATAS_K) ---
metric_param = 'euclidean' if metrik == "Euclidean Distance" else 'manhattan'
max_k_search = min(int(batas_k), len(X_train))
k_values = list(range(1, max_k_search + 1))
accuracies = []

for k_val in k_values:
    test_knn = KNeighborsClassifier(n_neighbors=k_val, metric=metric_param)
    test_knn.fit(X_train_scaled, y_train)
    accuracies.append(accuracy_score(y_eval, test_knn.predict(X_eval_scaled)) * 100.0)

idx_terbaik = int(np.argmax(accuracies))
k_terbaik = k_values[idx_terbaik]
akurasi_terbaik = accuracies[idx_terbaik]

# Tampilkan hasil K Terbaik langsung di sidebar tepat di atas Data Baru
slot_hasil_k_terbaik.success(
    f"🏆 Nilai K Terbaik (1–{max_k_search}): **K = {k_terbaik}** (Akurasi: **{akurasi_terbaik:.1f}%**)"
)

# Tentukan nilai K yang dipakai model utama
if gunakan_k_terbaik:
    k_efektif = k_terbaik
else:
    k_efektif = min(int(nilai_k_manual), len(X_train))

# Latih Model KNN Utama
knn = KNeighborsClassifier(n_neighbors=k_efektif, metric=metric_param)
knn.fit(X_train_scaled, y_train)

# --- HALAMAN UTAMA ---
st.markdown('<div class="main-title">Aplikasi Klasifikasi KNN - Dataset Iris</div>', unsafe_allow_html=True)
mode_k_label = f"K Terbaik = {k_efektif}" if gunakan_k_terbaik else f"K Manual = {k_efektif}"
st.markdown(
    f'<div class="sub-title">Prediksi Spesies Bunga Iris Menggunakan Perhitungan K-Nearest Neighbors ({mode_k_label})</div>',
    unsafe_allow_html=True
)

# --- SECTION 1: MASUKKAN DATA BUNGA BARU & HASIL PREDIKSI ---
with st.container(border=True):
    st.markdown('<div class="section-header">1. Masukkan Data Bunga Baru & Hasil Prediksi</div>', unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns([2, 2, 2, 2, 1.5])
    with col1:
        sl = st.number_input("Sepal Length (cm)", min_value=0.1, max_value=15.0, value=6.7, step=0.1)
    with col2:
        sw = st.number_input("Sepal Width (cm)", min_value=0.1, max_value=15.0, value=3.0, step=0.1)
    with col3:
        pl = st.number_input("Petal Length (cm)", min_value=0.1, max_value=15.0, value=5.2, step=0.1)
    with col4:
        pw = st.number_input("Petal Width (cm)", min_value=0.1, max_value=15.0, value=2.3, step=0.1)
    with col5:
        st.write("")
        st.write("")
        btn_prediksi = st.button("Hitung & Prediksi", type="primary", use_container_width=True)

    new_sample = np.array([[sl, sw, pl, pw]], dtype=float)
    new_sample_scaled = scaler.transform(new_sample) if normalisasi else new_sample

    pred_class = knn.predict(new_sample_scaled)[0]
    distances, indices = knn.kneighbors(new_sample_scaled)

    neighbors_classes = y_train[indices[0]]
    vote_count = int(np.sum(neighbors_classes == pred_class))
    vote_percentage = int((vote_count / k_efektif) * 100)

    st.markdown(f"""
    <div class="prediction-card">
        <div class="prediction-title">✅ HASIL PREDIKSI: {pred_class}</div>
        <div class="prediction-sub">Voting Mayoritas: {vote_count} dari {k_efektif} tetangga terdekat ({vote_percentage}% {pred_class})</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# --- SECTION 2 & 3: VISUALISASI & PERHITUNGAN TETANGGA TERDEKAT ---
col_left, col_right = st.columns([1.1, 1.0])

with col_left:
    with st.container(border=True):
        st.markdown(
            f'<div class="section-header">2. Visualisasi Fitur & {k_efektif} Tetangga Terdekat (Petal Length vs Petal Width)</div>',
            unsafe_allow_html=True
        )

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        colors = {
            'Iris-setosa': '#3B82F6',
            'Iris-versicolor': '#10B981',
            'Iris-virginica': '#F59E0B'
        }

        for label, group in df_pool.groupby('Species'):
            ax.scatter(
                group['PetalLengthCm'],
                group['PetalWidthCm'],
                label=label,
                color=colors.get(label, '#64748B'),
                alpha=0.8,
                edgecolors='w',
                s=45
            )

        ax.scatter(pl, pw, color='red', marker='*', s=200, label='Data Baru', zorder=5)

        furthest_neighbor_idx = indices[0][-1]
        radius_pl = abs(X_train[furthest_neighbor_idx, 2] - pl)
        radius_pw = abs(X_train[furthest_neighbor_idx, 3] - pw)
        radius = max(float(np.sqrt(radius_pl**2 + radius_pw**2)), 0.15)

        circle = plt.Circle(
            (pl, pw),
            radius,
            color='#EF4444',
            fill=False,
            linestyle='--',
            linewidth=1.5,
            label=f'K={k_efektif} Tetangga Terdekat'
        )
        ax.add_patch(circle)

        ax.set_xlabel("Petal Length (cm)", fontsize=10)
        ax.set_ylabel("Petal Width (cm)", fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.6)

        st.pyplot(fig)

with col_right:
    with st.container(border=True):
        st.markdown(
            f'<div class="section-header">3. Perhitungan {k_efektif} Tetangga Terdekat ({metrik})</div>',
            unsafe_allow_html=True
        )

        rank_list = list(range(1, k_efektif + 1))
        rows_list = [f"#{idx}" for idx in indices[0]]
        species_list = neighbors_classes.tolist()
        dist_list = [f"{d:.4f}" for d in distances[0]]
        features_list = [
            f"({X_train[idx, 0]:.1f}, {X_train[idx, 1]:.1f}, {X_train[idx, 2]:.1f}, {X_train[idx, 3]:.1f})"
            for idx in indices[0]
        ]

        df_neighbors = pd.DataFrame({
            "Rank": rank_list,
            "No. Baris": rows_list,
            "Spesies": species_list,
            "Jarak": dist_list,
            "Fitur (SL, SW, PL, PW)": features_list
        })

        st.dataframe(df_neighbors, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div style="background-color: #F8FAFC; padding: 10px; border-radius: 6px; border-left: 4px solid #3B82F6; font-size: 13px; font-weight: 500; color: #334155;">
            Hasil Voting: {vote_count} {pred_class} → Terpilih {pred_class}
        </div>
        """, unsafe_allow_html=True)

st.write("")

# --- SECTION 4: EVALUASI MODEL ---
with st.container(border=True):
    st.markdown(
        f'<div class="section-header">4. Evaluasi Model pada Data Uji ({total_eval} Sampel: {int(test_size)} Test + {int(jumlah_uji_baru)} Uji Baru)</div>',
        unsafe_allow_html=True
    )

    col_eval1, col_eval2, col_eval3 = st.columns([1, 1.2, 1.5])

    y_eval_pred = knn.predict(X_eval_scaled)
    acc_sistem = accuracy_score(y_eval, y_eval_pred) * 100.0
    correct_count = int(np.sum(y_eval == y_eval_pred))

    with col_eval1:
        st.markdown(f"""
        <div class="metric-box">
            <div style="font-size: 14px; color: #64748B; font-weight: 500; margin-bottom: 5px;">Akurasi Pengujian (K={k_efektif}):</div>
            <div class="metric-value">{acc_sistem:.1f}%</div>
            <div style="font-size: 13px; color: #475569; margin-top: 5px;">
                {correct_count} dari {total_eval} Sampel Terprediksi Benar<br>
                <span style="color: #15803D; font-weight: 600;">K Terbaik: K = {k_terbaik} ({akurasi_terbaik:.1f}%)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_eval2:
        st.markdown(
            f"<div style='font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 5px;'>Confusion Matrix (Total: {total_eval} Sampel)</div>",
            unsafe_allow_html=True
        )
        all_classes = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
        cm = confusion_matrix(y_eval, y_eval_pred, labels=all_classes)
        df_cm = pd.DataFrame(cm, index=all_classes, columns=all_classes)
        st.dataframe(df_cm, use_container_width=True)

    with col_eval3:
        st.markdown(
            f"<div style='font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 5px;'>Akurasi vs Nilai K (1–{max_k_search}) | K Terbaik = {k_terbaik}</div>",
            unsafe_allow_html=True
        )

        fig_k, ax_k = plt.subplots(figsize=(6, 2.5))
        ax_k.plot(k_values, accuracies, marker='o', color='#3B82F6', linewidth=2, markersize=4, label='Akurasi')
        ax_k.scatter([k_terbaik], [akurasi_terbaik], color='#16A34A', s=90, zorder=5, label=f'K Terbaik (K={k_terbaik})')
        ax_k.axvline(x=k_efektif, color='#EF4444', linestyle='--', alpha=0.7, label=f'K Aktif (K={k_efektif})')
        ax_k.set_ylim(0, 105)
        step_ticks = 2 if max_k_search > 10 else 1
        ax_k.set_xticks(range(1, max_k_search + 1, step_ticks))
        ax_k.set_xlabel("Nilai K", fontsize=8)
        ax_k.set_ylabel("Akurasi (%)", fontsize=8)
        ax_k.legend(fontsize=7, loc='lower right')
        ax_k.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig_k)