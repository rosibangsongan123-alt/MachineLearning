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

# --- LOAD DATASET IRIS ---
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

# Ambil 100 sampel agar total Train + Test maksimal 100
df_iris = df_full.sample(n=100, random_state=42).reset_index(drop=True)

# --- SIDEBAR: PANEL KONTROL (SEMUA INPUT AKTIF) ---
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

    # Batas maksimal Data Test agar Train + Test tidak melebihi 100
    maks_test = 100 - int(train_size)

    # 2. Input Manual Jumlah Data Test
    test_size = st.number_input(
        "Jumlah Data Test (Uji)",
        min_value=5,
        max_value=maks_test,
        value=min(20, maks_test),
        step=1,
        help=f"Masukkan jumlah data uji (maksimal {maks_test} agar total tidak lebih dari 100)"
    )

    # 3. Input Manual Jumlah Data Baru / Prediksi
    jumlah_uji_baru = st.number_input(
        "Data Baru / Prediksi (Uji)",
        min_value=1,
        max_value=10,
        value=1,
        step=1,
        help="Jumlah sampel bunga baru yang ingin diprediksi (1 - 10)"
    )

    total_pakai = int(train_size) + int(test_size)
    st.caption(f"Total dipakai: {total_pakai} dari 100 sampel (Sisa: {100 - total_pakai})")
    st.divider()

    st.markdown("### ⚙️ PARAMETER KNN")

    nilai_k = st.number_input(
        "Nilai K (Manual)",
        min_value=1,
        max_value=int(train_size),
        value=min(5, int(train_size)),
        step=1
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
X = df_iris[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].to_numpy(dtype=float)
y = df_iris['Species'].astype(str).to_numpy()

# Split data dengan pengaman stratify
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        train_size=int(train_size),
        test_size=int(test_size),
        random_state=42,
        stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        train_size=int(train_size),
        test_size=int(test_size),
        random_state=42
    )

# Normalisasi fitur
scaler = MinMaxScaler()
if normalisasi:
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
else:
    X_train_scaled = X_train
    X_test_scaled = X_test

# Latih Model KNN
k_efektif = min(int(nilai_k), len(X_train))
metric_param = 'euclidean' if metrik == "Euclidean Distance" else 'manhattan'
knn = KNeighborsClassifier(n_neighbors=k_efektif, metric=metric_param)
knn.fit(X_train_scaled, y_train)

# --- HALAMAN UTAMA ---
st.markdown('<div class="main-title">Aplikasi Klasifikasi KNN - Dataset Iris</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-title">Prediksi Spesies Bunga Iris Menggunakan Perhitungan K-Nearest Neighbors (K = {k_efektif}) - Data Manual</div>',
    unsafe_allow_html=True
)

# --- SECTION 1: MASUKKAN DATA BUNGA BARU & HASIL PREDIKSI ---
with st.container(border=True):
    st.markdown('<div class="section-header">1. Masukkan Data Bunga Baru & Hasil Prediksi</div>', unsafe_allow_html=True)

    if int(jumlah_uji_baru) == 1:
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

        sampel_input = np.array([[sl, sw, pl, pw]], dtype=float)
    else:
        st.caption(f"Edit angka pada {int(jumlah_uji_baru)} baris data baru di bawah ini:")
        contoh_baris = [
            [6.7, 3.0, 5.2, 2.3],
            [5.1, 3.5, 1.4, 0.2],
            [5.9, 3.0, 4.2, 1.5],
            [6.3, 2.9, 5.6, 1.8],
            [4.9, 3.1, 1.5, 0.1],
            [6.1, 2.8, 4.7, 1.2],
            [7.2, 3.6, 6.1, 2.5],
            [5.4, 3.9, 1.7, 0.4],
            [5.7, 2.8, 4.1, 1.3],
            [6.5, 3.0, 5.8, 2.2],
        ]
        df_baru_default = pd.DataFrame(
            contoh_baris[:int(jumlah_uji_baru)],
            columns=['Sepal Length (cm)', 'Sepal Width (cm)', 'Petal Length (cm)', 'Petal Width (cm)']
        )
        df_baru_edit = st.data_editor(df_baru_default, use_container_width=True, hide_index=True)
        sampel_input = df_baru_edit.fillna(0.0).to_numpy(dtype=float)

    sampel_scaled = scaler.transform(sampel_input) if normalisasi else sampel_input
    pred_classes = knn.predict(sampel_scaled)
    distances, indices = knn.kneighbors(sampel_scaled)

    # Fokus detail untuk sampel pertama (atau satu-satunya sampel)
    sl, sw, pl, pw = sampel_input[0]
    pred_class = pred_classes[0]
    neighbors_classes = y_train[indices[0]]
    vote_count = int(np.sum(neighbors_classes == pred_class))
    vote_percentage = int((vote_count / k_efektif) * 100)

    if int(jumlah_uji_baru) == 1:
        st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-title">✅ HASIL PREDIKSI: {pred_class}</div>
            <div class="prediction-sub">Voting Mayoritas: {vote_count} dari {k_efektif} tetangga terdekat ({vote_percentage}% {pred_class})</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df_hasil_multi = pd.DataFrame({
            "Sampel Ke-": range(1, int(jumlah_uji_baru) + 1),
            "Sepal Length": sampel_input[:, 0],
            "Sepal Width": sampel_input[:, 1],
            "Petal Length": sampel_input[:, 2],
            "Petal Width": sampel_input[:, 3],
            "Hasil Prediksi Spesies": pred_classes
        })
        st.success(f"Berhasil memprediksi {int(jumlah_uji_baru)} data baru:")
        st.dataframe(df_hasil_multi, use_container_width=True, hide_index=True)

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

        for label, group in df_iris.groupby('Species'):
            ax.scatter(
                group['PetalLengthCm'],
                group['PetalWidthCm'],
                label=label,
                color=colors.get(label, '#64748B'),
                alpha=0.8,
                edgecolors='w',
                s=45
            )

        ax.scatter(pl, pw, color='red', marker='*', s=200, label='Data Baru #1', zorder=5)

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
            Hasil Voting (Sampel #1): {vote_count} {pred_class} → Terpilih {pred_class}
        </div>
        """, unsafe_allow_html=True)

st.write("")

# --- SECTION 4: EVALUASI MODEL PADA DATA UJI ---
with st.container(border=True):
    st.markdown(
        f'<div class="section-header">4. Evaluasi Model pada Data Uji ({int(test_size)} Sampel)</div>',
        unsafe_allow_html=True
    )

    col_eval1, col_eval2, col_eval3 = st.columns([1, 1.2, 1.5])

    y_test_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_test_pred)
    correct_count = int(np.sum(y_test == y_test_pred))

    with col_eval1:
        st.markdown(f"""
        <div class="metric-box">
            <div style="font-size: 14px; color: #64748B; font-weight: 500; margin-bottom: 5px;">Akurasi Pengujian (K={k_efektif}):</div>
            <div class="metric-value">{acc * 100:.1f}%</div>
            <div style="font-size: 13px; color: #475569; margin-top: 5px;">
                {correct_count} dari {int(test_size)} Sampel Terprediksi Benar<br>
                <span style="color: #94A3B8;">(Data Uji Manual: {int(test_size)} Sampel)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_eval2:
        st.markdown(
            f"<div style='font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 5px;'>Confusion Matrix (Total: {int(test_size)} Sampel)</div>",
            unsafe_allow_html=True
        )
        all_classes = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
        cm = confusion_matrix(y_test, y_test_pred, labels=all_classes)
        df_cm = pd.DataFrame(cm, index=all_classes, columns=all_classes)
        st.dataframe(df_cm, use_container_width=True)

    with col_eval3:
        st.markdown(
            "<div style='font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 5px;'>Akurasi vs Nilai K (1-20)</div>",
            unsafe_allow_html=True
        )

        max_k_plot = min(20, len(X_train))
        k_values = list(range(1, max_k_plot + 1))
        accuracies = []
        for k_val in k_values:
            test_knn = KNeighborsClassifier(n_neighbors=k_val, metric=metric_param)
            test_knn.fit(X_train_scaled, y_train)
            accuracies.append(accuracy_score(y_test, test_knn.predict(X_test_scaled)))

        fig_k, ax_k = plt.subplots(figsize=(6, 2.5))
        ax_k.plot(k_values, accuracies, marker='o', color='#3B82F6', linewidth=2, markersize=4)
        ax_k.axvline(x=k_efektif, color='#EF4444', linestyle='--', alpha=0.7)
        ax_k.set_xticks(range(1, max_k_plot + 1, 2))
        ax_k.set_xlabel("Nilai K", fontsize=8)
        ax_k.set_ylabel("Akurasi", fontsize=8)
        ax_k.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig_k)