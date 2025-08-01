import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# --- Fungsi untuk memuat model dan encoder ---
# Cache resource agar tidak perlu memuat ulang setiap kali ada interaksi
@st.cache_resource
def load_assets():
    """Memuat model dan encoder yang sudah dilatih dari file .pkl."""
    model_path = os.path.join('model', 'lung_model.pkl')
    encoder_path = os.path.join('model', 'label_encoder.pkl')
    
    # Pastikan file model ada sebelum mencoba memuatnya
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        st.error(
            "File model tidak ditemukan! "
            "Harap jalankan skrip `train_and_save_model.py` terlebih dahulu untuk membuat file model."
        )
        return None, None
    
    try:
        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)
        return model, encoder
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None, None

# Muat model dan encoder saat aplikasi dimulai
model, le = load_assets()

# --- Antarmuka Aplikasi Streamlit ---
st.title("🩺 Prediksi Penyakit Paru-Paru")
st.write("Masukkan data klinis pasien untuk mendapatkan prediksi diagnosis.")
st.markdown("---")

# Hanya tampilkan UI input jika model berhasil dimuat
if model and le:
    # Input fields dalam dua kolom
    st.header("Data Pasien")
    col1, col2 = st.columns(2)

    with col1:
        usia = st.number_input("Usia (Tahun)", min_value=1, value=55)
        paket_tahun = st.number_input("Paket Tahun Merokok", min_value=0, value=10) # Mengubah label sesuai dengan dataset
        denyut_nadi = st.number_input("Denyut Nadi (per menit)", min_value=40, value=80)
        laju_pernapasan = st.number_input("Laju Pernapasan (per menit)", min_value=10, value=20)

    with col2:
        td_sistolik = st.number_input("Tekanan Darah Sistolik (mmHg)", min_value=80, value=120)
        saturasi_o2 = st.number_input("Saturasi Oksigen (%)", min_value=70, max_value=100, value=97)
        fev1 = st.number_input("FEV1 (L)", min_value=0.5, max_value=6.0, value=2.5, step=0.1)
        fvc = st.number_input("FVC (L)", min_value=1.0, max_value=7.0, value=3.5, step=0.1)

    st.markdown("---")

    # Tombol untuk memicu prediksi
    if st.button("Prediksi Diagnosis", type="primary"):
        # Kumpulkan semua input ke dalam array NumPy
        X_input = np.array([[
            usia, paket_tahun, denyut_nadi, laju_pernapasan, 
            td_sistolik, saturasi_o2, fev1, fvc
        ]])
        
        # Lakukan prediksi kelas dan probabilitas
        pred_encoded = model.predict(X_input)
        pred_proba = model.predict_proba(X_input)
        
        # Ubah hasil prediksi dari angka kembali ke label teks asli
        pred_label = le.inverse_transform(pred_encoded)[0]
        
        # Tampilkan hasil prediksi utama
        st.subheader("Hasil Prediksi")
        if pred_label == 'Sehat':
            st.success(f"🩺 Diagnosis: **{pred_label}**")
        else:
            st.error(f"🩺 Diagnosis: **{pred_label}**")
            st.warning("Peringatan: Ini hanyalah prediksi berdasarkan model dan bukan pengganti diagnosis medis dari dokter profesional.")

        st.markdown("---")

        # --- BAGIAN BARU: TAMPILKAN PROBABILITAS ---
        st.subheader("Tingkat Kepercayaan Prediksi")
        
        # Buat DataFrame untuk menampilkan probabilitas dengan rapi
        proba_df = pd.DataFrame(
            pred_proba * 100, # Ubah ke persentase
            columns=le.classes_,
            index=["Probabilitas (%)"]
        )
        st.write(proba_df.T.style.format("{:.2f}%")) # Tampilkan dengan format persentase
        
        # Buat visualisasi bar chart untuk probabilitas
        st.bar_chart(proba_df.T)

