
import streamlit as st
import pandas as pd
import joblib
import os

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi IPK Kelulusan",
    page_icon="🎓",
    layout="wide"
)

# Memuat model pipeline
try:
    if not os.path.exists("model_ipk_pipeline.pkl"):
        st.error("File model_ipk_pipeline.pkl tidak ditemukan!")
        st.stop()

    pipeline = joblib.load("model_ipk_pipeline.pkl")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# Judul aplikasi
st.title("🎓 Prediksi IPK Kelulusan")
st.write("Masukkan nilai IPS untuk memprediksi IPK akhir mahasiswa.")

# Input nilai IPS
st.subheader("Input Nilai Akademik")

col1, col2, col3 = st.columns(3)

with col1:
    ips1 = st.number_input(
        "IPS Semester 1",
        min_value=0.0,
        max_value=4.0,
        value=3.0,
        step=0.1
    )

with col2:
    ips2 = st.number_input(
        "IPS Semester 2",
        min_value=0.0,
        max_value=4.0,
        value=3.0,
        step=0.1
    )

with col3:
    ips3 = st.number_input(
        "IPS Semester 3",
        min_value=0.0,
        max_value=4.0,
        value=3.0,
        step=0.1
    )

# Tombol prediksi
if st.button("Prediksi IPK", type="primary"):

    try:
        # Validasi input
        nilai_ips = [ips1, ips2, ips3]

        if any(nilai < 0 or nilai > 4 for nilai in nilai_ips):
            st.warning(
                "Nilai IPS harus berada antara 0 sampai 4."
            )

        elif all(nilai == 0 for nilai in nilai_ips):
            st.error(
                "Seluruh IP bernilai 0. Isi IP semester "
                "dengan nilai yang sebenarnya."
            )

        else:
            # Membuat data prediksi
            data = pd.DataFrame([{
                "IPS1": ips1,
                "IPS2": ips2,
                "IPS3": ips3
            }])

            # Melakukan prediksi
            hasil = pipeline.predict(data)
            ipk_prediksi = float(hasil[0])

            # Menampilkan hasil
            st.divider()
            st.subheader("Hasil Prediksi")

            st.metric(
                label="Prediksi IPK Akhir",
                value=f"{ipk_prediksi:.2f}"
            )

            # Menentukan predikat
            if ipk_prediksi >= 3.50:
                predikat = "Dengan Pujian"
            elif ipk_prediksi >= 3.00:
                predikat = "Sangat Memuaskan"
            elif ipk_prediksi >= 2.75:
                predikat = "Memuaskan"
            else:
                predikat = "Perlu Peningkatan"

            st.success(
                f"Predikat kelulusan: {predikat}"
            )

            # Visualisasi diagram batang
            st.subheader(
                "Visualisasi Nilai IPS dan Prediksi IPK"
            )

            chart_data = pd.DataFrame({
                "Nilai IPK": [
                    ips1,
                    ips2,
                    ips3,
                    ipk_prediksi
                ]
            }, index=[
                "IPS Semester 1",
                "IPS Semester 2",
                "IPS Semester 3",
                "Prediksi IPK"
            ])

            st.bar_chart(
                chart_data,
                y="Nilai IPK"
            )

            st.caption(
                "Hasil merupakan estimasi model berdasarkan pola "
                "pada data latih, bukan jaminan menjadi IPK akhir mahasiswa."
            )

    except Exception as e:
        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {e}"
        )
