# MindSleep: Self-Assessment Kesehatan Tidur & Stres

Prototipe web self-assessment kesehatan tidur dan stres menggunakan algoritma Random Forest Classifier. Proyek data mining ini membantu pengguna memetakan kecenderungan gangguan tidur secara mandiri berdasarkan indikator pola hidup dan data fisiologis harian.

**Tujuan dan lingkup:** proyek ini adalah prototipe demonstrasi alur data mining (pembersihan data, pemodelan, evaluasi, dan deployment) pada dataset sintetis kesehatan tidur. Hasilnya menggambarkan kecenderungan pola dalam data tersebut, bukan alat skrining klinis.

> **Disclaimer:** aplikasi ini untuk edukasi dan mawas diri, bukan diagnosis medis.

**Demo aplikasi:** https://data-mining-course-zj3ok9ak4k7hiwg78nzz5x.streamlit.app/

(Jika muncul tombol "get this app back up", klik dan tunggu 1-2 menit; aplikasi gratis bisa tertidur saat lama tidak dibuka.)

## Dataset yang dipilih
Sleep Health and Lifestyle Dataset (Kaggle), data sintetis: 374 baris, 132 baris unik setelah duplikat dibuang.

## Metodologi yang digunakan
1. Pembersihan data: kolom `Sleep Disorder` dibaca dengan `keep_default_na=False` (agar teks "None" tidak terbaca sebagai data hilang), kategori BMI disatukan, tekanan darah dipecah menjadi sistolik dan diastolik, serta 242 baris duplikat dibuang.
2. Perbandingan tiga algoritma dengan validasi silang 5-fold berulang 5 kali pada data unik (detail di `notebooks/analisis_tidur_stres.ipynb`):

| Model | Akurasi |
|---|---|
| Random Forest | 73,7% |
| Logistic Regression | 71,9% |
| Decision Tree | 64,8% |

Selisih Random Forest dan Logistic Regression lebih kecil daripada simpangan bakunya, sehingga keduanya praktis setara. Random Forest dipakai pada aplikasi.

3. Model yang dipakai aplikasi dievaluasi dengan 5-fold stratified cross-validation sekali jalan: akurasi sekitar 71%, F1 macro sekitar 0,63.
4. Jika duplikat tidak dibuang, akurasi tampak sekitar 90% karena kebocoran data (data yang sama masuk ke data latih dan uji).

## Catatan tentang stres
Pada aplikasi, tingkat stres adalah **indikator masukan**, bukan hasil prediksi. Notebook menganalisis stres sebagai target kedua, namun akurasinya sangat tinggi (sekitar 90%) bahkan tanpa variabel tidur. Ini menandakan pola sintetis pada data, bukan kemampuan memprediksi stres orang sungguhan.

## Keterbatasan
- Data sintetis dan kecil, rentang usia 27-59 tahun.
- Kelas Sleep Apnea paling sulit dikenali.
- Tidak ada data uji eksternal.
- Random Forest tidak dapat memperkirakan di luar rentang data latih. Jika ada input di luar rentang (misalnya durasi tidur di bawah 5,8 jam atau usia di bawah 27 tahun), aplikasi tidak menampilkan vonis model dan hanya memberi catatan gaya hidup.
- Aplikasi ini untuk edukasi dan bukan diagnosis medis.

## Struktur repository
```
app/            aplikasi Streamlit (app.py) dan logika data/model (pipeline.py)
data/           dataset CSV
models/         model Random Forest yang sudah dilatih
notebooks/      analisis data dan perbandingan model (.ipynb)
train_model.py  skrip untuk melatih ulang model
requirements.txt
```

## Menjalankan
```
pip install -r requirements.txt
streamlit run app/app.py
```

Untuk melatih ulang model: `python train_model.py`
