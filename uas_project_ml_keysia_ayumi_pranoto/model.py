import pandas as pd
from io import StringIO
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 1. Load Dataset dari string
# Ini membuat skrip mandiri tanpa perlu file .csv terpisah
csv_data = """
Usia,PaketTahun_Merokok,DenyutNadi,LajuPernapasan,TekananDarahSistolik,SaturasiOksigen,FEV1,FVC,Diagnosis
68,35,88,22,130,91,1.8,3.2,PPOK
55,0,72,16,120,98,3.5,4.5,Sehat
45,20,95,24,125,93,2.2,3.9,Bronkitis
62,5,80,18,118,97,2.8,3.6,Asma
70,40,92,25,140,89,1.5,2.9,PPOK
28,0,65,14,115,99,4.0,5.0,Sehat
75,50,100,28,150,88,1.2,2.5,PPOK
58,15,85,20,135,94,2.5,4.0,Bronkitis
35,2,78,17,122,98,3.2,4.1,Asma
65,0,75,18,128,96,2.5,3.1,Fibrosis Paru
72,30,90,26,138,90,1.6,3.0,PPOK
41,0,70,15,110,99,3.8,4.8,Sehat
59,25,89,23,132,92,2.0,3.5,Bronkitis
67,8,82,19,124,97,2.7,3.4,Asma
78,45,98,30,155,87,1.1,2.4,PPOK
"""
df = pd.read_csv(StringIO(csv_data))

# 2. Pisahkan Fitur (X) dan Target (y)
X = df.drop('Diagnosis', axis=1)
y = df['Diagnosis']

# 3. Pra-pemrosesan Target
# Model memerlukan target numerik, jadi kita ubah label string menjadi angka
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 4. Latih Model
# Kita gunakan seluruh dataset untuk melatih model final yang akan digunakan untuk prediksi
model = GaussianNB()
model.fit(X, y_encoded)

# 5. Simpan Model dan Encoder
# Buat direktori 'model' jika belum ada
output_dir = 'model'
os.makedirs(output_dir, exist_ok=True)

# Simpan model yang sudah dilatih
joblib.dump(model, os.path.join(output_dir, 'lung_model.pkl'))
# Simpan juga encoder untuk mengubah prediksi angka kembali menjadi label string
joblib.dump(le, os.path.join(output_dir, 'label_encoder.pkl'))

print(f"✅ Model dan encoder berhasil disimpan di dalam folder '{output_dir}'.")

