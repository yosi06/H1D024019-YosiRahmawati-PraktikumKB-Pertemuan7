# Praktikum 7 - Jaringan Saraf Tiruan (JST)
### Klasifikasi Iris Dataset menggunakan Neural Network (TensorFlow / Keras)

---

## Deskripsi

Program ini mengimplementasikan **Jaringan Saraf Tiruan (Artificial Neural Network)** untuk mengenali jenis bunga iris berdasarkan 4 fitur ukuran fisiknya:
- Sepal Length (panjang kelopak luar)
- Sepal Width (lebar kelopak luar)
- Petal Length (panjang kelopak dalam)
- Petal Width (lebar kelopak dalam)

Dataset yang dipakai adalah **Iris Dataset** dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/iris/).

Ada 3 kelas bunga yang jadi target prediksi:
| Label | Nama Spesies |
|-------|-------------|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

---

## Teknologi & Library

| Library | Fungsi |
|---------|--------|
| `tensorflow` / `keras` | Membangun dan melatih model neural network |
| `pandas` | Membaca dan mengolah dataset |
| `numpy` | Operasi array dan perhitungan numerik |
| `scikit-learn` | Preprocessing data, pembagian dataset, dan evaluasi |
| `matplotlib` | Membuat grafik training history |
| `seaborn` | Membuat visualisasi confusion matrix |

---

## Cara Menjalankan

### 1. Persyaratan
Pastikan semua library sudah terinstall:

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
```

### 2. Jalankan Program

```bash
python praktikum7_jst.py
```

### 3. Input Data Baru
Setelah proses training selesai, program akan meminta input ukuran bunga iris:

```
Masukkan sepal length: 5.1
Masukkan sepal width: 3.5
Masukkan petal length: 1.4
Masukkan petal width: 0.2
```

Program akan menampilkan jenis spesies yang diprediksi oleh model.

---

## Struktur File

```
PrakKB7/
|-- praktikum7_jst.py   # File utama program JST
|-- iris.data           # Dataset iris (lokal, opsional)
|-- README.md           # Dokumentasi proyek
```

---

## Penjelasan Kode

### Bagian 1 - Import Library
```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
```
**Penjelasan:**  
Di bagian ini, semua library yang dibutuhkan di-import terlebih dahulu:
- `tensorflow` & `keras` → dipakai untuk membangun dan melatih model neural network
- `pandas` & `numpy` → untuk membaca data dan operasi array
- `LabelEncoder` → mengubah nama spesies ("Iris-setosa") menjadi angka (0, 1, 2)
- `train_test_split` → membagi data menjadi data latih dan data uji
- `confusion_matrix` → digunakan saat evaluasi hasil prediksi
- `matplotlib` & `seaborn` → untuk membuat grafik dan visualisasi

---

### Bagian 2 - Memuat Dataset
```python
dataset = pd.read_csv(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
    header=None,
    sep=','
)
```
**Penjelasan:**  
Dataset Iris diambil langsung dari URL menggunakan `pandas.read_csv()`.
- `header=None` → karena file CSV-nya tidak punya baris judul kolom
- `sep=','` → kolom dipisahkan dengan tanda koma

Dataset ini berisi **150 data** dengan **5 kolom** (4 fitur ukuran + 1 kolom nama spesies).

---

### Bagian 3 - Menyusun Fitur dan Label
```python
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
```
**Penjelasan:**  
Data dipisahkan menjadi dua bagian:
- `X` → berisi semua kolom kecuali kolom terakhir, yaitu 4 fitur ukuran bunga
- `y` → berisi kolom terakhir saja, yaitu nama spesies bunga
- `.values` → mengubah format DataFrame menjadi array NumPy agar bisa diproses model

---

### Bagian 4 - Encoding Label
```python
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
```
**Penjelasan:**  
Model neural network tidak bisa memproses teks, jadi nama spesies ("Iris-setosa", "Iris-versicolor", "Iris-virginica") perlu diubah dulu menjadi angka (0, 1, 2). Proses ini disebut **Label Encoding**.

---

### Bagian 5 - Split Data Train & Test
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
**Penjelasan:**  
Data dibagi menjadi dua kelompok:
- **80%** dipakai untuk **melatih** model (`X_train`, `y_train`)
- **20%** dipakai untuk **menguji** model (`X_test`, `y_test`)
- `random_state=42` → supaya pembagian datanya selalu sama setiap kali dijalankan

---

### Bagian 6 - Membangun Arsitektur Model Neural Network
```python
model = Sequential([
    Input(shape=X_train.shape[1:]),
    Dense(1000, activation='relu'),
    Dense(500, activation='relu'),
    Dense(300, activation='relu'),
    Dense(3, activation='softmax')
])
```
**Penjelasan:**  
Model dibuat menggunakan `Sequential`, artinya setiap layer disusun secara berurutan:

| Layer | Jumlah Neuron | Aktivasi | Keterangan |
|-------|--------------|----------|------------|
| Input | 4 | - | Menerima 4 fitur ukuran bunga |
| Hidden Layer 1 | 1000 | ReLU | Belajar pola dari data mentah |
| Hidden Layer 2 | 500 | ReLU | Menggali pola yang lebih dalam |
| Hidden Layer 3 | 300 | ReLU | Menyempurnakan hasil pembelajaran |
| Output Layer | 3 | Softmax | Menghasilkan probabilitas untuk 3 kelas |

- **ReLU** → fungsi aktivasi yang banyak dipakai karena efektif dan cepat dalam proses training
- **Softmax** → mengubah output menjadi nilai probabilitas (totalnya selalu = 1.0), cocok untuk klasifikasi multi-kelas

---

### Bagian 7 - Ringkasan Arsitektur Model
```python
model.summary()
```
**Penjelasan:**  
Menampilkan ringkasan struktur model di terminal, termasuk jumlah layer, neuron per layer, dan total parameter yang perlu dilatih.

---

### Bagian 8 - Kompilasi Model
```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```
**Penjelasan:**  
Sebelum dilatih, model perlu dikonfigurasi dulu:
- `optimizer='adam'` → metode untuk memperbarui bobot model selama training; Adam dipilih karena adaptif dan efisien
- `loss='sparse_categorical_crossentropy'` → fungsi untuk mengukur seberapa salah prediksi model, cocok untuk klasifikasi multi-kelas dengan label berupa angka
- `metrics=['accuracy']` → menampilkan akurasi selama proses training berlangsung

---

### Bagian 9 - Pelatihan (Training) Model
```python
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)
```
**Penjelasan:**  
Di sinilah model mulai belajar dari data:
- `epochs=50` → model akan melewati seluruh data training sebanyak **50 kali**
- `batch_size=32` → setiap langkah, model memproses **32 data** sekaligus sebelum memperbarui bobotnya
- `validation_data` → di setiap akhir epoch, model juga dicek performanya pada data test untuk memantau apakah terjadi overfitting
- `history` → menyimpan catatan nilai loss dan akurasi selama training

---

### Bagian 10 - Evaluasi Model
```python
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nLoss: {loss}")
print(f"Accuracy: {accuracy}")
```
**Penjelasan:**  
Setelah training selesai, model diuji menggunakan data test yang belum pernah dilihat model sebelumnya:
- **Loss** → ukuran kesalahan prediksi model (semakin kecil semakin baik)
- **Accuracy** → persentase prediksi yang tepat (semakin tinggi semakin baik)

---

### Bagian 11 - Visualisasi Training History
```python
pd.DataFrame(history.history).plot(figsize=(10, 6))
plt.title("Training History")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.grid(True)
plt.show()
```
**Penjelasan:**  
Menampilkan grafik perubahan nilai **loss** dan **accuracy** di setiap epoch, baik untuk data training maupun data validasi. Grafik ini membantu melihat:
- Apakah model sudah belajar dengan baik
- Apakah ada tanda-tanda *overfitting* (akurasi training tinggi tapi validasi jauh lebih rendah)

---

### Bagian 12 - Prediksi Data Test
```python
predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)

print("\nPrediksi:", predicted_classes)
print("Label Asli:", y_test)
```
**Penjelasan:**  
Model dipakai untuk memprediksi data test:
- `model.predict(X_test)` → menghasilkan nilai probabilitas untuk tiap kelas, misalnya [0.02, 0.95, 0.03]
- `.argmax(axis=1)` → mengambil indeks kelas dengan probabilitas tertinggi sebagai hasil prediksi
- Hasilnya ditampilkan bersama label asli untuk perbandingan

---

### Bagian 13 - Confusion Matrix
```python
cm = confusion_matrix(y_test, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()
```
**Penjelasan:**  
Confusion Matrix ditampilkan dalam bentuk heatmap untuk melihat hasil prediksi secara lebih detail:
- **Kotak diagonal (warna lebih gelap)** → prediksi yang **benar** untuk tiap kelas
- **Di luar diagonal** → prediksi yang **salah** (model salah mengenali kelas)

Sumbu X menunjukkan kelas yang diprediksi, sumbu Y menunjukkan kelas yang sebenarnya.

---

### Bagian 14 - Fungsi Prediksi Data Baru
```python
def predict_new_data():
    sepal_length = float(input("Masukkan sepal length: "))
    sepal_width = float(input("Masukkan sepal width: "))
    petal_length = float(input("Masukkan petal length: "))
    petal_width = float(input("Masukkan petal width: "))
    
    new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(new_data)
    predicted_class = prediction.argmax(axis=1)
    predicted_label = label_encoder.inverse_transform(predicted_class)
    print(f"\nPrediksi kelas: {predicted_label[0]}")

predict_new_data()
```
**Penjelasan:**  
Fungsi ini memungkinkan pengguna memasukkan data ukuran bunga secara langsung untuk dicoba diprediksi oleh model:
1. Program meminta 4 nilai input (ukuran sepal dan petal)
2. Input tersebut dibentuk menjadi array dan dimasukkan ke model
3. Model menghasilkan prediksi kelas
4. `inverse_transform()` mengubah angka hasil prediksi (0/1/2) kembali menjadi nama spesies aslinya
5. Nama spesies ditampilkan sebagai hasil akhir

---

## Alur Kerja Program

```
Dataset Iris (UCI)
      |
  Preprocessing (LabelEncoder)
      |
  Split Train/Test (80:20)
      |
  Bangun Model Neural Network (4 Layer)
      |
  Compile Model (Adam + CrossEntropy)
      |
  Training 50 Epoch
      |
  Evaluasi (Loss & Accuracy)
      |
  Visualisasi (Training History & Confusion Matrix)
      |
  Prediksi Data Baru (Input Manual)
```

---

## Informasi Praktikum

| Keterangan | Detail |
|------------|--------|
| Mata Kuliah | Kecerdasan Buatan |
| Topik | Jaringan Saraf Tiruan (JST) |
| Dataset | Iris Dataset (UCI ML Repository) |
| Framework | TensorFlow / Keras |
| Bahasa | Python 3 |