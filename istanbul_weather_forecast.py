# =========================
# 1. KÜTÜPHANELER
# =========================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# 2. ÇALIŞMA DİZİNİ
# =========================
os.chdir(r"C:\Users\yurts\OneDrive\Masaüstü\veri_bilimi")

# =========================
# 3. VERİYİ YÜKLEME
# =========================
df = pd.read_csv("istanbul_weather_forecast.csv")

print("\nVERİ SETİ BİLGİSİ")
print(df.info())

print("\nİSTATİSTİKSEL ÖZET")
print(df.describe())

print("\nEKSİK DEĞERLER")
print(df.isnull().sum())

# =========================
# 4. VERİ ÖNİŞLEME
# =========================
# Zaman değişkenini datetime'a çevir
df["time"] = pd.to_datetime(df["time"])

# Gerekirse eksik değerleri medyan ile doldur
df.fillna(df.median(numeric_only=True), inplace=True)

# =========================
# 5. VERİ GÖRSELLEŞTİRME
# =========================
plt.figure(figsize=(12, 5))
plt.plot(df["time"], df["tavg"])
plt.title("Zamana Göre Ortalama Sıcaklık (tavg)", fontsize=14)
plt.xlabel("Tarih")
plt.ylabel("Sıcaklık (°C)")
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# 6. KORELASYON MATRİSİ
# =========================
plt.figure(figsize=(10, 8))

sns.heatmap(
    df[["pres", "tavg", "tmin", "tmax", "prcp", "wspd"]].corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=2,
    linecolor="white",
    square=True,
    annot_kws={"size": 11}
)

plt.title("Değişkenler Arası Korelasyon Matrisi", fontsize=14, pad=20)
plt.tight_layout()
plt.show()

# =========================
# 7. FEATURE - TARGET AYRIMI
# =========================
X = df[["pres", "tmin", "tmax", "prcp", "wspd"]]
y = df["tavg"]

# =========================
# 8. TRAIN / TEST AYIRMA
# (ZAMANA DUYARLI - RASTGELE DEĞİL)
# =========================
split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# =========================
# 9. MODEL OLUŞTURMA
# =========================
lr = LinearRegression()
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# =========================
# 10. MODEL EĞİTİMİ
# =========================
lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# =========================
# 11. MODEL DEĞERLENDİRME
# =========================
def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }

print("\nLinear Regression Sonuçları:")
print(evaluate(y_test, lr.predict(X_test)))

print("\nRandom Forest Sonuçları:")
print(evaluate(y_test, rf.predict(X_test)))

# =========================
# 12. GERÇEK vs TAHMİN GRAFİĞİ
# =========================
plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label="Gerçek Değerler")
plt.plot(rf.predict(X_test), label="Tahmin Edilen Değerler")
plt.title("Gerçek vs Tahmin Edilen Ortalama Sıcaklık", fontsize=14)
plt.xlabel("Zaman")
plt.ylabel("Sıcaklık (°C)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
