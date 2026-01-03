import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# =========================
# 1. データ読み込み
# =========================
df = pd.read_csv("ML_input.csv")

# =========================
# 2. 特徴量（1/T と Hammett σ）
# =========================
X = pd.DataFrame({
    "invT": 1.0 / df["T_K"],
    "sigma_p": df["sigma_p"]
})
y = df["lnKeq"]

# =========================
# 3. モデル学習
# =========================
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
print("=== Equilibrium model ===")
print("R2 =", r2_score(y, y_pred))

# 係数の確認（物理式）
a, b = model.coef_
c = model.intercept_
print(f"lnKeq = {a:.3e}*(1/T) + {b:.3f}*sigma + {c:.3f}")

# =========================
# 4. 入力を受け取る
# =========================
print("\n=== Prediction Mode ===")
# 温度入力
T_input = float(input("予測したい温度を入力してください（例：318.15）: "))
# 官能基入力
print("\n選択肢: p-NO2, p-Cl, p-CF3")
sub_input = input("置換基を入力してください: ").strip()

# Hammett 定数辞書
sigma_dict = {
    "p-NO2": 0.78,
    "p-Cl": 0.23,
    "p-CF3": 0.54
}

if sub_input not in sigma_dict:
    raise ValueError(f"未知の置換基です: {sub_input}")

sigma_input = sigma_dict[sub_input]

# =========================
# 5. 予測
# =========================
df_pred = pd.DataFrame({
    "invT": [1.0 / T_input],
    "sigma_p": [sigma_input]
})

lnKeq_pred = model.predict(df_pred)[0]
Keq_pred = np.exp(lnKeq_pred)

print("\n=== Prediction Result ===")
print(f"T [K] = {T_input}")
print(f"Substituent = {sub_input} (σ = {sigma_input})")
print(f"Predicted lnKeq = {lnKeq_pred:.3f}")
print(f"Predicted Keq = {Keq_pred:.3f}")

# =========================
# 6. 結果保存
# =========================
df_out = df_pred.copy()
df_out["T_K"] = T_input
df_out["substituent"] = sub_input
df_out["lnKeq_pred"] = lnKeq_pred
df_out["Keq_pred"] = Keq_pred

df_out.to_csv("STEP4_prediction.csv", index=False)
print("\n結果を STEP4_prediction.csv に保存しました。")
