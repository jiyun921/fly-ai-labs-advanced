"""A04-L02 · LSTM 주가 예측: 단층/다층 LSTM · 기준선 · MAPE"""

# %% [markdown]
# # A04-L02 · LSTM 주가 예측: 단층/다층 LSTM · 기준선 · MAPE
#
# **목표**: 단층 LSTM 과 다층(stacked) LSTM 으로 다음 날 종가를 예측하고, 원래 가격 단위의 MAE/MAPE 와
# "어제 종가 그대로" 기준선(baseline)으로 성능을 올바르게 비교한다. SimpleRNN/GRU/LSTM 의 파라미터 수도 비교한다.
#
# **소요 시간**: 25분 · 선행: A04-L01

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.preprocessing import MinMaxScaler

from labenv import data_path, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비 (A04-L01 의 파이프라인)
#
# A04-L01 에서 만든 과정을 함수로 묶어 두었다. 학습 구간으로만 `fit` 한 스케일러, 시간순 분할,
# 윈도우 20 일이 그대로 들어 있다.

# %%
def prepare(window_size=20):
    df = pd.read_csv(data_path("rnn_synthetic_stock.csv"), index_col="Date", parse_dates=True)
    df["Volume"] = df["Volume"].replace(0, np.nan)
    df["3MA"] = df["Close"].rolling(3).mean().round(0)
    df["5MA"] = df["Close"].rolling(5).mean().round(0)
    df["Mid"] = (df["High"] + df["Low"]) / 2
    df = df.dropna()
    n = len(df)
    n_train, n_val = int(n * 0.70), int(n * 0.85)
    cols = ["3MA", "5MA", "Mid", "Volume"]
    fs = MinMaxScaler().fit(df[cols].iloc[:n_train])
    cs = MinMaxScaler().fit(df[["Close"]].iloc[:n_train])
    Xa, ya = fs.transform(df[cols]), cs.transform(df[["Close"]])
    X = np.array([Xa[i:i + window_size] for i in range(n - window_size)])
    y = np.array([ya[i + window_size] for i in range(n - window_size)])
    t = np.arange(window_size, n)
    sets = {k: (X[m], y[m]) for k, m in
            {"train": t < n_train, "val": (t >= n_train) & (t < n_val), "test": t >= n_val}.items()}
    return sets, cs, df


sets, close_scaler, df = prepare()
X_train, y_train = sets["train"]
X_val, y_val = sets["val"]
X_test, y_test = sets["test"]
print(X_train.shape, X_val.shape, X_test.shape)

# %%
assert X_train.shape[1:] == (20, 4)
assert len(X_val) > 0 and len(X_test) > 0

# %% [markdown]
# ## Step 2. 단층 LSTM 모델 만들기
#
# Keras 3 에서는 첫 레이어에 `input_shape=` 를 쓰지 않고 `keras.Input(shape=...)` 를 모델 맨 앞에 둔다.
# `LSTM(64)` → `Dense(16, relu)` → `Dense(1)`. 파라미터 수는 `4 × 64 × (4 + 64 + 1) = 17,664`.

# %%
# TODO-START: Sequential 에 Input(shape=(20, 4)), LSTM(64), Dense(16, relu), Dense(1) 쌓기
model1 = keras.Sequential([
    keras.Input(shape=(20, 4)),
    layers.LSTM(64),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
])
# TODO-END
model1.summary()

# %%
assert model1.count_params() == 18721
assert model1.output_shape == (None, 1)

# %% [markdown]
# ## Step 3. 학습: 검증 데이터는 train 의 뒷부분(val)
#
# 교재는 `validation_data=(X_test, y_test)` 로 시험 데이터를 학습 중에 봤다. 여기서는 `val` 을 사용하고,
# `EarlyStopping(restore_best_weights=True)` 로 val 손실이 가장 낮았던 가중치를 복원한다.
# 시계열이므로 배치 순서를 섞어도 되지만(윈도우가 독립 샘플) 분할 자체는 섞지 않는다.

# %%
def fit_model(model, loss="mse", max_epochs=60):
    model.compile(loss=loss, optimizer="adam", metrics=["mae"])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    return model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=epochs(max_epochs), batch_size=16, callbacks=[stop], verbose=0)


# TODO-START: fit_model 로 model1 을 학습하고 history1 에 저장
history1 = fit_model(model1)
# TODO-END
print("실행한 epoch:", len(history1.history["loss"]), "/ 최소 val_loss:", round(min(history1.history["val_loss"]), 5))

# %%
assert "val_loss" in history1.history

# %% [markdown]
# ## Step 4. 평가: 원래 가격 단위 · 올바른 MAPE · 기준선
#
# - 스케일된 값(0~1)의 MAPE 는 스케일러의 최솟값에 따라 달라지므로 **원래 가격으로 되돌려** 계산한다.
# - MAPE = `mean(|실제-예측| / |실제|) × 100` (%). 교재의 식은 ×100 이 빠졌고, "0~100%" 설명도 틀렸다(상한 없음).
# - **기준선(naive)**: 어제 종가를 그대로 오늘 예측으로 쓴다. 모델이 이것보다 못하면 쓸모가 없다.
# - 교재의 그래프 `plt.plot(y_test[20:])` 는 길이가 어긋난다. `y_test[i]` 와 `y_pred[i]` 는 이미 같은 날이다.

# %%
def to_price(a):
    return close_scaler.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()


def mape(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100)


def evaluate_price(model):
    pred = to_price(model.predict(X_test, verbose=0))
    true = to_price(y_test)
    return true, pred, float(np.mean(np.abs(true - pred))), mape(true, pred)


# TODO-START: evaluate_price 로 model1 의 true, pred, mae, mape 를 구한다
true, pred1, mae1, mape1 = evaluate_price(model1)
# TODO-END

# 기준선: 각 윈도우의 직전 종가. 윈도우의 마지막 날 Close 를 알아야 하므로 df 에서 직접 가져온다.
close = df["Close"].to_numpy()
n_total = len(df)
test_targets = np.arange(n_total - len(X_test), n_total)
naive = close[test_targets - 1]
print(f"단층 LSTM : MAE={mae1:,.0f} 원  MAPE={mape1:.2f}%")
print(f"기준선    : MAE={np.mean(np.abs(true - naive)):,.0f} 원  MAPE={mape(true, naive):.2f}%")

# %%
assert np.allclose(true, close[test_targets])
assert mape1 > 0

plt.figure(figsize=(12, 4))
plt.plot(true, label="actual")
plt.plot(pred1, label="LSTM prediction")
plt.legend()
plt.grid()
plt.show()

# %% [markdown]
# ## Step 5. 다층(stacked) LSTM + Huber 손실
#
# 첫 LSTM 이 **모든 시점의 출력**을 다음 LSTM 에 넘기려면 `return_sequences=True` 가 필요하다
# (출력 shape `(None, 20, 64)`). 두 번째 LSTM 은 마지막 시점만 반환한다.
# Huber 손실은 큰 오차에 덜 민감한 손실(이상치에 강건)이며, "시퀀스 데이터에 특별히 좋다"는 뜻은 아니다.
# 파라미터: LSTM(64)=17,664, LSTM(128)=`4×128×(64+128+1)`=98,816.

# %%
# TODO-START: Input, LSTM(64, return_sequences=True), LSTM(128), Dense(16, relu), Dense(1) 로 model2 생성
model2 = keras.Sequential([
    keras.Input(shape=(20, 4)),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(128),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
])
# TODO-END
model2.summary()
history2 = fit_model(model2, loss=keras.losses.Huber())

# %%
assert model2.count_params() == 118561
assert model2.layers[0].output.shape == (None, 20, 64)

_, pred2, mae2, mape2 = evaluate_price(model2)
print(f"단층 MAPE={mape1:.2f}%  다층 MAPE={mape2:.2f}%  기준선 MAPE={mape(true, naive):.2f}%")

# %% [markdown]
# ## Step 6. SimpleRNN · GRU · LSTM 파라미터 비교
#
# 같은 입력(20, 4), 유닛 64 에서 게이트 수가 파라미터 수를 결정한다.
# SimpleRNN: 1 세트, GRU: 3 세트, LSTM: 4 세트. (Keras 3 의 GRU 는 `reset_after=True` 라 편향이 2 벌이다.)

# %%
counts = {}
for name, cls in [("SimpleRNN", layers.SimpleRNN), ("GRU", layers.GRU), ("LSTM", layers.LSTM)]:
    m = keras.Sequential([keras.Input(shape=(20, 4)), cls(64)])
    counts[name] = m.count_params()
print(counts)

# %%
assert counts["SimpleRNN"] == 64 * (4 + 64 + 1)
assert counts["LSTM"] == 4 * 64 * (4 + 64 + 1)
assert counts["GRU"] == 3 * 64 * (4 + 64 + 2)

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 모델의 MAPE 가 기준선보다 나쁘거나 비슷하다면, 이 데이터(랜덤워크에 가까운 합성 주가)에서 무엇을 의미하는가?
# 2. 시험 데이터를 `validation_data` 로 쓰면 평가 결과가 왜 낙관적이 되는가?
# 3. `return_sequences=True` 를 빼면 두 번째 LSTM 에서 어떤 오류가 나는가?
