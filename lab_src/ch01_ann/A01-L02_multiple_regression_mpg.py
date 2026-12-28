# %% [markdown]
# # A01-L02 · 다중 선형회귀: Auto MPG 연비 예측
#
# **목표**: 결측치 처리 → 데이터 분리 → 표준화 → 은닉층 2개 모델 → 학습/평가/예측 의 회귀 표준 절차를 수행하고, 학습 곡선 함수 `plot_history` 를 만든다.
# **소요 시간**: 25분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from labenv import SMOKE, data_path, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 읽기와 결측치 처리
# 교재의 `auto-mpg.csv` 대신 `ann_auto_mpg.csv`(같은 UCI 데이터, 컬럼명 동일)를 쓴다. horsepower 의 결측 6건이 있다.

# %%
mpg = pd.read_csv(data_path("ann_auto_mpg.csv"), na_values="?")
mpg.info()
print(mpg.isna().sum())

# %%
# TODO-START: 결측치가 있는 행을 삭제하고 개수를 확인
mpg = mpg.dropna()
# TODO-END
print(mpg.shape, mpg.isna().sum().sum())

# %%
assert mpg.shape == (392, 9) and mpg.isna().sum().sum() == 0

# %% [markdown]
# ## Step 2. 특성/레이블 분리, 분할, 표준화
# 표준화(`StandardScaler`)는 **훈련 데이터로만 `fit`** 하고 테스트는 `transform` 만 한다. 테스트 정보가 학습에 새면(데이터 누수) 평가가 낙관적이 된다.

# %%
X_data = mpg.drop(["mpg", "car name"], axis=1)
y_data = mpg["mpg"]
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# %%
# TODO-START: StandardScaler 를 X_train 으로 fit_transform, X_test 는 transform
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
# TODO-END
y_train = y_train.values
y_test = y_test.values
print(X_train_s[:2].round(3))

# %%
assert X_train_s.shape == (313, 7) and X_test_s.shape == (79, 7)
assert abs(X_train_s.mean()) < 1e-6

# %% [markdown]
# ## Step 3. 모델 구성
# 입력 7 → Dense(64, relu) → Dense(64, relu) → Dense(1). **회귀는 출력층에 활성화 함수를 두지 않는다**(값을 그대로 출력).
# 파라미터: 7·64+64 = 512, 64·64+64 = 4160, 64+1 = 65 → 합계 4737.

# %%
# TODO-START: keras.Input(shape=(7,)) 로 시작하는 Sequential(64-64-1) 구성
model = keras.Sequential([
    keras.Input(shape=(7,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1),
])
# TODO-END
model.summary()

# %%
assert model.count_params() == 4737

# %% [markdown]
# ## Step 4. 컴파일과 학습
# 손실 `mse`, 옵티마이저 `adam`, 지표 `mae`, `mse`. 훈련 데이터의 20% 를 검증용(`validation_split`)으로 쓴다.

# %%
EPOCHS = epochs(200)
BATCH_SIZE = 32
# TODO-START: compile(loss='mse', optimizer='adam', metrics=['mae','mse']) 후 fit
model.compile(loss="mse", optimizer="adam", metrics=["mae", "mse"])
history = model.fit(X_train_s, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_split=0.2, verbose=0)
# TODO-END
print(history.history.keys())

# %%
assert set(history.history) >= {"loss", "mae", "mse", "val_loss", "val_mae", "val_mse"}
assert len(history.history["loss"]) == EPOCHS

# %% [markdown]
# ## Step 5. 학습 곡선 함수 (이후 실습에서 계속 사용)

# %%
def plot_history(history, metrics=("mae", "mse"), labels=("Mean Abs Error [MPG]", "Mean Square Error [$MPG^2$]")):
    hist = pd.DataFrame(history.history)
    plt.figure(figsize=(12, 5))
    for i, (m, lab) in enumerate(zip(metrics, labels), 1):
        plt.subplot(1, 2, i)
        plt.xlabel("Epoch")
        plt.ylabel(lab)
        plt.plot(hist.index, hist[m], label="Train Error")
        plt.plot(hist.index, hist["val_" + m], label="Val Error")
        plt.legend()
    plt.show()


plot_history(history)

# %% [markdown]
# ## Step 6. 평가, 예측, 오차 분포

# %%
loss, mae, mse = model.evaluate(X_test_s, y_test, verbose=0)
print(f"test mse={mse:.3f} mae={mae:.3f}")

y_pred = model.predict(X_test_s, verbose=0).flatten()
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("True Values [MPG]")
plt.ylabel("Predictions [MPG]")
lim = [0, 50]
plt.xlim(lim)
plt.ylim(lim)
plt.plot(lim, lim)
plt.show()

plt.hist(y_test - y_pred, bins=25)
plt.xlabel("Prediction Error [MPG]")
plt.ylabel("Count")
plt.show()

# %%
assert y_pred.shape == y_test.shape
if not SMOKE:
    assert mae < 3.0, "테스트 MAE 가 3 MPG 미만이어야 합니다"

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 훈련 오차와 검증 오차의 간격이 벌어지기 시작하는 에포크는 어디인가? 이는 무엇을 의미하는가?
# 2. 표준화를 `fit` 할 때 전체 데이터를 쓰면 왜 문제인가?
# 3. `origin`(1/2/3)은 범주형이다. 숫자 그대로 넣는 것과 원-핫으로 넣는 것은 어떻게 다를까?
