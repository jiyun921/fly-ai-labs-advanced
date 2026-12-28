# %% [markdown]
# # A01-L03 · 이진 분류: 피마 인디언 당뇨병 예측
#
# **목표**: 이진 분류의 구성(출력 1 유닛 + `sigmoid` + `binary_crossentropy`)을 익히고, 0 으로 기록된 이상치를 **훈련 데이터의 평균**으로 대체한 뒤 학습한다. 500 에포크 학습 곡선에서 과대적합을 관찰한다.
# **소요 시간**: 25분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from labenv import SMOKE, data_path, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 확인
# `ann_diabetes.csv` 는 Pima Indians Diabetes 데이터(768행)에 교재와 같은 컬럼명을 붙인 것이다. `Outcome` 이 레이블(0 정상, 1 당뇨)이다.

# %%
diabetes = pd.read_csv(data_path("ann_diabetes.csv"))
diabetes.info()
print(diabetes.isna().sum().sum(), "개 결측")

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print((diabetes[cols] == 0).sum())
print(diabetes["Outcome"].value_counts())
sns.countplot(x="Outcome", data=diabetes)
plt.show()

# %% [markdown]
# `isna()` 로는 결측이 없지만, 혈압·BMI 등이 **0** 인 행이 있다. 측정할 수 없는 값을 0 으로 기록한 **숨은 결측치**다.

# %% [markdown]
# ## Step 2. 분할 → 0 값 대체(훈련 평균) → 표준화
# 순서가 중요하다. 먼저 분할하고, 대체값(평균)은 **훈련 데이터에서만** 계산해 훈련/테스트에 동일하게 적용한다.

# %%
X_data = diabetes.drop(["Outcome"], axis=1)
y_data = diabetes["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

# %%
# TODO-START: 훈련 데이터에서 0 이 아닌 값의 평균을 구해 train/test 의 0 을 대체
means = {c: X_train.loc[X_train[c] != 0, c].mean() for c in cols}
for c in cols:
    X_train[c] = X_train[c].replace(0, means[c])
    X_test[c] = X_test[c].replace(0, means[c])
# TODO-END
print({c: round(v, 2) for c, v in means.items()})

# %%
assert (X_train[cols] == 0).sum().sum() == 0 and (X_test[cols] == 0).sum().sum() == 0

# %%
# TODO-START: StandardScaler 를 훈련 데이터로 fit 하고 train/test 변환
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
# TODO-END
y_train = y_train.values
y_test = y_test.values
assert X_train_s.shape == (614, 8) and abs(X_train_s.mean()) < 1e-6

# %% [markdown]
# ## Step 3. 모델 구성과 컴파일
# 출력층: **유닛 1개 + sigmoid** → 양성(1)일 확률. 손실은 `binary_crossentropy`.
# 파라미터: 8·12+12 = 108, 12·8+8 = 104, 8+1 = 9 → 221.

# %%
def build_model():
    # TODO-START: Input(8) → Dense(12, relu) → Dense(8, relu) → Dense(1, sigmoid)
    model = keras.Sequential([
        keras.Input(shape=(8,)),
        layers.Dense(12, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    # TODO-END
    return model


model = build_model()
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["acc"])
model.summary()

# %%
assert model.count_params() == 221
assert model.output_shape == (None, 1)

# %% [markdown]
# ## Step 4. 학습 (500 에포크)과 학습 곡선

# %%
EPOCHS = epochs(500)
BATCH_SIZE = 16
history = model.fit(X_train_s, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_split=0.2, verbose=0)
h = history.history
print(f"train loss={h['loss'][-1]:.3f} acc={h['acc'][-1]:.3f} | val loss={h['val_loss'][-1]:.3f} acc={h['val_acc'][-1]:.3f}")
print("val_loss 최저 에포크:", int(np.argmin(h["val_loss"])) + 1)


# %%
def plot_history(history, metric="acc"):
    hist = pd.DataFrame(history.history)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hist.index, hist["loss"], label="Train Loss")
    plt.plot(hist.index, hist["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist.index, hist[metric], label="Train Accuracy")
    plt.plot(hist.index, hist["val_" + metric], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()


plot_history(history)

# %%
assert len(h["loss"]) == EPOCHS
if not SMOKE:
    assert h["loss"][-1] < h["loss"][0]
    assert h["val_loss"][-1] > min(h["val_loss"]), "500 에포크에서는 val_loss 가 최저점보다 올라가 있어야 합니다(과대적합)"

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 훈련 손실은 계속 내려가는데 검증 손실은 어느 시점부터 올라간다. 이 현상의 이름과 해결 방법(다음 실습 예고)은?
# 2. 출력층을 `Dense(1)`(활성화 없음)으로 바꾸고 `binary_crossentropy` 를 쓰면 어떤 문제가 생길까?
# 3. 이상치(0)를 평균으로 대체할 때 테스트 데이터의 평균을 쓰면 왜 안 되는가?
