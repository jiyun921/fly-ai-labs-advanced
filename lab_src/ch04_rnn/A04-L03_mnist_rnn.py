"""A04-L03 · RNN 으로 MNIST 이미지 분류"""

# %% [markdown]
# # A04-L03 · RNN 으로 MNIST 이미지 분류
#
# **목표**: 28×28 이미지를 "28 개 시점 × 28 개 특성"의 시퀀스(행 단위)로 보고 LSTM 으로 분류한다.
# RNN 이 시계열 전용이 아님을 확인하고, Keras 3 의 `Input` · `sparse_categorical_crossentropy` · `validation_split` 을 사용한다.
#
# **소요 시간**: 15분

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import load_mnist, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 불러오기와 정규화
#
# `labenv.load_mnist()` 는 `keras.datasets.mnist.load_data()` 와 같은 값을 반환한다.
# 픽셀을 255 로 나눠 0~1 로 맞춘다(`X_train / 255.`).

# %%
(X_train, y_train), (X_test, y_test) = load_mnist()
print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)

# TODO-START: 픽셀을 float32 로 바꾸고 255 로 나눠 0~1 범위로 정규화 (X_train, X_test)
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
# TODO-END
print(X_train.min(), X_train.max())

# %%
assert X_train.shape[1:] == (28, 28)
assert 0.0 <= X_train.min() and X_train.max() <= 1.0

_, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, img, label in zip(axes, X_train, y_train):
    ax.set_axis_off()
    ax.imshow(img, cmap="gray")
    ax.set_title(int(label))
plt.show()

# %% [markdown]
# ## Step 2. 레이블 인코딩 이해하기
#
# 교재는 `to_categorical` 로 원-핫 인코딩한 뒤 `categorical_crossentropy` 를 썼다. 정수 레이블 그대로
# `sparse_categorical_crossentropy` 를 쓰면 결과는 같고 코드가 짧다. 두 방식의 shape 를 비교한다.

# %%
y_train_oh = keras.utils.to_categorical(y_train, num_classes=10)
print("정수 레이블:", y_train[:5], "→ 원-핫 shape:", y_train_oh.shape)
# TODO-START: y_train_oh 의 각 행에서 1 의 위치를 argmax 로 되돌려 y_train 과 같은지 확인 (same 변수)
same = bool((y_train_oh.argmax(axis=1) == y_train).all())
# TODO-END

# %%
assert same

# %% [markdown]
# ## Step 3. 행 단위 시퀀스로 보는 LSTM 모델
#
# 입력 `(28, 28)` = (timesteps=28 행, features=28 픽셀). LSTM(64) 의 파라미터는 `4×64×(28+64+1)=23,808`.
# 마지막 시점의 은닉 상태(64)를 `Dense(10, softmax)` 로 분류한다.

# %%
# TODO-START: Input(shape=(28, 28)), LSTM(64), Dense(10, softmax) 로 Sequential 모델 생성
model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.LSTM(64),
    layers.Dense(10, activation="softmax"),
])
# TODO-END
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()

# %%
assert model.count_params() == 24458
assert model.output_shape == (None, 10)

# %% [markdown]
# ## Step 4. 학습과 곡선 확인
#
# 시험 데이터는 건드리지 않고 학습 데이터의 10% 를 `validation_split` 으로 검증에 쓴다.
# 교재의 `plot_history` 는 `'mae'` 키를 읽어 `accuracy` 메트릭에서 `KeyError` 가 났다. 아래 함수는 키를 인자로 받는다.

# %%
# TODO-START: model.fit 으로 학습 (epochs(5), batch_size=128, validation_split=0.1) 하여 history 에 저장
history = model.fit(X_train, y_train, epochs=epochs(5), batch_size=128,
                    validation_split=0.1, verbose=2)
# TODO-END


def plot_history(history, metric="accuracy"):
    h = history.history
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(h["loss"], label="train")
    a1.plot(h["val_loss"], label="val")
    a1.set_title("loss")
    a1.legend()
    a2.plot(h[metric], label="train")
    a2.plot(h["val_" + metric], label="val")
    a2.set_title(metric)
    a2.legend()
    plt.show()


plot_history(history)

# %%
assert "val_accuracy" in history.history

# %% [markdown]
# ## Step 5. 시험 데이터 평가와 예측 확인
#
# 5 epoch 이면 시험 정확도가 대략 97~98% 이상이어야 한다(교재는 30 epoch 로 약 98.8%).
# 예측은 `argmax` 로 클래스를 고른다. (10 클래스 softmax 출력이므로 `argmax` 가 맞다. IMDB 의 sigmoid 이진 출력에서는 임계값을 쓴다.)

# %%
# TODO-START: model.evaluate 로 test loss/acc 를 구하고 predict 의 argmax 로 y_pred 를 만든다
loss, acc = model.evaluate(X_test, y_test, verbose=0)
y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
# TODO-END
print(f"test loss={loss:.4f}  acc={acc:.4f}")
print("예측:", y_pred[:10], "정답:", y_test[:10])

# %%
assert y_pred.shape == y_test.shape
assert np.isclose((y_pred == y_test).mean(), acc, atol=1e-4)

wrong = np.where(y_pred != y_test)[0][:6]
if len(wrong):
    _, axes = plt.subplots(1, len(wrong), figsize=(2 * len(wrong), 2.4))
    for ax, i in zip(np.atleast_1d(axes), wrong):
        ax.set_axis_off()
        ax.imshow(X_test[i], cmap="gray")
        ax.set_title(f"y={y_test[i]} p={y_pred[i]}")
    plt.show()

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 이미지의 행 대신 **열**을 시점으로 쓰려면 입력을 어떻게 바꾸면 되는가? (`X.transpose(0, 2, 1)`)
# 2. 같은 문제를 CNN 과 비교하면 파라미터 수와 정확도는 어떻게 다를 것 같은가?
# 3. 정수 레이블 + `sparse_categorical_crossentropy` 와 원-핫 + `categorical_crossentropy` 중 메모리 면에서 유리한 쪽은?
