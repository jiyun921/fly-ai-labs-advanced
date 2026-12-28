# %% [markdown]
# # A01-L01 · 단순 선형회귀: 경사하강법에서 Keras Dense 까지
#
# **목표**: 뉴런 1개(`Dense(1)`)가 `y = w·x + b` 를 경사하강법으로 학습하는 과정을 NumPy 로 직접 구현해 보고, 같은 일을 Keras 로 수행한다.
# **소요 시간**: 15분

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import SMOKE, epochs

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비와 시각화
# 점 6개는 모두 직선 `y = x + 6` 위에 있다. 즉 정답은 **w = 1, b = 6** 이다. 학습이 이 값을 찾아가는지 지켜본다.

# %%
X = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
print(X.shape, y.shape)

plt.plot(X, y, "ro")
plt.show()

# %% [markdown]
# ## Step 2. 경사하강법 직접 구현 (순전파 → 손실 → 기울기 → 갱신)
# 손실 `L = mean((ŷ - y)²)` 이므로 `∂L/∂w = mean(2(ŷ - y)·x)`, `∂L/∂b = mean(2(ŷ - y))` 이다.
# 학습률 `lr = 0.05` 로 200번 갱신한다.

# %%
w, b = 0.0, 0.0
lr = 0.05
losses = []
for step in range(200):
    # TODO-START: 순전파로 y_hat = w*X + b 를 계산하고 손실(MSE) 계산
    y_hat = w * X + b
    loss = np.mean((y_hat - y) ** 2)
    # TODO-END
    # TODO-START: dw, db (MSE 의 기울기) 를 계산
    dw = np.mean(2 * (y_hat - y) * X)
    db = np.mean(2 * (y_hat - y))
    # TODO-END
    w -= lr * dw
    b -= lr * db
    losses.append(loss)

print(f"w={w:.3f}, b={b:.3f}, loss={losses[-1]:.6f}")

# %%
assert losses[-1] < losses[0]
assert abs(w - 1) < 0.1 and abs(b - 6) < 0.2, "200번 갱신 후 w≈1, b≈6 이어야 합니다"

# %% [markdown]
# ## Step 3. Keras 모델 만들기: `Dense(1)`
# Keras 3 에서는 첫 층에 `input_shape` 를 넣지 않고 `keras.Input(shape=...)` 를 모델 맨 앞에 둔다.
# 파라미터는 `w` 1개 + `b` 1개 = 2개다.

# %%
def build_linear():
    # TODO-START: keras.Input(shape=(1,)) 과 Dense(1) 로 Sequential 모델 구성
    model = keras.Sequential([
        keras.Input(shape=(1,)),
        layers.Dense(1),
    ])
    # TODO-END
    return model


model = build_linear()
model.summary()

# %%
assert model.count_params() == 2

# %% [markdown]
# ## Step 4. 컴파일과 학습 (30 에포크 vs 충분한 에포크)
# 교재는 `epochs=30` 으로 학습해서 `w≈2.0, b≈2.5` (정답 1, 6 과 거리가 멀다)에서 멈춘다.
# 데이터가 6개라 `batch_size=32` 면 **1 에포크 = 갱신 1번**이기 때문이다. 에포크를 늘려 비교한다.

# %%
def train(n_epochs):
    keras.utils.set_random_seed(42)
    m = build_linear()
    # TODO-START: optimizer='sgd', loss='mse', metrics=['mae'] 로 compile
    m.compile(optimizer="sgd", loss="mse", metrics=["mae"])
    # TODO-END
    h = m.fit(X, y, epochs=n_epochs, verbose=0)
    return m, h


m30, h30 = train(epochs(30))
m1000, h1000 = train(epochs(1000))
for name, m, h in [("30 epochs", m30, h30), ("1000 epochs", m1000, h1000)]:
    w_, b_ = m.get_weights()
    print(f"{name}: w={w_[0, 0]:.3f} b={b_[0]:.3f} loss={h.history['loss'][-1]:.4f}")

# %%
if not SMOKE:
    w_, b_ = m1000.get_weights()
    assert abs(w_[0, 0] - 1) < 0.05 and abs(b_[0] - 6) < 0.1

# %% [markdown]
# ## Step 5. 학습 곡선, 예측, 직선 시각화
# 입력은 배치 차원이 필요하므로 한 개의 값도 `[[10.0]]` 처럼 2차원으로 넣는다. 정답은 `10 + 6 = 16` 이다.

# %%
plt.plot(range(1, len(h1000.history["loss"]) + 1), h1000.history["loss"], color="blue", label="train_loss")
plt.yscale("log")
plt.xlabel("epochs")
plt.ylabel("loss")
plt.legend()
plt.show()

# %%
X_new = np.array([[10.0]])
print("30 epochs   :", m30.predict(X_new, verbose=0).ravel())
print("1000 epochs :", m1000.predict(X_new, verbose=0).ravel(), "(정답 16)")

y_line = m1000.predict(X.reshape(-1, 1), verbose=0)
plt.plot(X, y, "ro")
plt.plot(X, y_line, "g--")
plt.show()

# %%
assert m1000.predict(X_new, verbose=0).shape == (1, 1)
if not SMOKE:
    assert abs(m1000.predict(X_new, verbose=0)[0, 0] - 16) < 0.5

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 손으로 구현한 경사하강법의 `w, b` 와 Keras SGD 의 결과를 같은 에포크 수로 비교하면 왜 다른가? (힌트: 학습률 기본값 0.01, 초깃값)
# 2. `epochs=30` 으로는 부족했다. `loss` 곡선만 보고 "더 학습해야 한다" 고 판단하는 기준은 무엇인가?
# 3. 학습률을 1.0 으로 키우면 어떤 일이 생길까? 직접 실험해 보자.
