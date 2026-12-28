# %% [markdown]
# # A02-L01 · 합성곱·풀링 연산과 출력 크기/파라미터 수 계산
#
# **목표**: NumPy 로 합성곱(Convolution)과 최대 풀링(Max Pooling)을 직접 구현하고,
# 패딩(padding)·스트라이드(stride)에 따른 출력 크기와 Conv2D 파라미터 수를 공식으로 계산해 Keras 결과와 비교한다.
#
# **소요 시간**: 25분

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import load_fashion_mnist, SMOKE

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 합성곱 연산 직접 구현하기
#
# 합성곱 층의 연산은 필터(커널)를 입력 위에서 `stride` 칸씩 옮기며
# **겹친 원소끼리 곱한 뒤 모두 더하는 것**이다. (딥러닝에서의 "합성곱"은 필터를 뒤집지 않는 교차상관이다.)
# `conv2d(x, kernel, stride, padding)` 함수의 핵심 줄(해당 윈도우와 커널의 곱의 합)을 완성한다.

# %%
def conv2d(x, kernel, stride=1, padding=0):
    """2차원 입력 x(H, W), 정사각 커널(K, K)에 대한 단일 채널 합성곱."""
    if padding:
        x = np.pad(x, padding)  # 0 으로 사방을 덧댄다 (zero padding)
    k = kernel.shape[0]
    out = (x.shape[0] - k) // stride + 1
    result = np.zeros((out, out), dtype=np.float32)
    for i in range(out):
        for j in range(out):
            window = x[i * stride:i * stride + k, j * stride:j * stride + k]
            # TODO-START: window 와 kernel 의 원소별 곱의 합을 result[i, j] 에 저장
            result[i, j] = np.sum(window * kernel)
            # TODO-END
    return result


x = np.array([[1, 2, 3, 0, 1],
              [0, 1, 2, 3, 1],
              [1, 0, 1, 2, 2],
              [2, 1, 0, 1, 0],
              [0, 1, 3, 2, 1]], dtype=np.float32)
k = np.array([[1, 0, -1],
              [1, 0, -1],
              [1, 0, -1]], dtype=np.float32)   # 세로 경계선 검출 필터
print(conv2d(x, k))

# %%
# 확인: 왼쪽 위 3x3 영역 = (1+0+1) - (3+2+1) = -4
out = conv2d(x, k)
assert out.shape == (3, 3)
assert out[0, 0] == -4.0 and out[0, 2] == 2.0 and out[1, 0] == 0.0
print("합성곱 구현 OK")

# %% [markdown]
# ## Step 2. 출력 크기 공식과 패딩·스트라이드
#
# 출력 한 변의 크기는 입력 `W`, 필터 `K`, 패딩 `P`, 스트라이드 `S` 에 대해
# $$O = \lfloor (W - K + 2P) / S \rfloor + 1$$
# 이다. `padding='valid'` 는 `P=0`, `padding='same'`(stride=1)은 출력이 입력과 같아지도록 패딩한다.
# 공식을 함수로 만들고 직접 구현한 `conv2d` 와 Keras `Conv2D` 의 출력 크기를 비교한다.

# %%
def out_size(w, k, p=0, s=1):
    # TODO-START: 출력 크기 공식 (정수 나눗셈 // 사용)
    return (w - k + 2 * p) // s + 1
    # TODO-END


# 28x28 입력, 3x3 필터
print("valid  :", out_size(28, 3, p=0, s=1))   # 26
print("same   :", out_size(28, 3, p=1, s=1))   # 28
print("stride2:", out_size(28, 3, p=1, s=2))   # 14

img = np.random.rand(28, 28).astype(np.float32)
kern = np.random.rand(3, 3).astype(np.float32)
for p, s in [(0, 1), (1, 1), (1, 2)]:
    assert conv2d(img, kern, stride=s, padding=p).shape == (out_size(28, 3, p, s),) * 2

# Keras 로 확인: 입력 (배치 1, 28, 28, 채널 1)
batch = img[np.newaxis, ..., np.newaxis]
for pad, s in [("valid", 1), ("same", 1), ("same", 2)]:
    y = layers.Conv2D(4, 3, strides=s, padding=pad)(batch)
    print(f"Conv2D padding={pad:5s} strides={s} ->", y.shape)

# %%
assert out_size(28, 3, 0, 1) == 26 and out_size(28, 3, 1, 1) == 28 and out_size(7, 2, 0, 2) == 3
print("출력 크기 공식 OK")

# %% [markdown]
# ## Step 3. 최대 풀링(Max Pooling)
#
# 풀링은 `pool_size` 창 안에서 최댓값(평균 풀링은 평균)만 남겨 크기를 줄인다.
# **학습되는 파라미터가 없고**, 채널 수는 그대로다. 기본 `strides` 는 `pool_size` 와 같다.
# 홀수 크기(7)를 2x2 로 풀링하면 `padding='valid'` 이므로 마지막 한 줄이 버려져 3 이 된다.

# %%
def max_pool2d(x, size=2):
    out = x.shape[0] // size
    result = np.zeros((out, out), dtype=x.dtype)
    for i in range(out):
        for j in range(out):
            # TODO-START: size x size 창의 최댓값을 구해 result[i, j] 에 저장
            result[i, j] = x[i * size:(i + 1) * size, j * size:(j + 1) * size].max()
            # TODO-END
    return result


fm = conv2d(x, k, padding=1)          # 5x5 특성맵
print(fm)
print(max_pool2d(fm))                 # 2x2 (5//2)

# Keras 와 비교
keras_pool = layers.MaxPooling2D(2)(fm[np.newaxis, ..., np.newaxis])[0, ..., 0].numpy()
assert np.allclose(max_pool2d(fm), keras_pool)
print("최대 풀링 OK, 7 ->", layers.MaxPooling2D(2)(np.zeros((1, 7, 7, 1), "float32")).shape[1])

# %% [markdown]
# ## Step 4. 실제 이미지에 필터 적용 — 특성맵(Feature Map)
#
# 세로/가로 경계선 필터를 Fashion-MNIST 이미지 한 장에 적용해 특성맵을 시각화한다.
# CNN 은 이런 필터의 값을 **학습으로 찾는다**.

# %%
(X_tr, y_tr), _ = load_fashion_mnist()
sample = X_tr[0].astype("float32") / 255.0

vertical = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
horizontal = vertical.T
maps = {"original": sample,
        "vertical edge": conv2d(sample, vertical, padding=1),
        "horizontal edge": conv2d(sample, horizontal, padding=1)}

fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, (name, m) in zip(axes, maps.items()):
    ax.imshow(m, cmap="gray")
    ax.set_title(name)
    ax.axis("off")
plt.show()
assert maps["vertical edge"].shape == (28, 28)

# %% [markdown]
# ## Step 5. 파라미터 수 계산 → `model.summary()` 와 일치시키기
#
# - Conv2D: `(K × K × C_in + 1) × C_out` (+1 은 필터별 편향)
# - Dense: `(입력 수 + 1) × 출력 수`
# - Pooling / Flatten / Dropout: 0
#
# 교재의 Fashion-MNIST CNN(60,874개)을 손으로 계산해 Keras 와 비교한다.

# %%
def conv_params(k, c_in, c_out):
    # TODO-START: Conv2D 파라미터 수 공식
    return (k * k * c_in + 1) * c_out
    # TODO-END


def dense_params(n_in, n_out):
    # TODO-START: Dense 파라미터 수 공식
    return (n_in + 1) * n_out
    # TODO-END


manual = [conv_params(3, 1, 16), conv_params(3, 16, 32), conv_params(3, 32, 64),
          dense_params(3 * 3 * 64, 64), dense_params(64, 10)]
print(manual, sum(manual))

model = keras.Sequential([
    keras.Input((28, 28, 1)),
    layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.summary()

# %%
assert manual == [160, 4640, 18496, 36928, 650]
assert sum(manual) == model.count_params() == 60874
print("파라미터 수 일치:", model.count_params())

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 입력 32x32, 필터 5x5, `padding=0`, `stride=1` 이면 출력 크기는? 입력 채널이 3, 필터가 8개면 파라미터 수는?
# 2. 같은 입력을 Dense 층(출력 64)에 넣을 때와 Conv2D(필터 16개, 3x3)에 넣을 때 파라미터 수를 비교해 보자. 합성곱의 "가중치 공유"는 무엇이 다른가?
# 3. 28 → 14 → 7 → 3 으로 줄어드는 과정에서 풀링이 버리는 정보는 무엇인가?
