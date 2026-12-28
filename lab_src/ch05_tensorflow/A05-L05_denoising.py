# %% [markdown]
# # A05-L05 · 합성곱 오토인코더로 노이즈 제거
#
# **목표**: Fashion-MNIST 에 가우시안 노이즈를 더한 입력으로 깨끗한 이미지를 복원하는 Denoising Autoencoder 를 만든다.
#
# **소요시간**: 15분

# %%
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import SMOKE, load_fashion_mnist, epochs, subset

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비와 채널 축 추가
#
# Conv2D 는 `(N, H, W, C)` 입력을 기대하므로 `[..., tf.newaxis]` 로 채널 축을 붙인다.

# %%
(X_train, _), (X_test, _) = load_fashion_mnist()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = subset(X_train, n=512)
X_test = subset(X_test, n=256)
# TODO-START: X_train, X_test 의 마지막에 채널 축(tf.newaxis)을 추가
X_train = X_train[..., tf.newaxis]
X_test = X_test[..., tf.newaxis]
# TODO-END
print(X_train.shape, X_test.shape)

# %%
assert X_train.shape[1:] == (28, 28, 1)

# %% [markdown]
# ## Step 2. 노이즈 추가
#
# 정규분포 난수에 `noise_factor` 를 곱해 더한 뒤, 0~1 범위를 벗어난 값은 `clip_by_value` 로 잘라 낸다.
# (교재 코드의 줄바꿈 `\` 가 빠져 있어 한 줄로 쓰거나 괄호로 묶어야 한다.)

# %%
noise_factor = 0.2
# TODO-START: X_train_noisy, X_test_noisy 를 "원본 + noise_factor * tf.random.normal(shape)" 로 만들고 [0, 1] 로 clip
X_train_noisy = X_train + noise_factor * tf.random.normal(shape=X_train.shape)
X_test_noisy = X_test + noise_factor * tf.random.normal(shape=X_test.shape)
X_train_noisy = tf.clip_by_value(X_train_noisy, clip_value_min=0.0, clip_value_max=1.0)
X_test_noisy = tf.clip_by_value(X_test_noisy, clip_value_min=0.0, clip_value_max=1.0)
# TODO-END

n = 5
plt.figure(figsize=(10, 2))
for i in range(n):
    ax = plt.subplot(1, n, i + 1)
    plt.imshow(tf.squeeze(X_test_noisy[i]), cmap="gray")
    ax.axis("off")
plt.show()

# %%
assert X_train_noisy.shape == X_train.shape
assert float(tf.reduce_min(X_train_noisy)) >= 0.0 and float(tf.reduce_max(X_train_noisy)) <= 1.0
base_mse = float(tf.reduce_mean(tf.square(X_test_noisy - X_test)))
print("노이즈 이미지와 원본의 MSE:", round(base_mse, 4))

# %% [markdown]
# ## Step 3. Denoise 모델 (교재 p.134)
#
# encoder 는 stride=2 합성곱 두 번으로 `28×28 → 14×14 → 7×7`(채널 8) 로 줄이고,
# decoder 는 `Conv2DTranspose`(stride=2) 두 번으로 `7 → 14 → 28` 로 되돌린 뒤 `Conv2D(1, sigmoid)` 로 픽셀값(0~1)을 만든다.
# `Conv2DTranspose` 는 합성곱의 "역함수"가 아니라 **업샘플링을 학습하는 합성곱**이다(원래 값을 복원하지는 않는다).

# %%
class Denoise(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # TODO-START: encoder: Input(28,28,1), Conv2D(16,3,stride2,same,relu), Conv2D(8,3,stride2,same,relu) / decoder: Conv2DTranspose(8)->Conv2DTranspose(16)->Conv2D(1, sigmoid)
        self.encoder = keras.Sequential([
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(16, (3, 3), activation="relu", padding="same", strides=2),
            layers.Conv2D(8, (3, 3), activation="relu", padding="same", strides=2),
        ])
        self.decoder = keras.Sequential([
            layers.Conv2DTranspose(8, kernel_size=3, strides=2, activation="relu", padding="same"),
            layers.Conv2DTranspose(16, kernel_size=3, strides=2, activation="relu", padding="same"),
            layers.Conv2D(1, kernel_size=(3, 3), activation="sigmoid", padding="same"),
        ])
        # TODO-END

    def call(self, x):
        return self.decoder(self.encoder(x))


model = Denoise()
z = model.encoder(X_test[:2])
print("잠재 표현 shape:", z.shape, "→ 출력:", model(X_test[:2]).shape)

# %%
assert z.shape == (2, 7, 7, 8)
assert model(X_test[:2]).shape == (2, 28, 28, 1)

# %% [markdown]
# ## Step 4. 학습: 입력은 노이즈 이미지, 정답은 깨끗한 이미지
#
# 일반 오토인코더와 달리 `fit(X_noisy, X_clean)` 이다. 이 차이가 "노이즈 제거" 능력을 만든다.

# %%
# TODO-START: compile(adam, MeanSquaredError) 후 fit(X_train_noisy, X_train, ...) (validation_data=(X_test_noisy, X_test))
model.compile(optimizer="adam", loss=keras.losses.MeanSquaredError())
hist = model.fit(X_train_noisy, X_train, epochs=epochs(5), batch_size=128, shuffle=True,
                 validation_data=(X_test_noisy, X_test), verbose=0)
# TODO-END
print("loss: %.4f → %.4f" % (hist.history["loss"][0], hist.history["loss"][-1]))

# %%
assert hist.history["loss"][-1] <= hist.history["loss"][0]

# %% [markdown]
# ## Step 5. 복원 결과와 정량 평가
#
# 교재는 `decoded_imgs` 를 만들기 전에 그림부터 그리는 순서로 적혀 있어 그대로 실행하면 NameError 가 난다. 먼저 복원한 뒤 그린다.

# %%
decoded_imgs = model(X_test_noisy).numpy()
denoised_mse = float(np.mean((decoded_imgs - X_test) ** 2))
print(f"원본 대비 MSE: 노이즈 입력 {base_mse:.4f} → 복원 {denoised_mse:.4f}")

fig, axes = plt.subplots(2, n, figsize=(10, 4))
for i in range(n):
    axes[0, i].imshow(tf.squeeze(X_test_noisy[i]), cmap="gray"); axes[0, i].set_title("original + noise"); axes[0, i].axis("off")
    axes[1, i].imshow(tf.squeeze(decoded_imgs[i]), cmap="gray"); axes[1, i].set_title("reconstructed"); axes[1, i].axis("off")
plt.show()

# %%
if not SMOKE:
    assert denoised_mse < base_mse

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 노이즈 제거 오토인코더에서 입력과 정답이 서로 다른 이유는?
# 2. 노이즈를 한 번도 보지 못한 종류(예: 가려진 패치)가 들어오면 어떻게 될까?
# 3. 오토인코더는 압축·차원 축소·노이즈 제거에 쓰이지만, 학습 데이터와 다른 분포에서는 성능이 떨어진다. 왜 그럴까?
