# %% [markdown]
# # A05-L04 · 오토인코더(서브클래싱): Fashion-MNIST 재구성
#
# **목표**: `keras.Model` 서브클래싱으로 Dense 오토인코더를 만들고, 잠재 차원(latent dim)에 따라 재구성 품질이 달라지는 것을 확인한다.
#
# **소요시간**: 10분

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import SMOKE, load_fashion_mnist, epochs, subset

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비
#
# 오토인코더는 레이블을 쓰지 않는다. 입력 자신이 정답(target)이므로 "정답 없는 비지도 학습"이라기보다
# **입력을 정답으로 쓰는 자기지도(self-supervised) 학습**에 가깝다. 레이블 자리는 `_` 로 버린다.

# %%
(X_train, _), (X_test, _) = load_fashion_mnist()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = subset(X_train, n=512)
X_test = subset(X_test, n=256)
print(X_train.shape, X_test.shape)

# %%
assert X_train.ndim == 3 and X_train.max() <= 1.0

# %% [markdown]
# ## Step 2. Autoencoder 클래스 (교재 p.130)
#
# encoder 는 `Flatten → Dense(latent_dim)`, decoder 는 `Dense(784, sigmoid) → Reshape(28, 28)` 이다.
# 교재 코드는 `self.decoder`, `def call` 의 들여쓰기가 어긋나 있어 그대로는 실행되지 않는다.

# %%
class Autoencoder(keras.Model):
    def __init__(self, latent_dim, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        # TODO-START: encoder = Sequential([Flatten(), Dense(latent_dim, relu)]), decoder = Sequential([Dense(784, sigmoid), Reshape((28, 28))])
        self.encoder = keras.Sequential([
            layers.Flatten(),
            layers.Dense(latent_dim, activation="relu"),
        ])
        self.decoder = keras.Sequential([
            layers.Dense(784, activation="sigmoid"),
            layers.Reshape((28, 28)),
        ])
        # TODO-END

    def call(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder(64)
out = model(X_test[:4])
print(out.shape)

# %%
assert out.shape == (4, 28, 28)
assert float(out.numpy().min()) >= 0.0 and float(out.numpy().max()) <= 1.0   # sigmoid 출력

# %% [markdown]
# ## Step 3. 학습: 입력 = 정답
#
# 손실은 MSE(교재), 정답 자리에 `X_train` 을 한 번 더 넣는다. (교재 결과표의 `loss 0.27` 은 MSE 가 아니라 이진 교차 엔트로피 규모의 값이며,
# 이 구성의 MSE 는 보통 0.01 안팎이다.)

# %%
# TODO-START: compile(optimizer="adam", loss=keras.losses.MeanSquaredError()) 후 fit(X_train, X_train, ...)  (validation_data=(X_test, X_test))
model.compile(optimizer="adam", loss=keras.losses.MeanSquaredError())
hist = model.fit(X_train, X_train, epochs=epochs(10), batch_size=128, shuffle=True,
                 validation_data=(X_test, X_test), verbose=0)
# TODO-END
print("loss: %.4f → %.4f" % (hist.history["loss"][0], hist.history["loss"][-1]))

# %%
assert hist.history["loss"][-1] <= hist.history["loss"][0]
if not SMOKE:
    assert hist.history["val_loss"][-1] < 0.03

# %% [markdown]
# ## Step 4. 재구성 이미지 확인

# %%
encoded_imgs = model.encoder(X_test).numpy()
decoded_imgs = model.decoder(encoded_imgs).numpy()
print("잠재 표현 shape:", encoded_imgs.shape, "→ 복원 shape:", decoded_imgs.shape)

n = 5
fig, axes = plt.subplots(2, n, figsize=(10, 4))
for i in range(n):
    axes[0, i].imshow(X_test[i], cmap="gray"); axes[0, i].set_title("original"); axes[0, i].axis("off")
    axes[1, i].imshow(decoded_imgs[i], cmap="gray"); axes[1, i].set_title("reconstructed"); axes[1, i].axis("off")
plt.show()

# %%
assert encoded_imgs.shape == (len(X_test), 64)

# %% [markdown]
# ## Step 5. 잠재 차원에 따른 재구성 오차 비교
#
# 병목(bottleneck)이 좁을수록 정보 손실이 커서 재구성 오차(MSE)가 커진다. 오토인코더가 "압축"이라는 증거다.

# %%
errors = {}
for d in (8, 64):
    keras.utils.set_random_seed(42)
    ae = Autoencoder(d)
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(X_train, X_train, epochs=epochs(10), batch_size=128, verbose=0)
    errors[d] = ae.evaluate(X_test, X_test, verbose=0)
    print(f"latent_dim={d:3d}  test MSE={errors[d]:.4f}")

# %%
if not SMOKE:
    assert errors[8] > errors[64]

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 잠재 차원을 입력(784)과 같게 만들면 어떤 일이 생길까? (항등 함수를 배울 위험)
# 2. 학습 데이터와 다른 종류의 이미지(예: 손글씨)를 넣으면 재구성이 잘 될까? 왜 한계가 있나?
# 3. 이 오토인코더의 `fit` 에 정답으로 `X_train` 을 넣는 이유를 한 문장으로 설명해 보자.
