# %% [markdown]
# # A03-L01 · 배치 정규화(Batch Normalization) CNN
#
# **목표**: Conv → BatchNormalization → ReLU 순서의 CNN 을 만들고, BN 레이어의 파라미터와
# 학습/추론(training=True/False) 동작 차이를 직접 확인한 뒤 BN 유무에 따른 학습 곡선을 비교한다.
#
# **소요 시간**: 15분

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import SMOKE, epochs, load_cifar10

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. CIFAR-10 데이터 준비
# 교재는 원-핫 라벨 + `categorical_crossentropy` 를 쓰지만, 여기서는 정수 라벨 + `sparse_categorical_crossentropy` 를 쓴다
# (결과는 동일하고 `to_categorical` 단계가 필요 없다). 픽셀 정규화(`/255`)는 모델 안의 `Rescaling` 레이어가 맡는다.

# %%
(X_all, y_all), (X_test, y_test) = load_cifar10()
y_all, y_test = y_all.ravel(), y_test.ravel()

# 시간 절약을 위해 전체의 40%(20,000장)로 학습, 10%(5,000장)로 검증, 테스트는 5,000장만 사용
n_tr, n_va = int(len(X_all) * 0.4), int(len(X_all) * 0.1)
X_train, y_train = X_all[:n_tr], y_all[:n_tr]
X_val, y_val = X_all[n_tr:n_tr + n_va], y_all[n_tr:n_tr + n_va]
X_test, y_test = X_test[:5000], y_test[:5000]
print(X_train.shape, X_val.shape, X_test.shape)

# %% [markdown]
# ## Step 2. BN 이 들어간 CNN 만들기
# 블록 하나는 `Conv2D(use_bias=False) → BatchNormalization → Activation('relu') → MaxPooling2D` 이다.
# BN 이 평균을 빼고 `beta` 를 더하므로 바로 앞 Conv 의 bias 는 중복이라 끈다.
# `build_cnn(use_bn=False)` 로 BN 만 뺀 같은 구조도 만들 수 있게 하나의 함수로 작성한다.

# %%
def build_cnn(use_bn=True):
    model = keras.Sequential([layers.Input((32, 32, 3)), layers.Rescaling(1 / 255)])
    for filters in (32, 64, 128, 128):
        # TODO-START: Conv2D(filters, 3, padding='same', use_bias=not use_bn) 를 추가
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=not use_bn))
        # TODO-END
        if use_bn:
            # TODO-START: BatchNormalization() 을 활성화 함수 '앞'에 추가
            model.add(layers.BatchNormalization())
            # TODO-END
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    return model


model_bn = build_cnn(use_bn=True)
model_bn.summary()

# %%
# 확인: 첫 BN 레이어(채널 32)는 gamma, beta, moving_mean, moving_variance 각 32개 = 128 파라미터
bn1 = [l for l in model_bn.layers if isinstance(l, layers.BatchNormalization)][0]
print("BN 파라미터 수:", bn1.count_params())
print("학습되는 변수:", [w.name for w in bn1.trainable_weights])
print("학습되지 않는 변수:", [w.name for w in bn1.non_trainable_weights])
assert bn1.count_params() == 128
assert len(bn1.trainable_weights) == 2 and len(bn1.non_trainable_weights) == 2

# %% [markdown]
# ## Step 3. 학습 모드와 추론 모드의 차이 관찰
# BN 은 **학습 시** 현재 미니배치의 평균/분산으로 정규화하고 이동 평균(moving mean/variance)을 갱신한다.
# **추론 시** 에는 학습 중 쌓아 둔 이동 평균을 고정해서 쓴다. 같은 입력이라도 `training` 값에 따라 출력이 달라진다.

# %%
bn = layers.BatchNormalization()
x = np.random.default_rng(0).normal(loc=5.0, scale=3.0, size=(64, 4)).astype("float32")

# TODO-START: bn(x, training=True) 와 bn(x, training=False) 의 출력을 각각 구하기
out_train = bn(x, training=True).numpy()
out_infer = bn(x, training=False).numpy()
# TODO-END

print("training=True  평균/표준편차:", out_train.mean().round(3), out_train.std().round(3))
print("training=False 평균/표준편차:", out_infer.mean().round(3), out_infer.std().round(3))
print("이동 평균 moving_mean:", bn.moving_mean.numpy().round(3))
assert abs(out_train.mean()) < 0.05 and abs(out_train.std() - 1) < 0.05
assert out_infer.mean() > 1.0  # 이동 평균이 아직 거의 0 이므로 정규화가 덜 된 상태

# %% [markdown]
# ## Step 4. BN 모델 학습
# 교재는 100 epoch(`lr=1e-4`)로 학습해 train acc 1.0 / val acc 약 0.70 의 과대적합을 보여 준다.
# 여기서는 시간 때문에 8 epoch 만 학습하고 BN 이 **없는** 모델과 같은 조건에서 비교한다.

# %%
EPOCHS = epochs(8)
BATCH_SIZE = 128


def compile_and_fit(model):
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                     validation_data=(X_val, y_val), verbose=2)


# TODO-START: BN 모델을 compile_and_fit 으로 학습하고 history 를 hist_bn 에 저장
hist_bn = compile_and_fit(model_bn)
# TODO-END

# %%
model_plain = build_cnn(use_bn=False)
hist_plain = compile_and_fit(model_plain)

# %% [markdown]
# ## Step 5. 학습 곡선 비교와 평가

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, h in (("BN", hist_bn), ("no BN", hist_plain)):
    axes[0].plot(h.history["loss"], label=f"{name} train")
    axes[0].plot(h.history["val_loss"], "--", label=f"{name} val")
    axes[1].plot(h.history["accuracy"], label=f"{name} train")
    axes[1].plot(h.history["val_accuracy"], "--", label=f"{name} val")
axes[0].set_title("loss"); axes[1].set_title("accuracy")
axes[0].legend(); axes[1].legend()
plt.show()

for name, m in (("BN", model_bn), ("no BN", model_plain)):
    loss, acc = m.evaluate(X_test, y_test, verbose=0)
    print(f"{name:6s} test loss={loss:.3f}  acc={acc:.3f}")

# %%
# 확인: BN 모델의 테스트 정확도가 무작위(0.1)보다 충분히 높아야 한다 (정상 모드)
_, acc_bn = model_bn.evaluate(X_test, y_test, verbose=0)
if not SMOKE:
    assert acc_bn > 0.55, acc_bn
    gap = hist_bn.history["accuracy"][-1] - hist_bn.history["val_accuracy"][-1]
    print("BN 모델 train-val 정확도 격차:", round(gap, 3))

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. BN 의 학습 가능한 파라미터(`gamma`, `beta`)와 학습되지 않는 변수(이동 평균/분산)는 각각 무엇인가?
# 2. 추론 때 배치 크기가 1 이어도 BN 이 동작하는 이유는 무엇인가?
# 3. BN 모델도 학습을 오래 하면 과대적합한다. BN 은 "과대적합 방지 기법"보다 무엇에 더 가까운가?
