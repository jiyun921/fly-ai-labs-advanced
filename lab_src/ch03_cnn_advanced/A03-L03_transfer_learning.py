# %% [markdown]
# # A03-L03 · 전이학습: 특성 추출(Feature Extraction)과 미세 조정(Fine-tuning)
#
# **목표**: ImageNet 으로 사전학습된 VGG16 을 CIFAR-10 에 적용한다.
# (1) 합성곱 기반(base)을 얼리고 분류기만 학습하는 **특성 추출**, (2) 마지막 블록을 풀어 아주 작은 학습률로
# 재학습하는 **미세 조정**을 구분해서 수행하고, `preprocess_input` 의 필요성을 확인한다.
#
# **소요 시간**: 15분
#
# > 사전학습 가중치(`weights="imagenet"`)는 Codespaces 에서 처음 실행할 때 내려받는다(약 58MB).
# > `LAB_SMOKE=1` 점검 모드에서는 `weights=None` 으로 구조만 확인한다.

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.applications import VGG16
from keras.applications.vgg16 import preprocess_input

from labenv import SMOKE, epochs, load_cifar10

keras.utils.set_random_seed(42)
WEIGHTS = "imagenet" if not SMOKE else None

# %% [markdown]
# ## Step 1. CIFAR-10 부분 데이터 준비
# 전체 50,000장 대신 5,000장으로 학습, 2,000장으로 검증/테스트한다. 정수 라벨(`sparse_categorical_crossentropy`)을 쓴다.

# %%
(X_all, y_all), (X_te, y_te) = load_cifar10()
y_all, y_te = y_all.ravel(), y_te.ravel()
n_tr, n_va = int(len(X_all) * 0.1), int(len(X_all) * 0.04)
X_train, y_train = X_all[:n_tr], y_all[:n_tr]
X_val, y_val = X_all[n_tr:n_tr + n_va], y_all[n_tr:n_tr + n_va]
X_test, y_test = X_te[:2000], y_te[:2000]
print(X_train.shape, X_val.shape, X_test.shape)

# %% [markdown]
# ## Step 2. 사전학습 모델에 맞는 전처리
# 사전학습 모델은 **학습 때와 같은 방식으로** 전처리한 입력을 기대한다. 교재처럼 `/255` 만 하면 VGG16 입력 분포와 어긋난다.
# VGG16 의 `preprocess_input` 은 RGB→BGR 로 바꾸고 ImageNet 채널 평균을 뺀다(0~255 스케일 유지).
# MobileNetV2 의 `preprocess_input` 은 [-1, 1] 로 스케일한다.

# %%
sample = X_train[:4].astype("float32")
# TODO-START: VGG16 의 preprocess_input 을 sample 에 적용해 sample_pp 에 저장 (원본 배열을 덮어쓰지 않도록 복사본을 넘긴다)
sample_pp = preprocess_input(sample.copy())
# TODO-END
print("원본  범위:", sample.min(), sample.max())
print("처리후 범위:", sample_pp.min().round(1), sample_pp.max().round(1), "| 채널 평균:", sample_pp.mean(axis=(0, 1, 2)).round(1))
assert sample_pp.min() < 0 and sample_pp.max() <= 255

# %% [markdown]
# ## Step 3. 특성 추출: base 를 얼리고 분류기만 학습
# `include_top=False` 로 ImageNet 분류 부분(Dense 층)을 빼고 합성곱 부분만 가져온다.
# `base.trainable = False` 는 **compile 전에** 지정한다. 전처리는 모델 안에 넣어 두면 추론 때 실수가 없다.

# %%
base = VGG16(weights=WEIGHTS, include_top=False, input_shape=(32, 32, 3))
# TODO-START: base 의 가중치를 얼리기 (base.trainable = False)
base.trainable = False
# TODO-END


def build_model(base):
    inputs = keras.Input((32, 32, 3))
    x = preprocess_input(inputs)  # 0~255 입력을 VGG16 방식으로 변환 (모델 안에 포함)
    x = base(x, training=False)  # BN/Dropout 이 있는 base 는 추론 모드로 호출하는 것이 안전하다
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs)


model = build_model(base)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
print("학습 가능 가중치 수:", sum(int(np.prod(w.shape)) for w in model.trainable_weights))
# 교재와 같은 값: Dense 3개(131,328 + 16,448 + 650) = 148,426
assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) == 148426

# %%
lrr = keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=2,
                                        factor=0.5, min_lr=1e-5, verbose=1)
hist1 = model.fit(X_train, y_train, epochs=epochs(5), batch_size=128,
                  validation_data=(X_val, y_val), callbacks=[lrr], verbose=2)
loss1, acc1 = model.evaluate(X_test, y_test, verbose=0)
print(f"특성 추출 테스트 정확도: {acc1:.3f}")

# %% [markdown]
# ## Step 4. 미세 조정: 마지막 합성곱 블록만 풀기
# 앞쪽 층은 모서리·질감 같은 범용 특징을, 뒤쪽 층은 데이터셋에 특화된 특징을 담는다.
# 그래서 **block5 만** 풀고, 사전학습 가중치를 망가뜨리지 않도록 **작은 학습률(1e-5)** 로 다시 학습한다.
# `trainable` 을 바꾼 뒤에는 반드시 **다시 compile** 해야 반영된다.

# %%
base.trainable = True
# TODO-START: block5 로 시작하는 이름의 층만 trainable=True, 나머지는 False
for layer in base.layers:
    layer.trainable = layer.name.startswith("block5")
# TODO-END
model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

print("풀린 층:", [l.name for l in base.layers if l.trainable and l.weights])
assert len(base.trainable_weights) == 6  # block5_conv1~3 의 kernel + bias

# %%
hist2 = model.fit(X_train, y_train, epochs=epochs(3), batch_size=128,
                  validation_data=(X_val, y_val), verbose=2)
loss2, acc2 = model.evaluate(X_test, y_test, verbose=0)
print(f"미세 조정 테스트 정확도: {acc2:.3f}  (특성 추출 {acc1:.3f})")

# %% [markdown]
# ## Step 5. 결과 비교

# %%
va = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
tr = hist1.history["accuracy"] + hist2.history["accuracy"]
plt.plot(tr, label="train acc"); plt.plot(va, label="val acc")
plt.axvline(len(hist1.history["accuracy"]) - 0.5, color="gray", ls=":", label="fine-tuning 시작")
plt.legend(); plt.show()

if not SMOKE:
    assert acc1 > 0.40, acc1

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 특성 추출과 미세 조정은 무엇이 다르며, 왜 순서가 "분류기 먼저 → 일부 층 해제" 인가?
# 2. 미세 조정 때 학습률을 10~100배 낮추는 이유는?
# 3. 입력 이미지가 32×32 라 ImageNet(224×224)과 크기가 다르다. 성능을 더 올리려면 무엇을 시도할 수 있는가?
