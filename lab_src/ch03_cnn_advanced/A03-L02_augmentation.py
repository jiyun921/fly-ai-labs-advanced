# %% [markdown]
# # A03-L02 · 데이터 증강(Data Augmentation)과 모델 저장/복원
#
# **목표**: Keras 3 전처리 레이어(`Rescaling`, `RandomFlip`, `RandomRotation`, `RandomTranslation`, `RandomZoom`)로
# 증강을 모델 안에 넣고, 증강 유무에 따른 학습 곡선을 비교한다. `ModelCheckpoint`, `.keras` 저장/로딩도 연습한다.
#
# **소요 시간**: 15분
#
# > 교재의 dogs-vs-cats 폴더 데이터와 `ImageDataGenerator` 대신, 같은 이진 분류인 CIFAR-10 의 고양이(3) vs 개(5)와
# > 증강 레이어를 사용한다.

# %%
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

from labenv import SMOKE, epochs, load_cifar10

keras.utils.set_random_seed(42)
Path("temp").mkdir(exist_ok=True)

# %% [markdown]
# ## Step 1. 고양이 vs 개 이진 분류 데이터 만들기
# CIFAR-10 에서 클래스 3(cat), 5(dog)만 골라 라벨을 cat=0, dog=1 로 바꾼다.
# 데이터가 적을수록 증강 효과가 잘 보이므로 학습 3,000장만 쓴다.

# %%
(X_all, y_all), (X_te, y_te) = load_cifar10()


def pick_cat_dog(X, y):
    y = y.ravel()
    # TODO-START: y 가 3 또는 5 인 샘플만 골라 X, 라벨(5 → 1, 3 → 0) 을 반환
    mask = (y == 3) | (y == 5)
    return X[mask], (y[mask] == 5).astype("float32")
    # TODO-END


Xc, yc = pick_cat_dog(X_all, y_all)
Xt, yt = pick_cat_dog(X_te, y_te)
if SMOKE:  # 난수 데이터에는 클래스가 고르게 있지 않을 수 있으므로 라벨을 새로 만든다
    yc = (np.arange(len(Xc)) % 2).astype("float32"); yt = (np.arange(len(Xt)) % 2).astype("float32")
n_tr = min(3000, int(len(Xc) * 0.6))
n_va = min(1000, int(len(Xc) * 0.2))
X_train, y_train = Xc[:n_tr], yc[:n_tr]
X_val, y_val = Xc[n_tr:n_tr + n_va], yc[n_tr:n_tr + n_va]
X_test, y_test = Xt, yt
print(X_train.shape, X_val.shape, X_test.shape, "dog 비율:", y_train.mean().round(2))
assert set(np.unique(y_train)) <= {0.0, 1.0}

# %% [markdown]
# ## Step 2. 증강 레이어 구성과 시각화
# 교재의 `ImageDataGenerator(rotation_range=20, width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.05,
# horizontal_flip=True, fill_mode='reflect')` 에 대응하는 Keras 3 레이어다.
# `RandomRotation(factor)` 의 factor 는 **회전 비율**(1.0 = 360°)이므로 ±20° 는 `20/360` 이다.
# 이 레이어들은 `training=True` 일 때만 변환하고 추론 때는 입력을 그대로 통과시킨다.

# %%
# TODO-START: Sequential 로 RandomFlip("horizontal"), RandomRotation(20/360), RandomTranslation(0.1, 0.1), RandomZoom(0.05) 구성
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(20 / 360, fill_mode="reflect"),
    layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
    layers.RandomZoom(0.05, fill_mode="reflect"),
])
# TODO-END

img = X_train[:1].astype("float32")
fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
for i, ax in enumerate(axes.ravel()):
    out = img if i == 0 else augment(img, training=True).numpy()
    ax.imshow(out[0].astype("uint8")); ax.axis("off")
    ax.set_title("original" if i == 0 else f"aug {i}")
plt.show()

same = np.allclose(augment(img, training=False).numpy(), img)
print("training=False 에서 입력 그대로인가?", same)
assert same

# %% [markdown]
# ## Step 3. 증강 포함 모델 vs 증강 없는 모델
# 증강은 **학습 데이터에만** 적용해야 한다. 모델 안에 레이어로 넣으면 `fit` 에서만 켜지고
# `evaluate/predict` 에서는 자동으로 꺼지므로 검증/테스트 데이터를 따로 처리할 필요가 없다.

# %%
def build_model(use_aug):
    model = keras.Sequential([layers.Input((32, 32, 3))])
    if use_aug:
        model.add(augment)
    model.add(layers.Rescaling(1 / 255))
    for f in (32, 64, 128):
        model.add(layers.Conv2D(f, 3, activation="relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid"))  # 이진 분류: 출력 1개 + sigmoid
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


EPOCHS = epochs(20)
ckpt_path = "temp/cat_dog_aug.weights.h5"  # Keras 3: 가중치 파일은 .weights.h5 로 끝나야 한다
# TODO-START: val_loss 기준 최고 가중치만 저장하는 ModelCheckpoint(ckpt_path, save_weights_only=True, save_best_only=True, monitor='val_loss')
checkpoint = keras.callbacks.ModelCheckpoint(ckpt_path, save_weights_only=True,
                                             save_best_only=True, monitor="val_loss")
# TODO-END

model_aug = build_model(True)
hist_aug = model_aug.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
                         batch_size=64, callbacks=[checkpoint], verbose=2)

# %%
model_raw = build_model(False)
hist_raw = model_raw.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
                         batch_size=64, verbose=2)

# %% [markdown]
# ## Step 4. 학습 곡선 비교

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, h in (("augment", hist_aug), ("no augment", hist_raw)):
    axes[0].plot(h.history["loss"], label=f"{name} train")
    axes[0].plot(h.history["val_loss"], "--", label=f"{name} val")
    axes[1].plot(h.history["accuracy"], label=f"{name} train")
    axes[1].plot(h.history["val_accuracy"], "--", label=f"{name} val")
axes[0].set_title("loss"); axes[1].set_title("accuracy")
axes[0].legend(); axes[1].legend()
plt.show()

for name, h in (("augment", hist_aug), ("no augment", hist_raw)):
    gap = h.history["accuracy"][-1] - h.history["val_accuracy"][-1]
    print(f"{name:11s} 마지막 epoch train-val 정확도 격차 = {gap:.3f}")

# %% [markdown]
# ## Step 5. 체크포인트 복원, 모델 저장/로딩
# 교재의 `model.save('x.h5')`, `model.save('폴더')`(SavedModel) 는 Keras 3 에서 다음과 같이 바뀌었다.
# - 전체 모델: `model.save("x.keras")` / `keras.models.load_model("x.keras")`  (`.h5` 는 레거시)
# - 가중치만: `*.weights.h5`
# - TF SavedModel 폴더가 필요하면 `model.export("폴더")` (추론 전용)

# %%
model_aug.load_weights(ckpt_path)
loss, acc = model_aug.evaluate(X_test, y_test, verbose=0)
print(f"최고 가중치 복원 후 테스트 loss={loss:.3f}, acc={acc:.3f}")

# TODO-START: model_aug.save('temp/cat_dog.keras') 로 저장하고 keras.models.load_model 로 mymodel 에 로딩
model_aug.save("temp/cat_dog.keras")
mymodel = keras.models.load_model("temp/cat_dog.keras")
# TODO-END

pred_a = model_aug.predict(X_test[:32], verbose=0)
pred_b = mymodel.predict(X_test[:32], verbose=0)
assert np.allclose(pred_a, pred_b, atol=1e-5)
print("저장/로딩 후 예측 일치 확인")
if not SMOKE:
    assert acc > 0.58, acc

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 증강 레이어가 `evaluate` 에서 동작하지 않는 이유와 그것이 왜 필요한가?
# 2. 고양이/개 이미지에 `RandomFlip("vertical")` 을 쓰면 안 되는 이유는? (숫자 6/9 인식이라면?)
# 3. 증강을 쓰면 train 정확도와 val 정확도 격차가 어떻게 변했는가?
