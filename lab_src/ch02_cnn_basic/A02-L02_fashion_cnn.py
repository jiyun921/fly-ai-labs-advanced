# %% [markdown]
# # A02-L02 · 흑백 이미지 분류 — Fashion-MNIST CNN 과 과대적합 관찰
#
# **목표**: Conv2D + MaxPooling2D 로 CNN 을 구성해 Fashion-MNIST 10개 클래스를 분류하고,
# 학습 곡선에서 **과대적합(overfitting)** 을 직접 확인한다. (교재 Practice 1-1)
#
# **소요 시간**: 30분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from labenv import load_fashion_mnist, epochs, SMOKE

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터 로딩과 이미지 확인
#
# Fashion-MNIST 는 28x28 흑백 이미지 70,000장(훈련 60,000 / 테스트 10,000)이다.
# 랜덤으로 9장을 골라 클래스 이름과 함께 표시한다.

# %%
(X_train, y_train), (X_test, y_test) = load_fashion_mnist()
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
samples = np.random.randint(len(X_train), size=9)
plt.figure(figsize=(6, 6))
for i, idx in enumerate(samples):
    plt.subplot(3, 3, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(X_train[idx], cmap='gray')
    plt.title(class_names[y_train[idx]])
plt.show()

# %% [markdown]
# ## Step 2. 전처리 — 검증 분리, 정규화, 채널 축 추가, 원-핫 인코딩
#
# 1. 훈련 데이터의 30% 를 검증용(validation)으로 분리한다.
# 2. 픽셀값 0~255 를 255 로 나눠 0~1 로 정규화(min-max)한다.
# 3. Conv2D 입력은 `(batch, height, width, channel)` 이므로 흑백 이미지에 채널 축(=1)을 추가한다.
# 4. `categorical_crossentropy` 를 쓰기 위해 레이블을 원-핫 인코딩한다.
#    (교재는 `y_train_oh` 를 만드는 코드를 생략했다.)

# %%
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.3, random_state=42)

# TODO-START: float32 로 바꾸고 255. 로 나누어 0~1 로 정규화 (X_train, X_val, X_test 모두)
X_train = X_train.astype('float32') / 255.
X_val = X_val.astype('float32') / 255.
X_test = X_test.astype('float32') / 255.
# TODO-END

# TODO-START: `[..., np.newaxis]` 로 채널 축 추가 → (N, 28, 28, 1)
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]
# TODO-END

# TODO-START: keras.utils.to_categorical(y, 10) 로 원-핫 인코딩
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_val_oh = keras.utils.to_categorical(y_val, 10)
y_test_oh = keras.utils.to_categorical(y_test, 10)
# TODO-END

print('X_train :', X_train.shape, ' X_val :', X_val.shape, ' X_test :', X_test.shape)
print('min/max :', X_train.min(), X_train.max())

# %%
assert X_train.ndim == 4 and X_train.shape[1:] == (28, 28, 1)
assert X_train.max() <= 1.0 and X_train.min() >= 0.0
assert y_train_oh.shape == (len(X_train), 10)
print("전처리 OK")

# %% [markdown]
# ## Step 3. CNN 모델 만들기
#
# `Conv2D(3x3, same) → MaxPooling2D(2)` 블록을 3번 쌓고(필터 16 → 32 → 64),
# `Flatten → Dense(64) → Dense(10, softmax)` 로 분류한다.
# Keras 3 에서는 첫 레이어의 `input_shape=` 인자 대신 `keras.Input(shape=...)` 을 사용한다.

# %%
def build_model():
    model = keras.Sequential()
    model.add(keras.Input(shape=(28, 28, 1)))
    # TODO-START: Conv2D(16, 3, padding='same', relu) + MaxPooling2D(2) 블록 3개(필터 16, 32, 64)
    for f in (16, 32, 64):
        model.add(layers.Conv2D(filters=f, kernel_size=3, strides=(1, 1),
                                padding='same', activation='relu'))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=2))
    # TODO-END
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model


model = build_model()
model.summary()

# %%
assert model.output_shape == (None, 10)
assert model.count_params() == 60874          # Lab A02-L01 에서 손으로 계산한 값
print("파라미터 수 =", model.count_params())

# %% [markdown]
# ## Step 4. 컴파일과 학습
#
# 정상 모드에서는 15 epoch 를 학습한다 (CPU 4코어 기준 2~3분). 교재는 30 epoch 였지만,
# 15 epoch 만으로도 train/val 격차가 충분히 벌어진다.

# %%
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

EPOCHS = epochs(15)
BATCH_SIZE = 128
history = model.fit(X_train, y_train_oh,
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_data=(X_val, y_val_oh), verbose=2)

# %% [markdown]
# ## Step 5. 학습 곡선과 과대적합 진단
#
# 훈련 손실은 계속 내려가는데 검증 손실이 다시 올라가기 시작하면 과대적합이다.
# 곡선을 그리고 훈련/검증 정확도 격차를 계산한다.

# %%
def plot_history(history):
    hist = pd.DataFrame(history.history)
    hist['epoch'] = history.epoch
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.plot(hist['epoch'], hist['loss'], label='Train Loss')
    plt.plot(hist['epoch'], hist['val_loss'], label='Val Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.plot(hist['epoch'], hist['accuracy'], label='Train Accuracy')
    plt.plot(hist['epoch'], hist['val_accuracy'], label='Val Accuracy')
    plt.legend()
    plt.show()


plot_history(history)

# TODO-START: 마지막 epoch 의 훈련 정확도와 검증 정확도의 차이(gap)를 계산
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
gap = train_acc - val_acc
# TODO-END
best_epoch = int(np.argmin(history.history['val_loss'])) + 1
print(f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  gap={gap:.4f}")
print(f"val_loss 가 최소인 epoch = {best_epoch} / {EPOCHS}")

# %%
if not SMOKE:
    assert val_acc > 0.86, "검증 정확도가 너무 낮습니다. 전처리(정규화/채널 축)를 확인하세요."
    assert gap > 0.02, "과대적합 격차가 관찰되지 않았습니다(보통 0.04 이상)."
print("학습 곡선 진단 완료")

# %% [markdown]
# ## Step 6. 테스트 평가
#
# 테스트 데이터로 예측하고 정확도·정밀도·재현율·F1 을 계산한다(다중 분류이므로 `average='macro'`).

# %%
def print_score(y_true, y_pred):
    print('accuracy : %.3f' % accuracy_score(y_true, y_pred))
    print('precision: %.3f' % precision_score(y_true, y_pred, average='macro', zero_division=0))
    print('recall   : %.3f' % recall_score(y_true, y_pred, average='macro', zero_division=0))
    print('f1_score : %.3f' % f1_score(y_true, y_pred, average='macro', zero_division=0))


y_pred = model.predict(X_test, verbose=0)
y_pred_argmax = np.argmax(y_pred, axis=1)
print(y_pred_argmax[:10], y_test[:10])
print_score(y_test, y_pred_argmax)

# %%
assert y_pred.shape == (len(X_test), 10)
assert np.allclose(y_pred.sum(axis=1), 1.0, atol=1e-4)   # softmax 출력의 합은 1
print("예측 OK")

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 학습 곡선에서 과대적합이 시작된 epoch 는 어디인가? 근거(어느 곡선의 어떤 변화)를 설명해 보자.
# 2. 풀링 층을 하나 제거하면 `Flatten` 이후 파라미터 수가 어떻게 변하는가? 과대적합에는 어떤 영향이 있을까?
# 3. 다음 Lab 에서는 이 모델에 Dropout 을 추가한다. 어떤 곡선이 어떻게 달라질 것으로 예상하는가?
