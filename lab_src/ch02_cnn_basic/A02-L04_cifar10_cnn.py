# %% [markdown]
# # A02-L04 · 컬러 이미지 분류 — CIFAR-10 CNN
#
# **목표**: 3채널 컬러 이미지(CIFAR-10)를 CNN 으로 분류하면서 흑백 이미지와의 차이(입력 shape, 레이블 shape)를 이해하고,
# 학습 곡선·혼동행렬로 결과를 해석한다. (교재 Practice 1-4)
#
# **소요 시간**: 35분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from labenv import load_cifar10, epochs, SMOKE

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터 로딩과 확인
#
# CIFAR-10 은 32x32 **컬러(RGB 3채널)** 이미지 60,000장(훈련 50,000 / 테스트 10,000), 10개 클래스이다.
# 주목할 점: ① 이미지 shape 이 `(32, 32, 3)` 이라 채널 축을 추가할 필요가 없다. ② 레이블이 `(N, 1)` 2차원이다.

# %%
(X_train, y_train), (X_test, y_test) = load_cifar10()
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
samples = np.random.randint(len(X_train), size=10)
plt.figure(figsize=(12, 5))
for i, idx in enumerate(samples):
    plt.subplot(2, 5, i + 1, xticks=[], yticks=[])
    plt.title(class_names[y_train[idx][0]])
    plt.imshow(X_train[idx])
plt.show()

# %% [markdown]
# ## Step 2. 전처리
#
# 정규화 → 검증 분리(30%) → 레이블을 1차원으로 → 원-핫 인코딩 순서로 진행한다.
# `keras.utils.to_categorical` 은 NumPy 배열을 그대로 반환하므로 교재처럼 `tf.one_hot(...).numpy()` 변환이 필요 없다.

# %%
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.3, random_state=42)

# TODO-START: 레이블을 (N, 1) → (N,) 로 변경 (reshape(-1))
y_train = y_train.reshape(-1)
y_val = y_val.reshape(-1)
y_test = y_test.reshape(-1)
# TODO-END

# TODO-START: to_categorical 로 원-핫 인코딩 (클래스 10개)
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_val_oh = keras.utils.to_categorical(y_val, 10)
y_test_oh = keras.utils.to_categorical(y_test, 10)
# TODO-END

print(X_train.shape, y_train.shape, y_train_oh.shape)
print(X_val.shape, y_val.shape)
print(X_test.shape, y_test.shape)

# %%
assert X_train.shape[1:] == (32, 32, 3)
assert y_train.ndim == 1 and y_train_oh.shape[1] == 10
assert X_train.max() <= 1.0
print("전처리 OK")

# %% [markdown]
# ## Step 3. 교재 모델 구조 확인 vs 수업용 경량 모델
#
# 교재 모델(필터 32-64-256-256, `Dense(256)`)은 파라미터가 **1,022,154개**로, CPU 에서 100 epoch 를 돌리기엔 무겁다.
# 구조는 그대로 두고 필터 수만 줄인 경량 모델(32-64-128-128, `Dense(128)`)로 학습한다.
# 컬러 이미지라서 첫 Conv2D 의 파라미터가 `(3×3×**3**+1)×32 = 896` 인 점을 확인하자.

# %%
def build_model(filters=(32, 64, 256, 256), dense=256, dropout=0.3):
    model = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    for f in filters:
        model.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
        model.add(layers.MaxPooling2D(2))
        # TODO-START: Dropout(dropout) 추가
        model.add(layers.Dropout(dropout))
        # TODO-END
    model.add(layers.Flatten())
    model.add(layers.Dense(dense, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model


textbook_model = build_model()
print("교재 모델 파라미터:", f"{textbook_model.count_params():,}")
assert textbook_model.count_params() == 1022154
assert textbook_model.layers[0].count_params() == 896

model = build_model(filters=(32, 64, 128, 128), dense=128)
model.summary()
print("경량 모델 파라미터:", f"{model.count_params():,}")

# %% [markdown]
# ## Step 4. 컴파일과 학습
#
# 정상 모드: 12 epoch, 배치 128, Adam(1e-3) — CPU 4코어에서 약 3~5분. 교재는 lr=1e-4 로 100 epoch 학습했다.

# %%
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
EPOCHS = epochs(12)
BATCH_SIZE = 128
history = model.fit(X_train, y_train_oh,
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_data=(X_val, y_val_oh), verbose=2)

# %% [markdown]
# ## Step 5. 학습 곡선

# %%
def plot_history(history):
    hist = pd.DataFrame(history.history)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(hist['loss'], label='Train Loss')
    plt.plot(hist['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist['accuracy'], label='Train Accuracy')
    plt.plot(hist['val_accuracy'], label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()


plot_history(history)
print("last val_acc = %.4f" % history.history['val_accuracy'][-1])

# %% [markdown]
# ## Step 6. 예측, 평가 지표, 혼동행렬
#
# 어떤 클래스끼리 많이 혼동되는지(예: cat ↔ dog) 혼동행렬로 확인한다.

# %%
def print_score(y_true, y_pred):
    print('accuracy : %.3f' % accuracy_score(y_true, y_pred))
    print('precision: %.3f' % precision_score(y_true, y_pred, average='macro', zero_division=0))
    print('recall   : %.3f' % recall_score(y_true, y_pred, average='macro', zero_division=0))
    print('f1_score : %.3f' % f1_score(y_true, y_pred, average='macro', zero_division=0))


def plot_matrix(y_true, y_pred):
    plt.figure(figsize=(9, 7))
    cm = confusion_matrix(y_true, y_pred, labels=range(10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('predicted label', fontsize=13)
    plt.ylabel('true label', fontsize=13)
    plt.show()
    return cm


y_pred = model.predict(X_test, verbose=0)
# TODO-START: argmax 로 예측 클래스 번호 구하기
y_pred_argmax = np.argmax(y_pred, axis=1)
# TODO-END
print_score(y_test, y_pred_argmax)
cm = plot_matrix(y_test, y_pred_argmax)

# %%
assert cm.shape == (10, 10) and cm.sum() == len(y_test)
acc = accuracy_score(y_test, y_pred_argmax)
if not SMOKE:
    assert acc > 0.65, "정확도가 낮습니다. 정규화와 레이블 shape 를 확인하세요."
# 가장 많이 혼동된 (정답, 예측) 쌍
off = cm.copy()
np.fill_diagonal(off, 0)
t, p = np.unravel_index(off.argmax(), off.shape)
print(f"최다 혼동: 실제 {class_names[t]} → 예측 {class_names[p]} ({off[t, p]}건)")

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 흑백(Fashion-MNIST)과 컬러(CIFAR-10) 모델에서 입력 shape, 첫 Conv2D 파라미터 수, 레이블 shape 은 어떻게 다른가?
# 2. 같은 CNN 구조로 Fashion-MNIST(약 92%)보다 CIFAR-10 정확도가 낮은 이유는?
# 3. 혼동행렬에서 가장 혼동이 큰 클래스 쌍은 무엇이고, 왜 그럴까?
