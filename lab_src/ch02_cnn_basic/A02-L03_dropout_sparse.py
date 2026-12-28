# %% [markdown]
# # A02-L03 · 드롭아웃으로 과대적합 줄이기 + 정수 레이블(sparse) 학습
#
# **목표**: 같은 CNN 에 `Dropout` 을 추가해 과대적합이 줄어드는 것을 비교하고,
# 원-핫 인코딩 없이 정수 레이블과 `sparse_categorical_crossentropy` 로 학습한다.
# (교재 Practice 1-2 드롭아웃, Practice 1-3 다중분류)
#
# **소요 시간**: 30분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from labenv import load_fashion_mnist, epochs, SMOKE

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비
#
# A02-L02 와 같은 전처리(검증 분리 → 정규화 → 채널 축 → 원-핫)를 수행한다.

# %%
(X_train, y_train), (X_test, y_test) = load_fashion_mnist()
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.3, random_state=42)
X_train = X_train.astype('float32')[..., np.newaxis] / 255.
X_val = X_val.astype('float32')[..., np.newaxis] / 255.
X_test = X_test.astype('float32')[..., np.newaxis] / 255.
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_val_oh = keras.utils.to_categorical(y_val, 10)
print(X_train.shape, X_val.shape, X_test.shape)

EPOCHS = epochs(12)
BATCH_SIZE = 128

def plot_history(histories, names):
    plt.figure(figsize=(12, 5))
    for k, metric in enumerate(['loss', 'accuracy'], 1):
        plt.subplot(1, 2, k)
        for h, n in zip(histories, names):
            plt.plot(h.history[metric], label=f'{n} train')
            plt.plot(h.history['val_' + metric], '--', label=f'{n} val')
        plt.xlabel('Epoch')
        plt.ylabel(metric)
        plt.legend()
    plt.show()

# %% [markdown]
# ## Step 2. 기준 모델(드롭아웃 없음) 학습
#
# 비교 기준이 될 모델을 먼저 학습한다. 3개의 `Conv2D+MaxPooling2D` 블록 + `Dense(64)` 구조이다.

# %%
def build_model(dropout=0.0):
    model = keras.Sequential([keras.Input(shape=(28, 28, 1))])
    for f in (16, 32, 64):
        model.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
        model.add(layers.MaxPooling2D(2))
        if dropout > 0:
            # TODO-START: 풀링 뒤에 Dropout(dropout) 레이어 추가
            model.add(layers.Dropout(dropout))
            # TODO-END
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model


base = build_model(dropout=0.0)
base.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
h_base = base.fit(X_train, y_train_oh, epochs=EPOCHS, batch_size=BATCH_SIZE,
                  validation_data=(X_val, y_val_oh), verbose=2)

# %% [markdown]
# ## Step 3. 드롭아웃 모델 학습
#
# `Dropout(0.2)` 는 **학습 중에만** 각 뉴런 출력을 무작위로 20% 끈다(0 으로 만들고 나머지를 1/0.8 배 스케일).
# 추론(`predict`/`evaluate`)에서는 모두 사용한다. 파라미터 수는 늘지 않는다.

# %%
drop = build_model(dropout=0.2)
drop.summary()
assert drop.count_params() == base.count_params() == 60874
assert sum(isinstance(l, layers.Dropout) for l in drop.layers) == 3

# %%
drop.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
h_drop = drop.fit(X_train, y_train_oh, epochs=EPOCHS, batch_size=BATCH_SIZE,
                  validation_data=(X_val, y_val_oh), verbose=2)

# %% [markdown]
# ## Step 4. 과대적합 비교
#
# 두 모델의 학습 곡선을 겹쳐 그리고 `train_acc - val_acc` 격차를 비교한다.

# %%
plot_history([h_base, h_drop], ['no-dropout', 'dropout'])

def gap(h):
    return h.history['accuracy'][-1] - h.history['val_accuracy'][-1]

# TODO-START: 두 모델의 격차(gap)와 마지막 검증 손실을 비교해 gap_base, gap_drop 변수에 저장
gap_base, gap_drop = gap(h_base), gap(h_drop)
# TODO-END
print(f"gap  no-dropout={gap_base:.4f}  dropout={gap_drop:.4f}")
print(f"val_loss  no-dropout={h_base.history['val_loss'][-1]:.4f}  dropout={h_drop.history['val_loss'][-1]:.4f}")

# %%
if not SMOKE:
    assert gap_drop < gap_base, "드롭아웃 모델의 과대적합 격차가 더 작아야 합니다."
print("비교 완료")

# %% [markdown]
# ## Step 5. 정수 레이블 + `sparse_categorical_crossentropy`
#
# 레이블이 `0~9` 정수 그대로라면 원-핫 인코딩 없이 `sparse_categorical_crossentropy` 로 학습한다.
# 원-핫 + `categorical_crossentropy` 와 **수학적으로 같은 손실**이고, 메모리도 절약된다.
# 주의: 교재는 `compile()` 을 먼저 하고 그 뒤에 `build_dropout_model()` 로 모델을 다시 만들어,
# 새 모델이 컴파일되지 않는다. **모델 생성 → 컴파일 → 학습** 순서를 지켜야 한다.

# %%
model = build_model(dropout=0.2)
# TODO-START: loss='sparse_categorical_crossentropy' 로 컴파일 (metrics=['accuracy'])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
# TODO-END
h_sparse = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                     validation_data=(X_val, y_val), verbose=2)

# %% [markdown]
# ## Step 6. 예측 확률 확인과 평가
#
# `predict` 는 클래스 10개의 확률을 반환한다. `argmax` 로 클래스를 고르고 테스트 지표를 계산한다.

# %%
y_pred = model.predict(X_test, verbose=0)
print(np.round(y_pred[0], 4))
y_pred_argmax = np.argmax(y_pred, axis=1)
acc = accuracy_score(y_test, y_pred_argmax)
f1 = f1_score(y_test, y_pred_argmax, average='macro')
print(f"test accuracy={acc:.3f}  macro-f1={f1:.3f}")

# %%
assert y_pred.shape == (len(X_test), 10)
assert np.allclose(y_pred.sum(axis=1), 1.0, atol=1e-4)
if not SMOKE:
    assert acc > 0.88
print("sparse 학습 OK")

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 드롭아웃 모델의 훈련 정확도가 기준 모델보다 낮은데도 검증 성능이 좋아질 수 있는 이유는?
# 2. `Dropout` 을 `Flatten` 뒤 `Dense` 앞에 넣으면 어떤 차이가 있을까? 드롭아웃 비율을 0.5 로 올리면?
# 3. 원-핫 레이블과 정수 레이블은 각각 어떤 손실 함수와 짝을 이루는가?
