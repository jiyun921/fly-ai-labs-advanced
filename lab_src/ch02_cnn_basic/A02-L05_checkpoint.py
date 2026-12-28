# %% [markdown]
# # A02-L05 · ModelCheckpoint 콜백으로 최적 가중치 저장·복원
#
# **목표**: `ModelCheckpoint` 콜백으로 검증 손실이 개선될 때마다 가중치를 저장하고,
# 학습 후 최상의 가중치를 복원해 평가한다. Keras 3 의 저장 파일 규칙(`.weights.h5`, `.keras`)을 익힌다. (교재 Practice 1-5)
#
# **소요 시간**: 20분

# %%
import os
import numpy as np
import keras
from keras import layers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from labenv import load_cifar10, epochs, SMOKE

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터와 모델 준비
#
# L04 와 같은 CIFAR-10 전처리와 경량 CNN 을 사용한다.

# %%
(X_train, y_train), (X_test, y_test) = load_cifar10()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
y_train, y_test = y_train.reshape(-1), y_test.reshape(-1)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.3, random_state=42)
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_val_oh = keras.utils.to_categorical(y_val, 10)


def build_model():
    model = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    for f in (32, 64, 128, 128):
        model.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
        model.add(layers.MaxPooling2D(2))
        model.add(layers.Dropout(0.3))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    return model


model = build_model()
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy', metrics=['accuracy'])
print(X_train.shape, model.count_params())

# %% [markdown]
# ## Step 2. 콜백 준비
#
# - `save_best_only=True` + `monitor='val_loss'` : 검증 손실이 **이전 최저값보다 낮아질 때만** 저장
# - `save_weights_only=True` : 가중치만 저장. **Keras 3 에서는 파일명이 `.weights.h5` 로 끝나야 한다.**
#   (교재의 `temp/cifar_10.ckpt` 는 Keras 3 에서 `ValueError` 가 발생한다.)

# %%
os.makedirs('checkpoints', exist_ok=True)
checkpoint_path = 'checkpoints/cifar_10.weights.h5'
if os.path.exists(checkpoint_path):
    os.remove(checkpoint_path)

# TODO-START: ModelCheckpoint(checkpoint_path, save_weights_only=True, save_best_only=True, monitor='val_loss')
checkpoint = callbacks.ModelCheckpoint(checkpoint_path,
                                       save_weights_only=True,
                                       save_best_only=True,
                                       monitor='val_loss')
# TODO-END
print(type(checkpoint).__name__, checkpoint.monitor)

# %% [markdown]
# ## Step 3. 콜백을 지정하고 학습

# %%
EPOCHS = epochs(10)
# TODO-START: fit() 의 callbacks 인수에 checkpoint 를 리스트로 전달
history = model.fit(X_train, y_train_oh,
                    epochs=EPOCHS, batch_size=128,
                    validation_data=(X_val, y_val_oh),
                    callbacks=[checkpoint], verbose=2)
# TODO-END

# %%
assert os.path.exists(checkpoint_path), "체크포인트 파일이 생성되지 않았습니다."
best_epoch = int(np.argmin(history.history['val_loss'])) + 1
print(f"val_loss 최소 epoch = {best_epoch}, 값 = {min(history.history['val_loss']):.4f}")
print(f"마지막 epoch val_loss = {history.history['val_loss'][-1]:.4f}")

# %% [markdown]
# ## Step 4. 최상의 가중치 복원과 평가
#
# 마지막 epoch 의 가중치가 최상이라는 보장은 없다. 저장된 최상 가중치를 `load_weights()` 로 복원해 테스트 성능을 비교한다.

# %%
def evaluate(m):
    pred = np.argmax(m.predict(X_test, verbose=0), axis=1)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average='macro')


last_acc, last_f1 = evaluate(model)
# TODO-START: model.load_weights(checkpoint_path) 로 최상 가중치를 복원
model.load_weights(checkpoint_path)
# TODO-END
best_acc, best_f1 = evaluate(model)
print(f"마지막 epoch : acc={last_acc:.3f} f1={last_f1:.3f}")
print(f"최상 가중치  : acc={best_acc:.3f} f1={best_f1:.3f}")

# %%
val_loss_restored = model.evaluate(X_val, y_val_oh, verbose=0)[0]
assert abs(val_loss_restored - min(history.history['val_loss'])) < 1e-3
print("복원된 모델의 val_loss 가 기록된 최소값과 일치합니다.")

# %% [markdown]
# ## Step 5. (참고) 모델 전체를 `.keras` 로 저장·로딩
#
# 가중치만 저장하면 로딩 전에 같은 구조의 모델을 다시 만들어야 한다.
# `model.save('*.keras')` 는 구조·가중치·컴파일 정보를 한 파일에 저장하며, `keras.models.load_model()` 한 줄로 복원한다.

# %%
model.save('checkpoints/cifar_10.keras')
loaded = keras.models.load_model('checkpoints/cifar_10.keras')
p1, p2 = model.predict(X_test[:50], verbose=0), loaded.predict(X_test[:50], verbose=0)
assert np.allclose(p1, p2, atol=1e-5)
print("load_model 결과가 원본과 동일")

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `save_best_only=False` 로 바꾸면 파일은 어떻게 되는가? 파일명에 `{epoch:02d}` 를 넣으면?
# 2. 최상 가중치를 복원한 모델과 마지막 epoch 모델의 테스트 성능 차이가 작은 이유는?
# 3. 가중치만 저장하는 방식과 모델 전체를 저장하는 방식은 언제 각각 유리한가?
