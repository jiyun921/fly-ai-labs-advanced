# %% [markdown]
# # A01-L06 · 이미지 다중 분류: Fashion-MNIST 를 Dense 로
#
# **목표**: 28×28 이미지를 784 차원 벡터로 펼쳐 완전연결층(Dense)만으로 10-클래스 분류 모델을 학습하고, 정규화·원-핫·검증 분리·혼동 행렬 평가를 수행한다.
# **소요 시간**: 25분
#
# > Fashion-MNIST 는 정상 모드에서 Keras 가 내려받는다(수 MB). `LAB_SMOKE=1` 에서는 같은 shape 의 난수 데이터로 코드 동작만 확인한다.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from labenv import SMOKE, epochs, load_fashion_mnist

keras.utils.set_random_seed(42)
np.random.seed(42)

# %% [markdown]
# ## Step 1. 데이터 로딩과 이미지 확인

# %%
(X_train, y_train), (X_test, y_test) = load_fashion_mnist()
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
samples = np.random.randint(len(X_train), size=9)
plt.figure(figsize=(6, 5))
for i, idx in enumerate(samples):
    plt.subplot(3, 3, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(X_train[idx], cmap="gray")
    plt.title(class_names[y_train[idx]])
plt.show()

# %% [markdown]
# ## Step 2. 검증 분리, 정규화, 펼치기, 원-핫
# 훈련 데이터의 30% 를 검증용으로 분리한다(`validation_data` 로 사용). 픽셀(0~255)은 255 로 나눠 0~1 로 만들고, `(N, 28, 28)` 을 `(N, 784)` 로 펼친다.

# %%
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
print(X_train.shape, X_val.shape)

# %%
# TODO-START: float32 로 바꾸고 255 로 나눈 뒤 reshape(-1, 784) 로 펼치기 (X_train, X_val, X_test 모두)
X_train = X_train.astype("float32").reshape(-1, 28 * 28) / 255.0
X_val = X_val.astype("float32").reshape(-1, 28 * 28) / 255.0
X_test = X_test.astype("float32").reshape(-1, 28 * 28) / 255.0
# TODO-END
# TODO-START: to_categorical 로 y_train, y_val, y_test 를 원-핫(10 클래스)으로 변환
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_val_oh = keras.utils.to_categorical(y_val, 10)
y_test_oh = keras.utils.to_categorical(y_test, 10)
# TODO-END
print(X_train.shape, X_train.max(), X_train.min(), y_train_oh.shape)

# %%
assert X_train.shape[1] == 784 and X_train.max() <= 1.0 and X_train.min() >= 0.0
assert y_train_oh.shape == (len(X_train), 10)

# %% [markdown]
# ## Step 3. 모델과 컴파일
# 교재 코드는 `Flatten(input_shape=(784,))` 뒤에 `Dense(..., input_shape=...)` 를 또 지정했는데, 이미 1차원인 입력에 Flatten 은 무의미하고 교재의 `summary` 결과(Flatten 층 없음)와도 맞지 않는다. 입력을 직접 펼쳤으므로 `keras.Input(shape=(784,))` 만 쓴다.
# 파라미터: 784·64+64 = 50,240, 64·32+32 = 2,080, 32·10+10 = 330 → 52,650.

# %%
def build_model():
    # TODO-START: Input(784) → Dense(64, relu) → Dense(32, relu) → Dense(10, softmax)
    model = keras.Sequential([
        keras.Input(shape=(784,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    # TODO-END
    return model


model = build_model()
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss="categorical_crossentropy", metrics=["acc"])
model.summary()

# %%
assert model.count_params() == 52650

# %% [markdown]
# ## Step 4. 학습과 학습 곡선
# 교재는 100 에포크를 사용했지만 실습에서는 20 에포크로 줄인다(정확도 차이는 작다).

# %%
history = model.fit(X_train, y_train_oh, epochs=epochs(20), batch_size=64,
                    validation_data=(X_val, y_val_oh), verbose=0)
h = history.history
print(f"train acc={h['acc'][-1]:.4f} val acc={h['val_acc'][-1]:.4f}")

hist = pd.DataFrame(h)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
hist[["loss", "val_loss"]].plot(ax=ax[0])
hist[["acc", "val_acc"]].plot(ax=ax[1])
plt.show()

# %% [markdown]
# ## Step 5. 예측과 평가 (혼동 행렬, 지표)

# %%
y_prob = model.predict(X_test, verbose=0)
print(y_prob[0].round(3), y_prob[0].sum().round(3))
# TODO-START: argmax 로 예측 클래스 y_pred 구하기
y_pred = np.argmax(y_prob, axis=1)
# TODO-END

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred, labels=range(10)), annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("predicted label")
plt.ylabel("true label")
plt.show()

acc = accuracy_score(y_test, y_pred)
print(f"accuracy : {acc:.3f}")
print(f"precision: {precision_score(y_test, y_pred, average='macro', zero_division=0):.3f}")
print(f"recall   : {recall_score(y_test, y_pred, average='macro', zero_division=0):.3f}")
print(f"f1       : {f1_score(y_test, y_pred, average='macro', zero_division=0):.3f}")

# %%
n_rows, n_cols = 3, 8
plt.figure(figsize=(n_cols * 2, n_rows * 2))
for i in range(n_rows * n_cols):
    plt.subplot(n_rows, n_cols, i + 1)
    plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
    plt.axis("off")
    plt.title(f"{class_names[y_pred[i]]}\n({class_names[y_test[i]]})", fontsize=8)
plt.show()

# %%
assert y_pred.shape == y_test.shape
if not SMOKE:
    assert acc > 0.82, "20 에포크 Dense 모델의 테스트 정확도는 0.82 이상이어야 합니다"

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 이미지를 펼치면(784 차원) 어떤 정보가 사라지는가? 이것이 다음 장(CNN)의 동기다.
# 2. 가장 많이 혼동되는 클래스 쌍은 무엇이며 이유는 무엇일까? (Shirt / T-shirt / Pullover)
# 3. 훈련 정확도와 검증 정확도의 차이는 얼마인가? 과대적합의 신호인가?
