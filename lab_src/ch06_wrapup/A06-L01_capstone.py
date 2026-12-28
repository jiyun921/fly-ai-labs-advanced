# %% [markdown]
# # A06-L01 · 미니 캡스톤: Fashion-MNIST 분류 모델 개선·검증·저장
#
# **목표**: 베이스라인 모델을 만들고 한 가지 개선(드롭아웃)을 적용해 비교한 뒤, 저장·재로딩·예측까지 수행한다.
# **소요 시간**: 30분

# %%
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from labenv import SMOKE, epochs, load_fashion_mnist, subset

keras.utils.set_random_seed(42)
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

# %% [markdown]
# ## Step 1. 데이터 준비
# 0~1 범위로 정규화하고 CNN 입력 shape (N, 28, 28, 1) 로 맞춥니다.

# %%
(X_train, y_train), (X_test, y_test) = load_fashion_mnist()
X_train, y_train = subset(X_train, y_train, n=2000)
X_test, y_test = subset(X_test, y_test, n=500)
# TODO-START: 0~1 로 정규화(float32)하고 마지막에 채널 축을 추가해 (N, 28, 28, 1) 로 만드세요
X_train = (X_train.astype("float32") / 255.0)[..., None]
X_test = (X_test.astype("float32") / 255.0)[..., None]
# TODO-END
print(X_train.shape, X_test.shape)
assert X_train.shape[1:] == (28, 28, 1) and X_train.max() <= 1.0

# %% [markdown]
# ## Step 2. 베이스라인 CNN 학습
# 모델을 만드는 함수를 정의하고 드롭아웃 없는 베이스라인을 학습합니다.

# %%
def build(dropout=0.0):
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        # TODO-START: Conv2D(32, 3, relu) -> MaxPooling2D -> Flatten 을 순서대로 쌓으세요
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        # TODO-END
        layers.Dropout(dropout),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


base = build(0.0)
h0 = base.fit(X_train, y_train, epochs=epochs(5), batch_size=64, validation_split=0.2, verbose=2)
base_acc = base.evaluate(X_test, y_test, verbose=0)[1]
print("baseline test acc:", round(base_acc, 4))

# %% [markdown]
# ## Step 3. 개선 모델(드롭아웃) 학습과 비교
# 같은 조건에서 `Dropout(0.4)` 만 바꿔 학습하고 두 모델의 테스트 정확도를 비교합니다.

# %%
keras.utils.set_random_seed(42)
# TODO-START: build(dropout=0.4) 로 모델을 만들어 같은 방식으로 학습하고 improved 에 저장하세요
improved = build(0.4)
h1 = improved.fit(X_train, y_train, epochs=epochs(5), batch_size=64, validation_split=0.2, verbose=2)
# TODO-END
imp_acc = improved.evaluate(X_test, y_test, verbose=0)[1]
print(f"baseline {base_acc:.4f}  vs  dropout {imp_acc:.4f}")

# %% [markdown]
# ## Step 4. 오분류 분석
# 예측과 정답이 다른 샘플의 개수와 가장 많이 틀린 클래스를 확인합니다.

# %%
pred = improved.predict(X_test, verbose=0).argmax(axis=1)
# TODO-START: 오분류 샘플의 인덱스를 wrong 에 저장하세요 (pred != y_test)
wrong = np.where(pred != y_test)[0]
# TODO-END
print("오분류 개수:", len(wrong))
if len(wrong):
    worst = np.bincount(y_test[wrong], minlength=10).argmax()
    print("가장 많이 틀린 클래스:", CLASSES[worst])

# %% [markdown]
# ## Step 5. 저장 · 재로딩 · 예측
# Keras 3 의 `.keras` 형식으로 저장하고 다시 불러와 같은 예측이 나오는지 확인합니다.

# %%
import tempfile
from pathlib import Path

path = Path(tempfile.gettempdir()) / "capstone_fashion.keras"
improved.save(path)
# TODO-START: keras.models.load_model 로 path 를 불러와 restored 에 저장하세요
restored = keras.models.load_model(path)
# TODO-END
same = np.allclose(improved.predict(X_test[:20], verbose=0), restored.predict(X_test[:20], verbose=0), atol=1e-5)
print("저장/로딩 결과 동일:", same)
assert same

# %% [markdown]
# ### 정리 / 보고
# 아래 세 줄을 마크다운 셀에 직접 작성해 보세요. (1) 어떤 개선을 했는가 (2) 정확도가 어떻게 변했는가 (3) 다음에 시도할 개선 한 가지
