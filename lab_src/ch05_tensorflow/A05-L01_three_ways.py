# %% [markdown]
# # A05-L01 · Keras 모델 구성 3가지 방법
#
# **목표**: 같은 MNIST CNN 을 Sequential · 함수형 API · 서브클래싱으로 각각 만들고 파라미터 수와 학습 결과가 같음을 확인한다.
#
# **소요시간**: 15분

# %%
import numpy as np
import keras
from keras import layers

from labenv import SMOKE, load_mnist, epochs, subset

keras.utils.set_random_seed(42)

(X_train, y_train), (X_test, y_test) = load_mnist()
X_train = (X_train.astype("float32") / 255.0)[..., np.newaxis]
X_test = (X_test.astype("float32") / 255.0)[..., np.newaxis]
X_train, y_train = subset(X_train, y_train, n=2000)
X_test, y_test = subset(X_test, y_test, n=500)
print(X_train.shape, y_train.shape)

# %% [markdown]
# ## Step 1. Sequential 로 모델 만들기
#
# 교재는 `Conv2D(..., input_shape=(28, 28, 1))` 로 입력 크기를 지정하지만 Keras 3 에서는 경고가 난다.
# 대신 첫 레이어로 `keras.Input(shape=...)` 를 둔다. `add()` 방식과 리스트 방식 두 가지를 모두 만든다.

# %%
# TODO-START: Sequential() 에 Input, Conv2D(64,3), Conv2D(32,3), MaxPooling2D(2, strides=1), Flatten, Dense(32), Dense(10, softmax) 를 add() 로 추가
model_seq = keras.Sequential()
model_seq.add(keras.Input(shape=(28, 28, 1)))
model_seq.add(layers.Conv2D(64, (3, 3), activation="relu"))
model_seq.add(layers.Conv2D(32, (3, 3), activation="relu"))
model_seq.add(layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1)))
model_seq.add(layers.Flatten())
model_seq.add(layers.Dense(32, activation="relu"))
model_seq.add(layers.Dense(10, activation="softmax"))
# TODO-END
model_seq.summary()

# %%
assert model_seq.count_params() == 561_162, "교재 p.117 의 Total params 와 같아야 합니다"

# 리스트로 한 번에 지정하는 방식(교재 p.119)
model_seq2 = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(64, 3, activation="relu"),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(pool_size=2, strides=1),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
assert model_seq2.count_params() == model_seq.count_params()

# %% [markdown]
# ## Step 2. 함수형 API 로 같은 모델 만들기
#
# 레이어를 함수처럼 호출해 텐서를 연결한 뒤 `Model(inputs, outputs)` 로 묶는다.

# %%
# TODO-START: Input 에서 시작해 같은 레이어들을 (x) 호출로 연결하고 keras.Model(inputs=inputs, outputs=outputs) 로 묶기
inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(64, (3, 3), activation="relu")(inputs)
x = layers.Conv2D(32, (3, 3), activation="relu")(x)
x = layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1))(x)
x = layers.Flatten()(x)
x = layers.Dense(32, activation="relu")(x)
outputs = layers.Dense(10, activation="softmax")(x)
model_fn = keras.Model(inputs=inputs, outputs=outputs)
# TODO-END
model_fn.summary()

# %%
assert model_fn.count_params() == 561_162
assert model_fn.output_shape == (None, 10)

# %% [markdown]
# ## Step 3. 서브클래싱으로 같은 모델 만들기
#
# 교재 p.126 코드에는 오류가 있다. `__init__` 안에서 `layers.Flatten()(x)` 처럼 아직 없는 `x` 를 호출하면 안 되며
# (레이어 **객체만** 만들어 둔다), 연결은 `call()` 에서 한다. 손실 이름도 `categorical_crossentropy` 이고,
# 정수 레이블이라면 `sparse_categorical_crossentropy` 를 써야 한다.

# %%
class MnistModel(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # TODO-START: conv1(64,3x3), conv2(32,3x3), maxpool(2x2, strides=1), flat, dense1(32), dense2(10, softmax) 레이어 객체 만들기 (호출 X)
        self.conv1 = layers.Conv2D(64, (3, 3), activation="relu")
        self.conv2 = layers.Conv2D(32, (3, 3), activation="relu")
        self.maxpool = layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1))
        self.flat = layers.Flatten()
        self.dense1 = layers.Dense(32, activation="relu")
        self.dense2 = layers.Dense(10, activation="softmax")
        # TODO-END

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.conv2(x)
        x = self.maxpool(x)
        x = self.flat(x)
        x = self.dense1(x)
        return self.dense2(x)


model_sub = MnistModel()
print("만든 직후 built:", model_sub.built)   # 입력 shape 를 모르므로 가중치가 아직 없다
model_sub(X_train[:1])                      # 실제 데이터로 한 번 호출해야 가중치가 만들어진다
# (Keras 3 에서 서브클래스의 build((None, ...)) 는 하위 레이어를 만들지 못하고 경고만 낸다)
model_sub.summary()

# %%
assert model_sub.count_params() == 561_162

# %% [markdown]
# ## Step 4. 세 모델 학습 비교
#
# 세 모델은 구조가 같으므로 같은 방식으로 `compile` / `fit` 한다.

# %%
results = {}
for name, m in [("sequential", model_seq), ("functional", model_fn), ("subclass", model_sub)]:
    keras.utils.set_random_seed(42)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["acc"])
    m.fit(X_train, y_train, epochs=epochs(3), batch_size=64, validation_split=0.2, verbose=0)
    loss, acc = m.evaluate(X_test, y_test, verbose=0)
    results[name] = acc
    print(f"{name:11s} test acc = {acc:.4f}")

# %%
assert all(0.0 <= a <= 1.0 for a in results.values())
if not SMOKE:   # 정상 모드: 2,000장만 학습해도 세 모델 모두 85% 이상이어야 한다
    assert min(results.values()) > 0.85

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 다중 입력·다중 출력 모델을 만들 수 있는 방법은 세 가지 중 무엇인가? (다음 실습)
# 2. 서브클래싱에서 레이어 객체는 `__init__`, 연결은 `call` 에 두는 이유는?
# 3. 서브클래스 모델은 만든 직후 `summary()` 에 "unbuilt" 로 보이는 이유는?
