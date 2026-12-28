# %% [markdown]
# # A05-L08 · MNIST 사용자 정의 학습 루프 (GradientTape + @tf.function)
#
# **목표**: `tf.data` 로 배치를 만들고, `train_step`/`test_step` 을 직접 작성해 `model.fit` 없이 MNIST CNN 을 학습한다.
#
# **소요시간**: 15분

# %%
import numpy as np
import tensorflow as tf
import keras
from keras import layers

from labenv import SMOKE, load_mnist, epochs, subset

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 준비와 tf.data.Dataset (교재 p.144)
#
# 0~1 정규화 → 채널 축 추가 → `tf.data.Dataset.from_tensor_slices(...).shuffle().batch()`.
# 교재의 `from tensorflow.data import Dataset` 대신 `tf.data.Dataset` 으로 쓰는 것이 일반적이다.

# %%
(X_train, y_train), (X_test, y_test) = load_mnist()
# TODO-START: float32 로 바꿔 255 로 나눠 정규화하고, reshape(-1, 28, 28, 1) 로 채널 축 추가
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)
# TODO-END
X_train, y_train = subset(X_train, y_train, n=512)
X_test, y_test = subset(X_test, y_test, n=256)
print(X_train.min(), X_train.max(), X_train.shape, X_test.shape)

# TODO-START: train_ds(shuffle 10000 + batch 64), test_ds(batch 64) 를 tf.data.Dataset 으로 만들기
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(10000, seed=42).batch(64)
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(64)
# TODO-END

# %%
images, labels = next(iter(train_ds))
assert images.shape[1:] == (28, 28, 1) and images.shape[0] <= 64
assert float(tf.reduce_max(images)) <= 1.0

# %% [markdown]
# ## Step 2. 모델, 손실 함수, 옵티마이저, 메트릭
#
# 모델은 함수형 API. 교재는 변수 이름을 `input` 으로 써 파이썬 내장 함수를 가리는데 `inputs` 로 바꾼다.
# 정수 레이블이므로 `SparseCategoricalCrossentropy`. `Mean`/`SparseCategoricalAccuracy` 는 값이 **누적**되는 객체이다.

# %%
inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(32, 3, activation="relu")(inputs)
x = layers.Conv2D(64, 3, activation="relu")(x)
x = layers.Flatten()(x)
x = layers.Dense(128, activation="relu")(x)
outputs = layers.Dense(10, activation="softmax")(x)
model = keras.Model(inputs, outputs)
model.summary()

# TODO-START: SparseCategoricalCrossentropy 손실, Adam 옵티마이저, train/test 용 Mean 과 SparseCategoricalAccuracy 메트릭 생성
loss_function = keras.losses.SparseCategoricalCrossentropy()
optimizer = keras.optimizers.Adam()
train_loss = keras.metrics.Mean()
train_acc = keras.metrics.SparseCategoricalAccuracy()
test_loss = keras.metrics.Mean()
test_acc = keras.metrics.SparseCategoricalAccuracy()
# TODO-END

# %%
assert model.count_params() == 4_738_826

# %% [markdown]
# ## Step 3. train_step / test_step
#
# `@tf.function` 은 파이썬 함수를 **계산 그래프로 추적(tracing)** 해 두고 이후에는 그래프로 실행해 빠르게 한다.
# 추적 중에만 파이썬 `print` 가 실행된다는 점으로 확인할 수 있다. 학습 단계는 `training=True` 로 호출하고,
# 테스트 단계는 gradient 를 계산하지 않는다.

# %%
@tf.function
def train_step(images, labels):
    print("  (tracing train_step)")        # 추적될 때만 출력됨
    # TODO-START: tape 안에서 model(images, training=True) 와 loss 계산 → gradient → optimizer.apply_gradients → 메트릭 갱신
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = loss_function(labels, predictions)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    train_loss(loss)
    train_acc(labels, predictions)
    # TODO-END


@tf.function
def test_step(images, labels):
    predictions = model(images, training=False)
    loss = loss_function(labels, predictions)
    test_loss(loss)
    test_acc(labels, predictions)

# %% [markdown]
# ## Step 4. 학습 루프
#
# 교재 코드는 메트릭을 에폭마다 초기화하지 않아 출력 값이 **누적 평균**이 된다. 에폭 시작 때 `reset_state()` 를 호출해야
# 해당 에폭의 값이 나온다.

# %%
EPOCHS = epochs(3)
history = []
for epoch in range(EPOCHS):
    # TODO-START: 에폭마다 네 메트릭의 reset_state() 호출
    for m in (train_loss, train_acc, test_loss, test_acc):
        m.reset_state()
    # TODO-END
    for images, labels in train_ds:
        train_step(images, labels)
    for test_images, test_labels in test_ds:
        test_step(test_images, test_labels)
    history.append((float(train_loss.result()), float(train_acc.result()),
                    float(test_loss.result()), float(test_acc.result())))
    print("{}, loss: {:.5f}, acc: {:.5f}, test_loss: {:.5f}, test_acc: {:.5f}".format(epoch + 1, *history[-1]))

# %%
assert len(history) == EPOCHS
assert history[-1][0] <= history[0][0] + 1e-6   # 학습 손실이 줄어든다
if not SMOKE:
    assert history[-1][3] > 0.97                # 정상 모드: 테스트 정확도 97% 이상

# %% [markdown]
# ## Step 5. `model.fit` 과의 비교와 추적 횟수 확인
#
# `fit` 이 내부에서 하는 일이 바로 위의 루프이다. 같은 입력 shape 로 다시 호출하면 추적이 일어나지 않지만, 입력 shape 가 바뀌면
# (마지막 배치 크기가 다른 경우 등) 재추적이 한 번 더 일어날 수 있다.

# %%
n_before = train_step.experimental_get_tracing_count() if hasattr(train_step, "experimental_get_tracing_count") else None
for images, labels in train_ds.take(2):
    train_step(images, labels)
n_after = train_step.experimental_get_tracing_count() if hasattr(train_step, "experimental_get_tracing_count") else None
print("추적 횟수:", n_before, "→", n_after)

# %%
if n_before is not None:
    assert n_after <= n_before + 1   # 같은 shape 의 배치로는 매번 재추적하지 않는다

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `train_step` 안에서 `print` 가 처음에만 찍히는 이유는? 학습 로그를 찍으려면 어떻게 해야 하는가? (`tf.print`)
# 2. 메트릭을 reset 하지 않으면 출력 값은 무엇의 평균이 되는가?
# 3. 이 루프에서 Dropout/BatchNorm 이 있다면 `training=True/False` 를 왜 구분해야 하는가?
