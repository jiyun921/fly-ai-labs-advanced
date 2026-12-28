# %% [markdown]
# # A00-L01 · 딥러닝 실습 환경 점검
#
# **목표**: Codespaces 에서 TensorFlow/Keras 가 동작하는지 확인하고 아주 작은 신경망을 학습해 본다.
# **소요 시간**: 10분

# %%
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from labenv import SMOKE, epochs

# %% [markdown]
# ## Step 1. 버전과 장치 확인
# TensorFlow/Keras 버전과 사용 가능한 장치(CPU/GPU)를 출력합니다.

# %%
print("TensorFlow", tf.__version__)
print("Keras     ", keras.__version__)
devices = tf.config.list_physical_devices()
print(devices)
# TODO-START: CPU 장치가 하나 이상 있는지 assert 하세요 (tf.config.list_physical_devices("CPU"))
assert len(tf.config.list_physical_devices("CPU")) >= 1
# TODO-END

# %% [markdown]
# ## Step 2. 텐서 연산 확인
# NumPy 배열을 텐서로 바꾸어 행렬 곱을 실행합니다.

# %%
a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
# TODO-START: a 와 a 의 전치(tf.transpose)를 행렬 곱(tf.matmul)한 결과를 b 에 저장하세요
b = tf.matmul(a, tf.transpose(a))
# TODO-END
print(b.numpy())
assert b.shape == (2, 2)

# %% [markdown]
# ## Step 3. 미니 모델 학습
# y = 2x + 1 관계의 데이터를 뉴런 1개짜리 모델로 학습합니다.

# %%
keras.utils.set_random_seed(42)
X = np.linspace(-1, 1, 64).reshape(-1, 1).astype("float32")
y = 2 * X + 1

model = keras.Sequential([
    keras.Input(shape=(1,)),
    # TODO-START: 유닛 1개인 Dense 층을 추가하세요
    layers.Dense(1),
    # TODO-END
])
model.compile(optimizer=keras.optimizers.Adam(0.1), loss="mse")
hist = model.fit(X, y, epochs=epochs(200), verbose=0)
print("최종 loss:", round(hist.history["loss"][-1], 5))

# %% [markdown]
# ## Step 4. 예측 확인
# x=0.5 일 때 예측값이 2*0.5+1=2.0 에 가까운지 확인합니다.

# %%
pred = float(model.predict(np.array([[0.5]], dtype="float32"), verbose=0)[0, 0])
print("예측:", round(pred, 3))
if not SMOKE:
    assert abs(pred - 2.0) < 0.1

# %% [markdown]
# ### 정리 / 생각해 보기
# 1. `model.summary()` 의 파라미터 수가 2 인 이유는?
# 2. 학습률(0.1)을 0.0001 로 바꾸면 어떤 일이 생길까?
