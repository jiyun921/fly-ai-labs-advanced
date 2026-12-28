# %% [markdown]
# # A05-L03 · 유용한 레이어와 모델 저장(.keras)
#
# **목표**: `GlobalAveragePooling2D` 와 `Conv1D` 의 출력 shape 를 확인하고, Keras 3 의 `.keras` 저장 형식으로 모델을 저장·복원한다.
#
# **소요시간**: 10분

# %%
import os
import shutil

import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(3)
workdir = "_a05l03_out"   # 실습이 끝나면 마지막 셀에서 삭제
os.makedirs(workdir, exist_ok=True)

# %% [markdown]
# ## Step 1. GlobalAveragePooling2D vs Flatten (교재 p.127)
#
# `GlobalAveragePooling2D` 는 각 feature map(채널)의 값을 **평균 1개**로 줄인다. 출력은 `(N, 채널 수)` 로,
# `Flatten` 처럼 1차원이 되지만 `Flatten` 은 모든 위치 값을 그대로 펼치므로 뒤따르는 Dense 의 파라미터가 입력 크기에 비례해 늘어난다.

# %%
def make_cnn(head):
    m = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(strides=2),
    ])
    # TODO-START: head 가 "gap" 이면 GlobalAveragePooling2D(), "flatten" 이면 Flatten() 을 추가
    if head == "gap":
        m.add(layers.GlobalAveragePooling2D())
    else:
        m.add(layers.Flatten())
    # TODO-END
    m.add(layers.Dense(1, activation="sigmoid"))
    return m


m_gap, m_flat = make_cnn("gap"), make_cnn("flatten")
print("GAP 출력 shape :", m_gap.layers[-2].output.shape, "| 전체 파라미터:", m_gap.count_params())
print("Flatten 출력   :", m_flat.layers[-2].output.shape, "| 전체 파라미터:", m_flat.count_params())

# %%
assert m_gap.layers[-2].output.shape[-1] == 32
assert m_gap.count_params() == 9_601
assert m_flat.count_params() - m_gap.count_params() == 12 * 12 * 32 - 32   # Dense 입력 4,608 vs 32

# %% [markdown]
# ## Step 2. Conv1D 로 시계열 다루기 (교재 p.128)
#
# 입력 `(타임스텝 10, 특징 4)` 를 Conv1D(커널 3) 두 번 → MaxPooling1D(2) → Flatten → Dense(1) 로 처리한다.
# `padding="valid"` 이므로 Conv1D 한 번마다 길이가 `커널-1 = 2` 씩 줄어든다.

# %%
# TODO-START: Input(10, 4) → Conv1D(128,3,relu) → Conv1D(64,3,relu) → MaxPooling1D(2) → Flatten → Dense(1)
conv1d = keras.Sequential([
    keras.Input(shape=(10, 4)),
    layers.Conv1D(128, 3, activation="relu"),
    layers.Conv1D(64, 3, activation="relu"),
    layers.MaxPooling1D(2),
    layers.Flatten(),
    layers.Dense(1),
])
# TODO-END
for l in conv1d.layers:
    print(f"{l.name:16s} {l.output.shape}")

# %%
assert conv1d.layers[0].output.shape == (None, 8, 128)
assert conv1d.layers[1].output.shape == (None, 6, 64)
assert conv1d.output_shape == (None, 1)

# 가짜 시계열로 학습이 되는지만 확인
rng = np.random.default_rng(3)
Xs = rng.normal(size=(256, 10, 4)).astype("float32")
ys = Xs[:, -3:, 0].mean(axis=1)
conv1d.compile(optimizer="adam", loss="mse")
h = conv1d.fit(Xs, ys, epochs=3, batch_size=32, verbose=0)
print("loss:", [round(v, 3) for v in h.history["loss"]])

# %% [markdown]
# ## Step 3. 모델 구조 시각화(선택)
#
# `keras.utils.plot_model` 은 `pydot` 과 Graphviz 가 필요하다. 설치돼 있지 않으면 `summary()` 로 대신한다.

# %%
try:
    keras.utils.plot_model(conv1d, to_file=os.path.join(workdir, "conv1d.png"), show_shapes=True)
    print("plot_model 성공")
except Exception as e:  # pydot/graphviz 미설치
    print("plot_model 사용 불가 → summary() 로 대체:", type(e).__name__)
    conv1d.summary()

# %% [markdown]
# ## Step 4. `.keras` 로 저장하고 불러오기
#
# Keras 3 의 `model.save()` 는 `.keras`(권장) 또는 `.h5` 만 허용한다. TF SavedModel 디렉터리가 필요하면 `model.export(path)`.
# 서브클래싱 모델은 클래스를 알려 줘야 불러올 수 있으므로 `@keras.saving.register_keras_serializable()` 과 `get_config` 를 둔다.

# %%
path = os.path.join(workdir, "conv1d.keras")
# TODO-START: conv1d.save(path) 로 저장하고 keras.models.load_model(path) 로 복원
conv1d.save(path)
restored = keras.models.load_model(path)
# TODO-END
np.testing.assert_allclose(conv1d.predict(Xs[:5], verbose=0), restored.predict(Xs[:5], verbose=0), rtol=1e-5, atol=1e-6)
print("복원 모델 예측이 원본과 동일")


@keras.saving.register_keras_serializable(package="lab")
class TinyNet(keras.Model):
    def __init__(self, units=8, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.d1 = layers.Dense(units, activation="relu")
        self.d2 = layers.Dense(1)

    def call(self, x):
        return self.d2(self.d1(x))

    def get_config(self):
        return {**super().get_config(), "units": self.units}


tiny = TinyNet(units=8)
tiny(Xs[:, 0, :])            # 한 번 호출해 가중치를 만든다(build)
tiny.save(os.path.join(workdir, "tiny.keras"))
tiny2 = keras.models.load_model(os.path.join(workdir, "tiny.keras"))
np.testing.assert_allclose(tiny(Xs[:3, 0, :]), tiny2(Xs[:3, 0, :]), rtol=1e-5, atol=1e-6)
print(type(tiny2).__name__, "복원 성공")

try:
    conv1d.save(os.path.join(workdir, "saved_model_dir"))
except ValueError as e:
    print("확장자 없는 저장은 Keras 3 에서 오류 →", str(e)[:60], "...")

# %%
assert os.path.exists(path)
shutil.rmtree(workdir, ignore_errors=True)

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `GlobalAveragePooling2D` 를 쓰면 Flatten 보다 파라미터가 줄어드는 이유는?
# 2. 서브클래싱 모델 저장에 `register_keras_serializable` 과 `get_config` 가 필요한 이유는?
# 3. TF Serving 용 SavedModel 이 필요하면 어떤 메서드를 써야 하는가?
