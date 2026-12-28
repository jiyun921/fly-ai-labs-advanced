# %% [markdown]
# # A05-L02 · 함수형 API: 다중 입력 · 다중 출력 모델
#
# **목표**: 입력이 둘인 회귀 모델과, 입력 둘/출력 둘인 모델을 함수형 API 로 만들고 `dict` 로 학습시킨다.
#
# **소요시간**: 10분

# %%
import numpy as np
import keras
from keras import layers

from labenv import epochs

keras.utils.set_random_seed(7)
rng = np.random.default_rng(7)

# 교재에는 데이터 정의가 없어 시드를 고정한 합성 데이터를 사용한다
N = 512
X01 = rng.normal(size=(N, 32)).astype("float32")
X02 = rng.normal(size=(N, 128)).astype("float32")
y_reg = (X01[:, :4].sum(axis=1) + 0.5 * X02[:, :4].sum(axis=1)).astype("float32")  # 회귀 목표
y_cls = (y_reg > 0).astype("float32")                                               # 이진 분류 목표
y_vec = np.stack([X01[:, 0], X01[:, 1], X02[:, 0], X02[:, 1]], axis=1)             # 4차원 회귀 목표
print(X01.shape, X02.shape, y_reg.shape, y_vec.shape)

# %% [markdown]
# ## Step 1. 다중 입력 모델 만들기 (교재 p.122)
#
# 입력 `x_input`(32) 과 `y_input`(128) 을 각각 Dense 로 4차원까지 줄인 뒤 `concatenate` 로 이어 붙인다.
# 교재처럼 서브 모델을 만들어 `x.output`, `y.output` 을 쓰는 방법도 되지만 텐서를 직접 연결해도 같다.

# %%
# TODO-START: 두 입력 각각 Dense 블록을 통과시킨 뒤 layers.concatenate 로 합치고 Dense(2) → Dense(1, name="z_output") 연결
inputX = keras.Input(shape=(32,), name="x_input")
x = layers.Dense(8, activation="relu")(inputX)
x = layers.Dense(4, activation="relu")(x)
x_model = keras.Model(inputs=inputX, outputs=x)

inputY = keras.Input(shape=(128,), name="y_input")
y = layers.Dense(64, activation="relu")(inputY)
y = layers.Dense(32, activation="relu")(y)
y = layers.Dense(4, activation="relu")(y)
y_model = keras.Model(inputs=inputY, outputs=y)

combined = layers.concatenate([x_model.output, y_model.output])
z = layers.Dense(2, activation="relu")(combined)
z_output = layers.Dense(1, activation="linear", name="z_output")(z)
model = keras.Model(inputs=[x_model.input, y_model.input], outputs=z_output)
# TODO-END
model.summary()

# %%
assert len(model.inputs) == 2 and model.output_shape == (None, 1)
assert combined.shape[-1] == 8

# %% [markdown]
# ## Step 2. 다중 입력 모델 학습
#
# 입력이 여러 개면 리스트 `[X01, X02]` 로 넘긴다. 교재 코드는 `y_train` 뒤의 쉼표가 빠져 있고
# `callbacks_list` 도 정의되지 않았다. 여기서는 `EarlyStopping` 을 직접 만들어 사용한다.

# %%
callbacks_list = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
# TODO-START: compile(optimizer="adam", loss="mse", metrics=["mae"]) 후 fit([X01, X02], y_reg, ...) 학습 (validation_split=0.2)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
hist = model.fit([X01, X02], y_reg, epochs=epochs(15), batch_size=32,
                 callbacks=callbacks_list, validation_split=0.2, verbose=0)
# TODO-END
print("마지막 loss:", round(hist.history["loss"][-1], 4), " val_mae:", round(hist.history["val_mae"][-1], 4))

# %%
assert hist.history["loss"][-1] <= hist.history["loss"][0]

# %% [markdown]
# ## Step 3. 다중 입력 + 다중 출력 모델 (교재 p.124)
#
# 출력 하나는 4차원 회귀(`y_output`), 다른 하나는 이진 분류(`z_output`)이다.
# **교재 정정**: 이진 교차 엔트로피(`binary_crossentropy`)는 0~1 확률을 기대하므로 출력층 활성화가 `linear` 이면 안 되고
# `sigmoid` 여야 한다.

# %%
inputX = keras.Input(shape=(32,), name="x_input")
inputY = keras.Input(shape=(128,), name="y_input")
hx = layers.Dense(8, activation="relu")(inputX)
hy = layers.Dense(64, activation="relu")(inputY)
combined = layers.concatenate([hx, hy])

# TODO-START: 출력 두 개: Dense(4, relu, name="y_output") 과 Dense(1, sigmoid, name="z_output") 를 combined 에 연결하고 Model 만들기
y_output = layers.Dense(4, activation="relu", name="y_output")(combined)
z_output = layers.Dense(1, activation="sigmoid", name="z_output")(combined)
multi = keras.Model(inputs=[inputX, inputY], outputs=[y_output, z_output])
# TODO-END
print([o.name for o in multi.outputs], multi.output_shape)

# %%
assert len(multi.outputs) == 2

# %% [markdown]
# ## Step 4. 출력별 손실/지표 지정과 dict 학습
#
# `compile` 의 `loss`, `metrics` 와 `fit` 의 입력·정답은 **레이어 name** 을 키로 하는 dict 로 넘긴다.

# %%
# TODO-START: loss/metrics 를 출력 이름 dict 로 지정해 compile 하고, 입력·정답도 dict 로 fit
multi.compile(
    optimizer="adam",
    loss={"y_output": "mse", "z_output": "binary_crossentropy"},
    metrics={"y_output": ["mse"], "z_output": ["acc"]},
)
hist2 = multi.fit(
    {"x_input": X01, "y_input": X02},
    {"y_output": y_vec, "z_output": y_cls},
    epochs=epochs(20), batch_size=64, verbose=0,
)
# TODO-END
print(list(hist2.history.keys()))

# %%
assert "z_output_acc" in hist2.history and "y_output_mse" in hist2.history
print("z_output 정확도:", round(hist2.history["z_output_acc"][-1], 3))

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. Sequential 로는 왜 다중 입력 모델을 만들 수 없는가?
# 2. 출력이 둘일 때 전체 `loss` 는 어떻게 계산되는가? (`loss_weights` 로 조절 가능)
# 3. 이진 분류 출력에 `linear` 활성화 + `binary_crossentropy` 를 쓰면 어떤 문제가 생길까?
