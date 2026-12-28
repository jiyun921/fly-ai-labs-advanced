# %% [markdown]
# # A01-L05 · 다중 분류: 펭귄 종 분류
#
# **목표**: 범주형 특성 인코딩, Min-Max 스케일링, 원-핫 레이블, `softmax` + `categorical_crossentropy` 로 3-클래스 분류 모델을 학습하고 `argmax` 로 해석한다.
# **소요 시간**: 25분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from labenv import SMOKE, data_path, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 데이터 확인과 결측치 삭제
# 교재 코드는 읽은 DataFrame 을 `diabetes` 라는 변수에 담고 이후 `penguins` 를 쓰는 오류가 있다. 여기서는 `penguins` 로 통일한다.

# %%
penguins = pd.read_csv(data_path("ann_penguins.csv"))
print(penguins["species"].value_counts())
penguins.info()
print(penguins.isna().sum())

# %%
# TODO-START: 결측치가 있는 행을 삭제
penguins = penguins.dropna()
# TODO-END
print(penguins.shape)

# %%
assert penguins.shape == (333, 7) and penguins.isna().sum().sum() == 0

# %% [markdown]
# ## Step 2. 분할과 전처리
# 수치형 4개는 `MinMaxScaler`(훈련에만 fit), `island`·`sex` 는 문자열을 정수로 매핑, 종(species)은 0/1/2 로 인코딩한다.
# (섬 이름에 정수 0/1/2 를 붙이면 순서가 있는 것처럼 보이는 한계가 있다. 확장 과제에서 원-핫과 비교해 보자.)

# %%
y = penguins["species"]
X = penguins.drop(columns="species")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

num_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
island_map = {"Biscoe": 0, "Dream": 1, "Torgersen": 2}
sex_map = {"FEMALE": 0, "MALE": 1}
species_map = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}

scaler = MinMaxScaler()
scaler.fit(X_train[num_cols])


def transform(X_df):
    out = pd.DataFrame(scaler.transform(X_df[num_cols]), columns=num_cols, index=X_df.index)
    # TODO-START: island, sex 를 매핑 딕셔너리로 정수 인코딩해 out 에 추가
    out["island"] = X_df["island"].map(island_map)
    out["sex"] = X_df["sex"].map(sex_map)
    # TODO-END
    return out.values.astype("float32")


X_train_n, X_test_n = transform(X_train), transform(X_test)
y_train_i = y_train.map(species_map).values
y_test_i = y_test.map(species_map).values
print(X_train_n.shape, X_train_n.min(), X_train_n.max())

# %%
assert X_train_n.shape == (266, 6) and X_test_n.shape == (67, 6)
assert not np.isnan(X_train_n).any() and not np.isnan(X_test_n).any()

# %% [markdown]
# ## Step 3. 원-핫 인코딩과 모델
# `categorical_crossentropy` 는 원-핫 레이블을 요구한다. 출력층은 **클래스 수(3) 유닛 + softmax** (확률 합 = 1).
# 파라미터: 6·32+32=224, 32·16+16=528, 16·8+8=136, 8·3+3=27 → 915.

# %%
# TODO-START: to_categorical 로 y_train_i 를 원-핫으로 변환
y_train_oh = keras.utils.to_categorical(y_train_i, num_classes=3)
# TODO-END
print(y_train_oh[:3])

model = keras.Sequential([
    keras.Input(shape=(6,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax"),
])
model.summary()

# %%
assert y_train_oh.shape == (266, 3) and model.count_params() == 915

# %% [markdown]
# ## Step 4. 컴파일, 학습, 학습 곡선

# %%
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
history = model.fit(X_train_n, y_train_oh, epochs=epochs(50), batch_size=32,
                    validation_split=0.2, verbose=0)
h = history.history
print(f"loss={h['loss'][-1]:.3f} acc={h['accuracy'][-1]:.3f} val_acc={h['val_accuracy'][-1]:.3f}")

hist = pd.DataFrame(h)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
hist[["loss", "val_loss"]].plot(ax=ax[0])
hist[["accuracy", "val_accuracy"]].plot(ax=ax[1])
plt.show()

# %% [markdown]
# ## Step 5. 예측 → `argmax` → 평가
# `predict` 는 클래스별 확률 `(N, 3)` 을 준다. 가장 큰 확률의 인덱스가 예측 클래스다.

# %%
y_prob = model.predict(X_test_n, verbose=0)
print(y_prob[:2].round(3), y_prob.sum(axis=1)[:3])
# TODO-START: argmax(axis=1) 로 예측 클래스 y_pred 구하기
y_pred = np.argmax(y_prob, axis=1)
# TODO-END

cf = confusion_matrix(y_test_i, y_pred, labels=[0, 1, 2])
sns.heatmap(cf, annot=True, fmt="d", xticklabels=list(species_map), yticklabels=list(species_map))
plt.ylabel("True Label")
plt.xlabel("Predicted label")
plt.show()
print("accuracy :", round(accuracy_score(y_test_i, y_pred), 4))
print("precision:", round(precision_score(y_test_i, y_pred, average="macro", zero_division=0), 4))
print("recall   :", round(recall_score(y_test_i, y_pred, average="macro", zero_division=0), 4))
print("f1       :", round(f1_score(y_test_i, y_pred, average="macro", zero_division=0), 4))

# %%
assert y_prob.shape == (67, 3) and np.allclose(y_prob.sum(axis=1), 1, atol=1e-4)
assert y_pred.shape == (67,)
if not SMOKE:
    assert accuracy_score(y_test_i, y_pred) > 0.95

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 레이블을 원-핫 대신 정수(0/1/2)로 두려면 손실 함수를 무엇으로 바꿔야 하는가?
# 2. softmax 출력이 `[0.88, 0.12, 0.001]` 일 때 "정답 확률 88%" 라고 해석해도 될까?
# 3. `island` 를 정수 대신 원-핫으로 넣으면 입력 차원은 얼마가 되는가?
