# %% [markdown]
# # A01-L04 · 이진 분류 평가: EarlyStopping 과 혼동 행렬
#
# **목표**: 콜백 `EarlyStopping` 으로 과대적합 전에 학습을 멈추고, 확률 출력을 0.5 기준으로 판정해 혼동 행렬·정밀도·재현율·F1 으로 평가한다.
# **소요 시간**: 20분

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from labenv import SMOKE, data_path, epochs

keras.utils.set_random_seed(42)

# %% [markdown]
# ## Step 1. 전처리 재현 (A01-L03 과 동일)
# 분할 → 훈련 평균으로 0 값 대체 → 표준화. 함수 하나로 묶어 둔다.

# %%
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def prepare():
    df = pd.read_csv(data_path("ann_diabetes.csv"))
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    for c in cols:
        mean = X_tr.loc[X_tr[c] != 0, c].mean()
        X_tr[c] = X_tr[c].replace(0, mean)
        X_te[c] = X_te[c].replace(0, mean)
    sc = StandardScaler()
    return sc.fit_transform(X_tr), sc.transform(X_te), y_tr.values, y_te.values


X_train_s, X_test_s, y_train, y_test = prepare()
print(X_train_s.shape, X_test_s.shape)


def build_model():
    return keras.Sequential([
        keras.Input(shape=(8,)),
        layers.Dense(12, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])


# %% [markdown]
# ## Step 2. EarlyStopping 으로 학습
# `val_loss` 가 `patience=10` 에포크 동안 개선되지 않으면 중단한다. `restore_best_weights=True` 를 주면 **가장 좋았던 에포크의 가중치**로 되돌린다(기본값 False 는 마지막 에포크 가중치가 남는다).

# %%
model = build_model()
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["acc"])
# TODO-START: monitor='val_loss', patience=10, restore_best_weights=True 인 EarlyStopping 생성
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
# TODO-END
history = model.fit(X_train_s, y_train, epochs=epochs(500), batch_size=16,
                    validation_split=0.2, callbacks=[early_stop], verbose=0)
n_run = len(history.history["loss"])
print("실행된 에포크:", n_run, "/ 500")

# %%
assert n_run <= epochs(500)
if not SMOKE:
    assert n_run < 500, "EarlyStopping 이 500 에포크 전에 학습을 멈춰야 합니다"

# %% [markdown]
# ## Step 3. 예측과 0.5 임계값 판정
# `predict` 는 양성 확률 `(N, 1)` 을 돌려준다. 1 차원 클래스 배열로 바꾼다.

# %%
y_prob = model.predict(X_test_s, verbose=0)
print(y_prob.shape, y_prob[:3].ravel().round(3))
# TODO-START: 0.5 를 넘으면 1 인 정수 배열 y_pred (shape (154,)) 만들기
y_pred = (y_prob > 0.5).astype(np.int32).flatten()
# TODO-END
print(y_pred[:20])

# %%
assert y_pred.shape == y_test.shape and set(np.unique(y_pred)) <= {0, 1}

# %% [markdown]
# ## Step 4. 혼동 행렬과 평가 지표
# 행 = 실제, 열 = 예측. `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1` 은 둘의 조화평균이다.
# 당뇨 선별 검사에서는 놓치는 환자(FN)가 더 치명적이므로 recall 이 중요하다.

# %%
cf = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cf, annot=True, fmt="d", cbar=False)
plt.ylabel("Actual Class")
plt.xlabel("Predicted Class")
plt.show()

# TODO-START: 양성(1) 기준 precision / recall / f1 을 직접 계산 (sklearn 함수 사용)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
# TODO-END
print(f"precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}")
print(classification_report(y_test, y_pred))

# %%
tn, fp, fn, tp = cf.ravel()
assert abs(precision - tp / max(tp + fp, 1)) < 1e-9
assert abs(recall - tp / max(tp + fn, 1)) < 1e-9
if not SMOKE:
    assert (y_pred == y_test).mean() > 0.70

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 임계값을 0.5 에서 0.3 으로 낮추면 precision 과 recall 은 각각 어떻게 변하는가? 직접 해 보자.
# 2. 정확도(accuracy)만 보면 안 되는 이유는? (클래스 비율 500:268 을 떠올려 보자.)
# 3. `restore_best_weights=False` 라면 평가 결과가 어떻게 달라질 수 있는가?
