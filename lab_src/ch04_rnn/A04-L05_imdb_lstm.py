"""A04-L05 · IMDB 영화 리뷰 감성 분류 (Embedding + LSTM)"""

# %% [markdown]
# # A04-L05 · IMDB 영화 리뷰 감성 분류 (Embedding + LSTM)
#
# **목표**: IMDB 정수 시퀀스를 길이 200 으로 패딩하고 `Embedding → LSTM → LSTM → Dense(sigmoid)` 로 긍정/부정을 분류한다.
# 체크포인트 저장/복원, 올바른 이진 분류 평가(임계값), 새 리뷰 추론까지 진행한다.
#
# **소요 시간**: 18분

# %%
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.utils import pad_sequences
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from labenv import load_imdb, epochs, SMOKE

keras.utils.set_random_seed(42)
NUM_WORDS, MAX_LEN = 500, 200      # 교재와 동일: 빈도 상위 500 단어, 길이 200

# %% [markdown]
# ## Step 1. 데이터 불러오기와 문장 복원
#
# `load_imdb(num_words=500)` 는 `imdb.load_data(num_words=500)` 와 같다(교재의 "출제 빈도"는 "출현 빈도"의 오타).
# 정수 0·1·2·3 은 각각 패딩·시작·모르는 단어(OOV)·(예약)이라, 단어 사전의 번호에 **3 을 더한 값**이 실제 값이다.
# 그래서 복원할 때 `reverse_word_index.get(i - 3, "?")` 를 쓴다.

# %%
(X_train, y_train), (X_test, y_test) = load_imdb(num_words=NUM_WORDS)
print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
print(X_train[0][:20], "... length:", len(X_train[0]), "label:", y_train[0])

# %%
if SMOKE:
    word_index = {f"w{i}": i for i in range(1, 2000)}    # SMOKE 모드는 인터넷 없이 동작
else:
    word_index = keras.datasets.imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

# TODO-START: X_train[0] 을 단어로 복원해 decoded 에 저장 (i-3 규칙, 없으면 '?')
decoded = " ".join(reverse_word_index.get(i - 3, "?") for i in X_train[0])
# TODO-END
print(decoded[:200])

# %%
assert isinstance(decoded, str) and len(decoded.split()) == len(X_train[0])

# %% [markdown]
# ## Step 2. 길이 분포 확인과 패딩
#
# 모든 리뷰를 같은 길이로 맞춰야 배치로 묶을 수 있다. 길이 분포를 보고 `max_len=200` 이 얼마나 덮는지 확인한다.
# `pad_sequences` 의 기본값은 앞쪽 0 채움(`pre`)·앞쪽 자르기(`pre`)다.

# %%
lengths = np.array([len(x) for x in X_train])
print("평균 길이:", lengths.mean().round(1), " 200 이하 비율:", (lengths <= MAX_LEN).mean().round(3))
plt.hist(lengths, bins=30)
plt.xlabel("length")
plt.ylabel("frequency")
plt.show()

# TODO-START: pad_sequences 로 X_train, X_test 를 maxlen=MAX_LEN 으로 패딩 (X_train_pad, X_test_pad)
X_train_pad = pad_sequences(X_train, maxlen=MAX_LEN)
X_test_pad = pad_sequences(X_test, maxlen=MAX_LEN)
# TODO-END
print(X_train_pad.shape, X_test_pad.shape)

# %%
assert X_train_pad.shape == (len(X_train), MAX_LEN)
assert X_train_pad.max() < NUM_WORDS
assert (X_train_pad[lengths < MAX_LEN][0][:1] == 0).all()   # 짧은 리뷰는 앞이 0

# %% [markdown]
# ## Step 3. 모델 만들기 (원-핫 없이 Embedding 직행)
#
# 교재는 `to_categorical(X_train)` 로 `(25000, 200, 500)` 원-핫을 만들었지만(약 10 GB) 모델은 Embedding 입력만 쓰므로
# 불필요하다. 정수 시퀀스를 바로 넣는다. Keras 3 에서는 `Embedding(input_length=)` 대신 `keras.Input(shape=(200,))` 를 쓴다.
# 파라미터: Embedding `500×16=8,000`, LSTM(64) `4×64×(16+64+1)=20,736`, LSTM(32) `4×32×(64+32+1)=12,416`, Dense 33.

# %%
# TODO-START: Input(shape=(MAX_LEN,)), Embedding(NUM_WORDS, 16), LSTM(64, return_sequences=True), LSTM(32), Dense(1, sigmoid)
model = keras.Sequential([
    keras.Input(shape=(MAX_LEN,)),
    layers.Embedding(NUM_WORDS, 16),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(32),
    layers.Dense(1, activation="sigmoid"),
])
# TODO-END
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# %%
assert model.count_params() == 41185
assert model.output_shape == (None, 1)

# %% [markdown]
# ## Step 4. 콜백으로 학습하기
#
# Keras 3 의 `ModelCheckpoint(save_weights_only=True)` 는 파일 이름이 `.weights.h5` 로 끝나야 한다(교재의 `.ckpt` 는 오류).
# 저장 폴더는 미리 만든다. `EarlyStopping(restore_best_weights=True)` 를 함께 쓰면 학습이 끝났을 때 이미 최적 가중치다.
# 검증은 학습 데이터의 20%(`validation_split=0.2`)를 쓰고 test 는 마지막 평가에만 쓴다.

# %%
os.makedirs("checkpoints", exist_ok=True)
ckpt_path = "checkpoints/imdb_best.weights.h5"

# TODO-START: ModelCheckpoint(ckpt_path, save_weights_only, save_best_only, monitor val_loss) 와 EarlyStopping(patience=3, restore_best_weights=True) 생성
checkpoint = keras.callbacks.ModelCheckpoint(ckpt_path, save_weights_only=True, save_best_only=True,
                                             monitor="val_loss")
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
# TODO-END

history = model.fit(X_train_pad, y_train, epochs=epochs(8), batch_size=128, validation_split=0.2,
                    callbacks=[checkpoint, early_stop], verbose=2)

# %%
assert os.path.exists(ckpt_path)
h = history.history
plt.plot(h["loss"], label="train")
plt.plot(h["val_loss"], label="val")
plt.legend()
plt.title("IMDB loss")
plt.show()

# %% [markdown]
# ## Step 5. 평가: 이진 분류는 임계값(0.5)으로
#
# 출력은 긍정 확률 하나(sigmoid, shape `(N, 1)`)다. 교재처럼 `np.argmax(y_pred, axis=1)` 을 쓰면 열이 하나뿐이라 **항상 0** 이 나온다.
# `(prob > 0.5)` 로 클래스를 정한다. 체크포인트를 다시 불러와 같은 결과인지도 확인한다.

# %%
model.load_weights(ckpt_path)
prob = model.predict(X_test_pad, verbose=0)

# TODO-START: prob 를 0.5 임계값으로 0/1 정수 1차원 배열 y_pred 로 변환
y_pred = (prob > 0.5).astype("int").reshape(-1)
# TODO-END


def print_scores(y_true, y_pred):
    print(f"accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"precision: {precision_score(y_true, y_pred):.4f}")
    print(f"recall   : {recall_score(y_true, y_pred):.4f}")
    print(f"f1       : {f1_score(y_true, y_pred):.4f}")


print_scores(y_test, y_pred)

# %%
assert y_pred.shape == y_test.shape and set(np.unique(y_pred)) <= {0, 1}
if not SMOKE:
    assert accuracy_score(y_test, y_pred) > 0.78

# %% [markdown]
# ## Step 6. 새 리뷰 추론
#
# 학습 때와 **똑같은 전처리**를 해야 한다. 규칙: 기호 제거(단, 아포스트로피 `'` 는 IMDB 어휘에 포함되므로 유지) →
# 소문자 → 사전 번호 `+3` → 번호가 `NUM_WORDS` 이상이거나 없는 단어는 `2` → 맨 앞에 시작 토큰 `1` → 길이 200 패딩.
# 교재 코드는 `word_to_index[word] <= 500` 로 비교해 범위(500 이상)를 벗어난 번호가 생길 수 있었고, 시작 토큰도 빠졌다.

# %%
review = ("I know this is going to anger some people, but I hated toby McGuire as Spiderman. "
          "He was a whiny, scrawny little baby. I don't hate those movies but he's just not a good Spiderman. "
          "Tom Holland on the other hand, is probably the only Spiderman actor that I will ever rate "
          "is completely and utterly perfect. Keep 'em coming.")


def encode_review(text):
    text = re.sub(r"[^0-9a-zA-Z' ]", "", text).lower()
    ids = [1]
    for w in text.split():
        idx = word_index.get(w)
        ids.append(idx + 3 if idx is not None and idx + 3 < NUM_WORDS else 2)
    return pad_sequences([ids], maxlen=MAX_LEN)


# TODO-START: encode_review 로 입력을 만들고 predict 해서 긍정 확률 score(float) 를 구한다
pad_new = encode_review(review)
score = float(model.predict(pad_new, verbose=0)[0, 0])
# TODO-END
label = "긍정" if score > 0.5 else "부정"
print(f"긍정 확률 {score * 100:.1f}% → {label} 리뷰")

# %%
assert pad_new.shape == (1, MAX_LEN) and pad_new.max() < NUM_WORDS
assert 0.0 <= score <= 1.0

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 학습 손실은 계속 내려가는데 검증 손실이 올라가기 시작했다면 어떤 현상이고, 어떤 콜백이 도움이 되는가?
# 2. `num_words` 를 500 에서 5,000 으로 늘리면 `[OOV]` 비율과 정확도가 어떻게 달라질 것 같은가?
# 3. 학습/추론의 전처리가 다르면(예: 시작 토큰 누락) 왜 조용히 성능이 떨어지는가?
