"""A04-L04 · 텍스트 전처리: 토큰화 · 정수 시퀀스 · 패딩 · 임베딩"""

# %% [markdown]
# # A04-L04 · 텍스트 전처리: 토큰화 · 정수 시퀀스 · 패딩 · 임베딩
#
# **목표**: 문장을 신경망 입력으로 바꾸는 전 과정을 Keras 3 방식으로 실습한다. 교재의 `Tokenizer`
# (`keras.preprocessing.text`)는 Keras 3 에서 제거되었으므로 `TextVectorization` 레이어로 대체한다.
#
# **소요 시간**: 12분

# %%
import numpy as np
import keras
from keras import layers

keras.utils.set_random_seed(42)

sentences = [
    "I love my dog",
    "I love my cat",
    "You love my dog!",
    "Do you think my dog is amazing?",
]

# %% [markdown]
# ## Step 1. 토큰화와 어휘 사전(vocabulary) 만들기
#
# `TextVectorization` 은 기본적으로 소문자로 바꾸고 구두점을 제거한 뒤 공백으로 나눈다.
# `adapt()` 로 말뭉치(corpus)에서 어휘를 학습한다. 어휘의 0번은 패딩(`''`), 1번은 모르는 단어(`[UNK]`)로 예약된다
# (교재 `Tokenizer` 의 `<OOV>` 와 같은 역할).

# %%
# TODO-START: TextVectorization(max_tokens=100, output_mode="int") 를 만들고 sentences 로 adapt
vectorizer = layers.TextVectorization(max_tokens=100, output_mode="int")
vectorizer.adapt(sentences)
# TODO-END
vocab = [str(w) for w in vectorizer.get_vocabulary()]
print(vocab)
print({w: i for i, w in enumerate(vocab)})

# %%
assert vocab[0] == "" and vocab[1] == "[UNK]"
assert len(vocab) == 12            # 예약 2 + 단어 10
assert "dog" in vocab and "!" not in "".join(vocab)

# %% [markdown]
# ## Step 2. 문장을 정수 시퀀스로 변환하기
#
# 레이어를 함수처럼 호출하면 정수 배열이 나온다. 이 레이어는 배치 안 가장 긴 문장에 맞춰 0 으로 채우므로,
# 패딩 0 을 제거해 "길이가 다른 시퀀스 리스트"로 바꿔 두고(교재의 `texts_to_sequences` 결과와 같은 형태)
# 모르는 단어가 `[UNK]=1` 로 바뀌는 것도 확인한다.

# %%
encoded = vectorizer(sentences).numpy()
sequences = [[int(i) for i in row if i != 0] for row in encoded]
print(sequences)
print("모르는 단어:", vectorizer(["I love my hamster"]).numpy())

# %%
assert [len(s) for s in sequences] == [4, 4, 4, 7]
assert vectorizer(["hamster"]).numpy()[0, 0] == 1

# 참고: 불용어(stopword) 제거는 전통적 NLP 기법이다. 딥러닝에서는 문맥 정보가 줄어 보통 생략한다.
stopwords = {"my", "is", "do"}
print([w for w in sentences[3].lower().rstrip("?").split() if w not in stopwords])

# %% [markdown]
# ## Step 3. 패딩으로 길이 맞추기
#
# `keras.utils.pad_sequences` 는 기본값이 `padding="pre"`(앞을 0 으로 채움), `truncating="pre"`(**길면 앞을 자름**)다.
# 교재 출력에서 4번째 문장의 첫 단어(`do`)가 사라진 이유다. 리뷰 같은 긴 텍스트에서는 "끝"에 결론이 있어
# `pre` 가 흔히 쓰이지만, 상황에 따라 `post` 를 쓴다.

# %%
# TODO-START: maxlen=6 으로 pre/pre(기본) 결과를 padded_pre, post/post 결과를 padded_post 에 저장
padded_pre = keras.utils.pad_sequences(sequences, maxlen=6)
padded_post = keras.utils.pad_sequences(sequences, maxlen=6, padding="post", truncating="post")
# TODO-END
print(padded_pre)
print(padded_post)

# %%
assert padded_pre.shape == (4, 6) == padded_post.shape
assert padded_pre[0, 0] == 0 and padded_post[0, -1] == 0
assert padded_pre[3, 0] != sequences[3][0]       # 앞이 잘림
assert padded_post[3, 0] == sequences[3][0]      # 뒤가 잘림

# %% [markdown]
# ## Step 4. 원-핫 인코딩의 한계
#
# 단어 하나를 어휘 크기만큼의 벡터로 표현하면 shape 가 `(문장 수, 시퀀스 길이, 어휘 크기)` 로 커진다.
# 교재 IMDB 에서는 `(25000, 200, 500)` 으로 약 10 GB 의 float32 가 되어 메모리가 터질 수 있다(그리고 모델에는 쓰이지도 않는다).

# %%
# TODO-START: padded_pre 를 to_categorical(num_classes=len(vocab)) 로 원-핫 인코딩해 one_hot 에 저장
one_hot = keras.utils.to_categorical(padded_pre, num_classes=len(vocab))
# TODO-END
print(one_hot.shape)
imdb_gb = 25000 * 200 * 500 * 4 / 1e9
print(f"IMDB 전체를 원-핫으로 만들면 약 {imdb_gb:.0f} GB")

# %%
assert one_hot.shape == (4, 6, 12)
assert one_hot[0, 2].argmax() == padded_pre[0, 2]

# %% [markdown]
# ## Step 5. 임베딩(Embedding) 레이어
#
# 임베딩은 "정수 → 학습 가능한 짧은 실수 벡터" 조회표(lookup table)다. 가중치 shape 는 `(어휘 크기, 출력 차원)`.
# Keras 3 의 `Embedding` 에는 `input_length` 인자가 없다(교재 코드는 경고/오류). 입력의 길이는 자동으로 따른다.
# 초기값은 무작위이며 학습을 통해 비슷한 단어끼리 가까워진다.

# %%
# TODO-START: Embedding(input_dim=len(vocab), output_dim=3) 를 만들고 padded_pre 를 통과시켜 embedded 에 저장
embedding = layers.Embedding(input_dim=len(vocab), output_dim=3)
embedded = embedding(padded_pre)
# TODO-END
print(embedded.shape)
print(embedded[0].numpy().round(3))

# %%
assert embedded.shape == (4, 6, 3)
assert embedding.embeddings.shape == (12, 3)
# 같은 정수는 항상 같은 벡터 (조회표)
assert np.allclose(embedded[0, 0].numpy(), embedded[1, 0].numpy())          # 둘 다 패딩 0
assert np.allclose(embedded[0, 3].numpy(), embedded[1, 3].numpy())          # 둘 다 'love'

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `[UNK]` 가 너무 많아지면 모델 성능에 어떤 영향을 줄까? `max_tokens` 를 줄이면 무슨 일이 생기는가?
# 2. 패딩 0 도 임베딩 벡터를 갖는다. 이를 무시하게 하려면 `Embedding(..., mask_zero=True)` 를 쓰는데, 언제 유용할까?
# 3. 원-핫 대신 임베딩을 쓰면 메모리와 표현력 측면에서 무엇이 좋아지는가?
