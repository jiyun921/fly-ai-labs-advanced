# %% [markdown]
# # A05-L07 · GradientTape 로 다중 클래스 분류(소프트맥스)
#
# **목표**: 소프트맥스 가설과 교차 엔트로피 손실을 직접 구현하고, `GradientTape` + Keras 옵티마이저로 학습·예측한다.
#
# **소요시간**: 10분

# %%
import numpy as np
import tensorflow as tf
import keras

keras.utils.set_random_seed(0)

# %% [markdown]
# ## Step 1. 데이터 준비와 원-핫 인코딩 (교재 p.141)

# %%
X_data = [[1, 2, 1, 1], [2, 1, 3, 2], [3, 1, 3, 4], [4, 1, 5, 5],
          [1, 7, 5, 5], [1, 2, 5, 6], [1, 6, 6, 6], [1, 7, 7, 7]]
y_data = [2, 2, 2, 1, 1, 1, 0, 0]

# TODO-START: X_data 를 float32 ndarray 로, y_data 를 tf.one_hot(depth=3) 로 변환
X_data = np.asarray(X_data, dtype=np.float32)
y_oh = tf.one_hot(y_data, depth=3)
# TODO-END
print(X_data.shape, y_oh.shape)
print(y_oh.numpy()[:3])

# %%
assert X_data.shape == (8, 4) and y_oh.shape == (8, 3)
assert y_oh.numpy().sum() == 8

# %% [markdown]
# ## Step 2. 가중치와 가설·손실 함수
#
# 교재 코드는 `W`, `b` 를 정의하지 않은 채 함수를 사용한다. 입력 4개 → 클래스 3개이므로 `W: (4, 3)`, `b: (3,)`.
# 변수 이름 `logits` 는 소프트맥스를 거친 **확률**이므로 여기서는 `probs` 로 쓴다.

# %%
# TODO-START: W = Variable(tf.random.normal((4, 3))), b = Variable(tf.random.normal((3,))) 선언
W = tf.Variable(tf.random.normal((4, 3)), name="W")
b = tf.Variable(tf.random.normal((3,)), name="b")
# TODO-END


def hypothesis(X):
    return tf.nn.softmax(tf.matmul(X, W) + b)


def cost_fn(X, Y):
    probs = hypothesis(X)
    # TODO-START: 교차 엔트로피 = 샘플별 -sum(Y * log(probs)) 의 평균
    cost = -tf.reduce_sum(Y * tf.math.log(probs), axis=1)
    return tf.reduce_mean(cost)
    # TODO-END


init_cost = cost_fn(X_data, y_oh).numpy()
print("초기 손실:", init_cost)
print("확률의 합:", hypothesis(X_data).numpy().sum(axis=1)[:3])

# %%
assert np.allclose(hypothesis(X_data).numpy().sum(axis=1), 1.0, atol=1e-5)

# %% [markdown]
# ## Step 3. 학습 루프
#
# `grad_fn` 에서 `return grads` 는 `with` 블록 **밖**에 두는 것이 올바르다(교재는 안쪽에 들여써 동작은 하나 혼동을 준다).
# 옵티마이저는 Keras 3 의 `keras.optimizers.SGD` 이고 `apply_gradients(zip(grads, vars))` 로 갱신한다.
# 교재는 `i % 100 == 0` 일 때 `epoch=i+1` 을 출력해 숫자가 어긋나므로 `i` 를 그대로 출력한다.

# %%
def grad_fn(X, Y):
    with tf.GradientTape() as tape:
        loss = cost_fn(X, Y)
    return tape.gradient(loss, [W, b])


def fit(X, Y, epochs=2000):
    optimizer = keras.optimizers.SGD(learning_rate=0.1)
    for i in range(epochs + 1):
        # TODO-START: grad_fn 으로 미분값을 구하고 optimizer.apply_gradients(zip(grads, [W, b])) 호출
        grads = grad_fn(X, Y)
        optimizer.apply_gradients(zip(grads, [W, b]))
        # TODO-END
        if i % 500 == 0:
            print("Loss at epoch %d: cost= %f" % (i, cost_fn(X, Y).numpy()))


fit(X_data, y_oh)

# %%
final_cost = cost_fn(X_data, y_oh).numpy()
assert final_cost < init_cost and final_cost < 0.3

# %% [markdown]
# ## Step 4. 예측
#
# 교재는 `y_pred` 를 만들기 전에 `np.argmax(y_pred)` 를 먼저 쓰는 순서로 적혀 있다. 확률을 구한 뒤 `argmax` 한다.

# %%
X_test = np.asarray([[2, 1, 3, 2]], dtype=np.float32)
y_pred = hypothesis(X_test)
print(y_pred.numpy())
print("예측 클래스:", int(np.argmax(y_pred)))

pred_all = np.argmax(hypothesis(X_data).numpy(), axis=1)
print("학습 데이터 예측:", pred_all, "| 정답:", y_data)

# %%
assert int(np.argmax(y_pred)) == 2
assert (pred_all == np.array(y_data)).all()

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `tf.nn.softmax_cross_entropy_with_logits` 를 쓰면 `log(0)` 문제를 어떻게 피하는가?
# 2. 클래스 레이블이 정수일 때 원-핫 없이 손실을 계산하려면? (`sparse_categorical_crossentropy`)
# 3. `optimizer.apply_gradients` 대신 `W.assign_sub(lr * grad)` 로도 같은 일을 할 수 있는가?
