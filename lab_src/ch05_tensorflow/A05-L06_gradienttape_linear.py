# %% [markdown]
# # A05-L06 · GradientTape 로 자동 미분과 단순 선형회귀
#
# **목표**: `tf.GradientTape` 가 연산을 기록해 미분값을 계산하는 원리를 확인하고, 직접 경사 하강법 루프로 선형회귀를 학습한다.
#
# **소요시간**: 10분

# %%
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# %% [markdown]
# ## Step 1. GradientTape 기본: 기록하고 미분하기
#
# `with tf.GradientTape() as tape:` 블록 안의 연산이 "테이프"에 기록되고, `tape.gradient(결과, 변수)` 가 기록을 거꾸로 따라가며
# 연쇄 법칙(chain rule)으로 미분값을 계산한다(역방향 자동 미분, reverse-mode autodiff). 수식을 사람이 미분하지 않아도 된다.
# `tf.Variable` 은 자동으로 추적되지만 상수 텐서는 `tape.watch()` 로 알려 줘야 한다.

# %%
x = tf.Variable(3.0)
# TODO-START: tape 안에서 y = x**2 를 계산하고 tape.gradient(y, x) 로 dy/dx 를 구하기
with tf.GradientTape() as tape:
    y = x ** 2
dy_dx = tape.gradient(y, x)
# TODO-END
print("dy/dx (x=3) =", dy_dx.numpy())

c = tf.constant(3.0)
with tf.GradientTape() as tape:
    tape.watch(c)            # 상수는 watch 해야 추적된다
    y = c ** 3
print("d(c^3)/dc (c=3) =", tape.gradient(y, c).numpy())

# %%
assert float(dy_dx) == 6.0

# %% [markdown]
# ## Step 2. 데이터 준비 (교재 p.137)
#
# 공부 시간(Hour)에 따른 점수(Points) 4개 점. 최소제곱 해는 `np.polyfit` 으로 미리 구해 정답 확인에 쓴다.

# %%
data = [[2, 81], [4, 93], [6, 91], [8, 97]]
X = np.array([d[0] for d in data], dtype=np.float32)
y = np.array([d[1] for d in data], dtype=np.float32)
print(X, y)

plt.figure(figsize=(6, 4))
plt.scatter(X, y)
plt.xlabel("Hour"); plt.ylabel("Points")
plt.show()

w_ls, b_ls = np.polyfit(X, y, 1)
print("최소제곱 해 W=%.2f, b=%.2f" % (w_ls, b_ls))

# %% [markdown]
# ## Step 3. 가설과 손실
#
# 가설 `hypothesis = W * X + b`, 손실은 MSE. `W=2.0, b=0.5` 로 시작하면 손실은 6408.75 가 나온다.

# %%
W = tf.Variable(2.0)
b = tf.Variable(0.5)
# TODO-START: hypothesis = W * X + b, cost = tf.reduce_mean(tf.square(hypothesis - y)) 계산
hypothesis = W * X + b
cost = tf.reduce_mean(tf.square(hypothesis - y))
# TODO-END
print(hypothesis.numpy(), cost.numpy())

# %%
assert abs(float(cost) - 6408.75) < 1e-2

# %% [markdown]
# ## Step 4. 경사 하강법 학습 루프
#
# 교재 코드는 `EPOCHS = 500` 으로 정의하고 `range(epochs+1)` 을 쓴다(NameError). 또한 500 회로는 수렴하지 않으며
# 교재 출력도 2000 회 기준이다. 학습률 0.01, 2000 회로 학습한다. 학습 단계에서 손실을 줄이는 방향은 `W ← W − lr·∂cost/∂W`.

# %%
W = tf.Variable(2.9)
b = tf.Variable(0.5)
learning_rate = 0.01
EPOCHS = 2000

for i in range(EPOCHS + 1):
    # TODO-START: tape 안에서 hypothesis/cost 계산 → tape.gradient(cost, [W, b]) → assign_sub 로 W, b 갱신
    with tf.GradientTape() as tape:
        hypothesis = W * X + b
        cost = tf.reduce_mean(tf.square(hypothesis - y))
    W_grad, b_grad = tape.gradient(cost, [W, b])
    W.assign_sub(learning_rate * W_grad)
    b.assign_sub(learning_rate * b_grad)
    # TODO-END
    if i % 400 == 0:
        print(f"{i:5} | W={W.numpy():.4f} | b={b.numpy():.4f} | cost={cost.numpy():.6f}")

# %%
assert abs(float(W) - w_ls) < 0.05 and abs(float(b) - b_ls) < 1.0

# %% [markdown]
# ## Step 5. 결과 시각화와 예측
#
# 교재 p.140 의 출력(W=13.19, b=14.01, 예측 79.96)은 p.139 의 학습 결과(W≈2.32, b≈78.89)와 모순된다.
# 올바른 예측은 `5 * W + b ≈ 90.48` 이다.

# %%
plt.figure(figsize=(6, 4))
plt.plot(X, y, "o", label="data")
plt.plot(X, (W * X + b).numpy(), "r-", label="fit")
plt.legend(); plt.show()

print(W.numpy(), b.numpy())
pred5 = (5 * W + b).numpy()
print("x=5 예측:", pred5)

# %%
assert 89.5 < pred5 < 91.5

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. `tape.gradient` 는 어떤 정보를 이용해 미분값을 구하는가? (기록된 연산 + 연쇄 법칙)
# 2. 학습률을 0.05 로 키우면 어떤 일이 생길까? (X 값이 크면 발산할 수 있다)
# 3. `W.assign_sub()` 대신 `W = W - lr * grad` 로 쓰면 왜 안 되는가?
