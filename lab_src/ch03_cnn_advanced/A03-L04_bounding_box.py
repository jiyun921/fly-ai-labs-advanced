# %% [markdown]
# # A03-L04 · 바운딩 박스(Bounding Box) 근사 모델
#
# **목표**: Pascal VOC 형식의 XML 어노테이션을 DataFrame 으로 바꾸고, 전이학습(MobileNetV2) 위에 **좌표 4개를 회귀**하는
# 출력층을 얹어 물체의 위치를 예측한다. 예측 박스를 이미지에 그려 보고 IoU 로 정량 평가한다.
#
# **소요 시간**: 15분
#
# > 교재의 roboflow `cats_bb` 데이터를 구하기 어려우므로, 시드를 고정한 **합성 이미지**(노이즈 배경 위의 색 사각형)와
# > 그에 대한 **Pascal VOC XML 문자열**을 코드로 생성한다. 데이터가 달라도 XML 파싱 → 회귀 학습 → 시각화 과정은 같다.

# %%
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import keras
from keras import layers
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input

from labenv import SMOKE, epochs

keras.utils.set_random_seed(42)
Path("temp").mkdir(exist_ok=True)
SIZE = 96  # MobileNetV2 imagenet 가중치가 지원하는 입력 크기 중 가장 작은 값
WEIGHTS = "imagenet" if not SMOKE else None

# %% [markdown]
# ## Step 1. 합성 이미지와 VOC XML 어노테이션 만들기
# `make_sample()` 은 부드러운 색 노이즈 배경에 무작위 크기·위치·색의 사각형(= "물체")을 그리고,
# Pascal VOC 와 같은 구조의 XML 문자열을 돌려준다. 이 단계의 코드는 그대로 제공된다.

# %%
rng = np.random.default_rng(0)


def make_sample(i):
    bg = rng.integers(0, 256, (6, 6, 3)).astype("float32")
    img = np.kron(bg, np.ones((SIZE // 6, SIZE // 6, 1), dtype="float32")) * 0.5 + 64
    w, h = rng.integers(24, 56, 2)
    x0, y0 = rng.integers(0, SIZE - w), rng.integers(0, SIZE - h)
    color = np.array([255, 40, 40]) if rng.random() < 0.5 else np.array([40, 255, 40])
    img[y0:y0 + h, x0:x0 + w] = color
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype("uint8")
    xml = f"""<annotation><filename>obj_{i:04d}.png</filename>
<size><width>{SIZE}</width><height>{SIZE}</height><depth>3</depth></size>
<object><name>box</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x0 + w}</xmax><ymax>{y0 + h}</ymax></bndbox></object>
</annotation>"""
    return img, xml


N = 100 if SMOKE else 800
samples = [make_sample(i) for i in range(N)]
images = np.stack([s[0] for s in samples])
xml_list = [s[1] for s in samples]
print(images.shape, xml_list[0].splitlines()[2])

# %% [markdown]
# ## Step 2. XML → DataFrame
# 교재의 `xml_to_csv()` 와 같은 일을 한다(파일 대신 문자열을 `ET.fromstring` 으로 파싱).
# `size` 의 자식을 `[0]`, `[1]` 인덱스로 읽으면 순서에 의존하므로 `find('width')` 처럼 **태그 이름**으로 읽는다.

# %%
def xml_to_df(xml_strings):
    rows = []
    for xml in xml_strings:
        root = ET.fromstring(xml)
        for member in root.findall("object"):
            bbx = member.find("bndbox")
            # TODO-START: filename, width, height, class, xmin, ymin, xmax, ymax 를 int/str 로 읽어 rows 에 튜플로 추가
            rows.append((root.find("filename").text,
                         int(root.find("size/width").text), int(root.find("size/height").text),
                         member.find("name").text,
                         int(bbx.find("xmin").text), int(bbx.find("ymin").text),
                         int(bbx.find("xmax").text), int(bbx.find("ymax").text)))
            # TODO-END
    cols = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]
    return pd.DataFrame(rows, columns=cols)


df = xml_to_df(xml_list)
print(df.head())
assert df.shape == (N, 8) and (df.xmax > df.xmin).all() and (df.ymax <= SIZE).all()

# %% [markdown]
# ## Step 3. 데이터 분리와 좌표 정규화
# 정답 좌표 `(xmin, ymin, xmax, ymax)` 를 이미지 크기로 나눠 **0~1** 로 만든다.
# 픽셀 좌표(0~96)를 그대로 회귀하면 MSE 값이 크고(교재 결과: val_loss 400) 학습이 불안정하다.
# 출력층은 좌표 4개이므로 `Dense(4)`, 0~1 범위를 보장하는 `sigmoid` 를 쓴다(분류의 softmax 가 아님에 주의).

# %%
points = df[["xmin", "ymin", "xmax", "ymax"]].values.astype("float32")
y = points / SIZE
n_te = n_va = N // 8
X_train, y_train = images[:-n_va - n_te], y[:-n_va - n_te]
X_val, y_val = images[-n_va - n_te:-n_te], y[-n_va - n_te:-n_te]
X_test, y_test = images[-n_te:], y[-n_te:]
print(X_train.shape, y_train.shape, X_val.shape, X_test.shape)
assert y_train.min() >= 0 and y_train.max() <= 1

# %% [markdown]
# ## Step 4. MobileNetV2 + 회귀 헤드 학습
# 교재처럼 `Flatten` 을 쓴다. `GlobalAveragePooling2D` 는 위치 정보를 평균으로 지워 버려 **위치 회귀에는 불리**하다.
# `weights="imagenet"` 모델은 `preprocess_input`(→ [-1, 1])을 모델 안에서 적용한다.

# %%
base = MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights=WEIGHTS)
base.trainable = False

inputs = keras.Input((SIZE, SIZE, 3))
x = preprocess_input(inputs)
x = base(x, training=False)
x = layers.Flatten()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dense(64, activation="relu")(x)
# TODO-START: 정규화된 좌표 4개를 출력하는 Dense(4, activation='sigmoid') 를 outputs 로 정의
outputs = layers.Dense(4, activation="sigmoid")(x)
# TODO-END
model = keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
print("출력 shape:", model.output_shape)
assert model.output_shape == (None, 4)

# %%
ckpt = keras.callbacks.ModelCheckpoint("temp/bbox.weights.h5", save_weights_only=True,
                                       save_best_only=True, monitor="val_loss")
hist = model.fit(X_train.astype("float32"), y_train, validation_data=(X_val.astype("float32"), y_val),
                 epochs=epochs(25), batch_size=32, callbacks=[ckpt], verbose=2)
model.load_weights("temp/bbox.weights.h5")

# %% [markdown]
# ## Step 5. 예측 박스 시각화와 IoU 평가
# IoU(Intersection over Union) = 겹치는 면적 / 합친 면적. 1 에 가까울수록 정답 박스와 잘 맞는다.
# "항상 훈련 데이터의 평균 박스를 내놓는" 기준선(baseline)보다 높아야 모델이 위치를 학습했다고 말할 수 있다.

# %%
def iou(a, b):
    """a, b: (N, 4) 정규화 좌표 (xmin, ymin, xmax, ymax)"""
    # TODO-START: 교집합 너비/높이(음수는 0 으로)와 합집합 면적으로 IoU 를 계산
    ix = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a) + area(b) - inter + 1e-9)
    # TODO-END


assert np.allclose(iou(y_test, y_test), 1.0, atol=1e-4)  # 자기 자신과의 IoU 는 1

y_pred = model.predict(X_test.astype("float32"), verbose=0)
mean_box = np.tile(y_train.mean(axis=0), (len(y_test), 1))
print("모델 평균 IoU    :", iou(y_pred, y_test).mean().round(3))
print("평균 박스 기준선 :", iou(mean_box, y_test).mean().round(3))

# %%
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(X_test[i]); ax.axis("off")
    for box, color in ((y_test[i], "lime"), (y_pred[i], "red")):
        x0, y0, x1, y1 = box * SIZE  # 정규화 좌표 → 픽셀 좌표
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2))
    ax.set_title(f"IoU={iou(y_pred[i:i+1], y_test[i:i+1])[0]:.2f}")
plt.suptitle("lime: 정답, red: 예측")
plt.show()

# %%
if not SMOKE:
    assert iou(y_pred, y_test).mean() > iou(mean_box, y_test).mean()

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 바운딩 박스 근사 모델의 출력 개수와 활성화 함수는 분류 모델과 어떻게 다른가? 손실 함수는 왜 MSE 인가?
# 2. 좌표를 0~1 로 정규화하면 어떤 점이 좋아지는가? 입력 이미지를 증강(뒤집기 등)하려면 좌표는 어떻게 바꿔야 하는가?
# 3. 이미지에 물체가 여러 개이거나 없다면 이 모델은 어떻게 되는가? (객체 탐지 모델과의 차이)
