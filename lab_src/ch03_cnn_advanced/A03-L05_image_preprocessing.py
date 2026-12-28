# %% [markdown]
# # A03-L05 · 이미지 전처리: 패딩 · 정사각형 자르기 · 중앙 자르기 · 리사이즈
#
# **목표**: 크기가 제각각인 이미지를 모델 입력 크기로 맞추는 방법(패딩, crop, warping)을 비교하고,
# Keras 3 전처리 레이어(`Resizing`)로 같은 처리를 모델 안에 넣는 방법을 익힌다.
#
# **소요 시간**: 10분
#
# > 교재의 `dog.jpg` 대신 scikit-learn 에 포함된 샘플 이미지 `china.jpg`(427×640, CC-BY 라이선스, 출처는
# > `datasets/README_cnn2.md`)를 사용한다. 파일을 따로 받을 필요가 없다.

# %%
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers
from sklearn.datasets import load_sample_image

# %% [markdown]
# ## Step 1. 이미지 불러오기와 0~1 정규화
# 교재의 `keras.preprocessing.image.load_img/img_to_array` 는 구버전 경로다. 파일 이미지는
# `keras.utils.load_img()` / `keras.utils.img_to_array()` 를 쓰고, 여기서는 이미 배열인 샘플을 사용한다.

# %%
img = load_sample_image("china.jpg")  # (H, W, 3) uint8
# TODO-START: uint8 배열을 float32 로 바꾸고 255 로 나눠 0~1 범위의 img_arr 를 만들기
img_arr = img.astype("float32") / 255
# TODO-END
print(img_arr.shape, img_arr.dtype, img_arr.min(), img_arr.max())
assert img_arr.shape == (427, 640, 3) and img_arr.max() <= 1.0

plt.imshow(img_arr); plt.title("original"); plt.show()

# %% [markdown]
# ## Step 2. 패딩(Padding)
# 이미지를 가운데에 두고 바깥을 **0(검은색)** 으로 채워 더 큰 캔버스를 만든다.
# 교재는 "특정 색상으로 채운다"고 했지만 `pad_to_bounding_box` 는 항상 0 으로 채운다. 다른 색이 필요하면
# 배경 캔버스를 만들고 이미지를 덮어쓴다.

# %%
target_h = target_w = 800
h, w = img_arr.shape[:2]
# TODO-START: keras.ops.image.pad_images(img_arr, top_padding, left_padding, target_height, target_width) 로 800x800 가운데 패딩
padded = keras.ops.image.pad_images(
    img_arr, top_padding=(target_h - h) // 2, left_padding=(target_w - w) // 2,
    target_height=target_h, target_width=target_w).numpy()
# TODO-END
print(padded.shape, "모서리 값:", padded[0, 0])
assert padded.shape == (800, 800, 3) and padded[0, 0].sum() == 0

# %% [markdown]
# ## Step 3. 정사각형 자르기 vs 중앙 자르기
# - **정사각형 자르기**: 짧은 변(s = min(H, W))을 기준으로 가운데 s×s 를 잘라낸다. 모양이 항상 정사각형이다.
# - **`central_crop`(비율 자르기)**: 가운데 영역을 비율(예 50%)만큼 남긴다. **가로세로 비율은 그대로** 이므로 정사각형이 아니다.
#   (교재는 중앙 자르기를 "정사각형으로 자른다"고 설명했지만 실제 결과는 원본 비율 그대로다.)

# %%
s = min(h, w)
y0, x0 = (h - s) // 2, (w - s) // 2
# TODO-START: img_arr 에서 가운데 s×s 영역을 슬라이싱해 square 에 저장
square = img_arr[y0:y0 + s, x0:x0 + s]
# TODO-END
cropped = keras.ops.image.crop_images(img_arr, top_cropping=h // 4, left_cropping=w // 4,
                                      target_height=h // 2, target_width=w // 2).numpy()
print("square:", square.shape, "| 중앙 50% 자르기:", cropped.shape)
assert square.shape == (427, 427, 3) and cropped.shape == (213, 320, 3)

# %% [markdown]
# ## Step 4. 리사이즈(Warping)와 비율 유지 리사이즈
# 가로세로 비율을 무시하고 300×300 으로 늘리거나 줄이면 모양이 **왜곡(warping)** 된다.
# `Resizing(..., crop_to_aspect_ratio=True)` 는 비율을 맞춰 자른 뒤 줄이고, `pad_to_aspect_ratio=True` 는 비율을 유지한 채 패딩한다.
# (교재의 `tf.image.pad_to_bounding_box/central_crop/resize` 도 그대로 동작하며, 여기서는 Keras 3 의 `keras.ops.image` 를 쓴다.)
# 이 레이어는 모델 맨 앞에 넣어 두면 학습/배포에서 같은 전처리를 보장한다.

# %%
x = img_arr[None]  # 배치 차원 추가: (1, H, W, 3)
warp = layers.Resizing(300, 300)(x)[0].numpy()
crop_resize = layers.Resizing(300, 300, crop_to_aspect_ratio=True)(x)[0].numpy()
# TODO-START: pad_to_aspect_ratio=True 인 Resizing 으로 300x300 결과를 pad_resize 에 저장
pad_resize = layers.Resizing(300, 300, pad_to_aspect_ratio=True)(x)[0].numpy()
# TODO-END
assert warp.shape == crop_resize.shape == pad_resize.shape == (300, 300, 3)

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
items = [("original", img_arr), ("padding 800x800", padded), ("square crop", square),
         ("central_crop 50%", cropped), ("warping 300x300", warp), ("pad_to_aspect_ratio", pad_resize)]
for ax, (t, a) in zip(axes.ravel(), items):
    ax.imshow(a); ax.set_title(f"{t} {a.shape[:2]}"); ax.axis("off")
plt.show()

# %% [markdown]
# ## 정리 / 생각해 보기
# 1. 패딩, crop, warping 중 물체가 잘리지 않는 것은? 정보가 왜곡되는 것은? 각각 어떤 경우에 쓰는가?
# 2. `/255` 만 하면 되는 모델과 `preprocess_input` 이 필요한 사전학습 모델의 차이는? (A03-L03 참고)
# 3. 리사이즈 레이어를 모델 안에 넣으면 어떤 점이 편한가?
