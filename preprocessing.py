"""Prepare MNIST arrays, canvas strokes and uploaded images for inference."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageStat


def normalize_mnist(images):
    # MNIST layout and pixel scaling references checked for this project:
    # https://keras.io/api/datasets/mnist/
    # https://www.tensorflow.org/tutorials/quickstart/beginner
    return images.reshape(-1, 28, 28, 1).astype("float32") / 255.0


def dataset(save_dir="process"):
    """Export all four arrays only when explicitly requested."""
    from tensorflow.keras.datasets import mnist

    folder = Path(save_dir)
    folder.mkdir(parents=True, exist_ok=True)
    train, test = mnist.load_data()
    for split, (images, labels) in (("train", train), ("test", test)):
        np.save(folder / f"x_{split}.npy", normalize_mnist(images))
        np.save(folder / f"y_{split}.npy", labels)


def process_canvas(arr):
    """Accept uint8 grayscale, dark ink on white. Blank input returns None."""
    img = 255 - arr
    ys, xs = np.where(img > 30)
    if not len(xs):
        return None
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS)
    out = np.zeros((28, 28), dtype=np.uint8)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    out[top:top + nh, left:left + nw] = np.asarray(resized)
    return normalize_mnist(out)


def prepare_image(image):
    """Orient the image and composite transparent ink on a contrasting background."""
    # Orientation API: https://pillow.readthedocs.io/en/stable/reference/ImageOps.html
    if not isinstance(image, Image.Image) or min(image.size) == 0:
        raise ValueError("请输入有效的图片。")
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        gray, alpha = image.convert("RGBA").convert("LA").split()
        # A transparent canvas may have either white or black strokes.
        bg = 255
        if alpha.getextrema()[0] == 0 and alpha.getbbox():
            if ImageStat.Stat(gray, mask=alpha).mean[0] > 127:
                bg = 0
        return Image.composite(gray, Image.new("L", image.size, bg), alpha)
    return image.convert("L")


def center_ink(batch):
    """Shift ink toward the MNIST center, without wrapping or clipping strokes."""
    # Weighted mean API: https://numpy.org/doc/stable/reference/generated/numpy.average.html
    pixels = batch[0, :, :, 0]
    shifts = []
    for weights in (pixels.sum(axis=1), pixels.sum(axis=0)):
        indices = np.flatnonzero(weights)
        if not len(indices):
            raise ValueError("图片为空白或笔迹太浅，请重新书写或上传。")
        center = np.average(np.arange(28), weights=weights)
        shift = round(13.5 - float(center))
        shifts.append(max(-int(indices[0]), min(shift, 27 - int(indices[-1]))))
    return np.roll(batch, shifts, axis=(1, 2))


def preprocess_image(image):
    """Adapt a Pillow drawing or upload to a single normalized MNIST input."""
    arr = np.asarray(prepare_image(image))
    # Estimate paper color from the border, leaving a white canvas unchanged.
    border = np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]))
    background = int(np.median(border))
    if background < 128:
        arr = 255 - arr
        background = 255 - background
    if background < 255:
        arr = np.minimum(arr.astype(np.uint16) + (255 - background), 255).astype(np.uint8)
    batch = process_canvas(arr)
    if batch is None:
        raise ValueError("图片为空白或笔迹太浅，请重新书写或上传。")
    return center_ink(batch)
