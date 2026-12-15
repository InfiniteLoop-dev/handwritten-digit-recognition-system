"""Compare both models on the same MNIST test split without writing app history."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from predictor import DigitPredictor, MODEL_PATH, MLP_PATH
from preprocessing import normalize_mnist, preprocess_image


def evaluate(path, images, labels):
    model = DigitPredictor.load(path).model
    scores = model.predict(images, batch_size=128, verbose=0)
    if scores.shape != (len(labels), 10) or not np.isfinite(scores).all():
        raise ValueError("测试输出形状或数值异常。")
    predicted = scores.argmax(axis=1)
    correct = np.count_nonzero(predicted == labels)
    print(f"{path.stem}: {correct}/{len(labels)} ({correct / len(labels):.2%})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uploads", action="store_true", help="把每张 MNIST 测试图作为上传图片重新裁剪、居中")
    args = parser.parse_args()
    os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent / "tmp" / "keras"))
    from tensorflow.keras.datasets import mnist

    _, (images, labels) = mnist.load_data()
    if args.uploads:
        print("MNIST · 模拟上传")
        inputs = np.concatenate([preprocess_image(Image.fromarray(img)) for img in images])
    else:
        print("MNIST · 标准测试集")
        inputs = normalize_mnist(images)
    for path in (MODEL_PATH, MLP_PATH):
        evaluate(path, inputs, labels)


if __name__ == "__main__":
    main()
