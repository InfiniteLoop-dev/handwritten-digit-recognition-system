"""Compare both models on the same MNIST test split without writing app history."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from predictor import DigitPredictor, MODEL_PATH, MLP_PATH
from preprocessing import normalize_mnist, preprocess_image, process_canvas


def confusion_matrix(labels, predicted):
    """Count predictions by actual digit (rows) and predicted digit (columns)."""
    # Axis convention: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, predicted), 1)
    return matrix


def evaluate(model, images, labels):
    scores = model.predict(images, batch_size=128, verbose=0)
    if scores.shape != (len(labels), 10) or not np.isfinite(scores).all():
        raise ValueError("测试输出形状或数值异常。")
    return confusion_matrix(labels, scores.argmax(axis=1))


def input_batches(images, mode):
    """Yield one dataset at a time, using the same labels for every comparison."""
    if mode != "uploads":
        yield "Standard MNIST", normalize_mnist(images)
    if mode == "compare":
        # The original cropper expects dark ink on a light background.
        yield "Box-centered uploads", np.concatenate([process_canvas(255 - img) for img in images])
    if mode != "standard":
        yield "Ink-centered uploads", np.concatenate([
            preprocess_image(Image.fromarray(img)) for img in images
        ])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--uploads", dest="mode", action="store_const", const="uploads",
                      help="Simulate image uploads using the current preprocessing code")
    mode.add_argument("--compare", dest="mode", action="store_const", const="compare",
                      help="Compare standard MNIST, box centering and ink centering")
    parser.set_defaults(mode="standard")
    parser.add_argument("--details", action="store_true", help="Print confusion matrices")
    args = parser.parse_args()
    os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent / "tmp" / "keras"))
    from tensorflow.keras.datasets import mnist

    _, (images, labels) = mnist.load_data()
    models = {p.stem: DigitPredictor.load(p).model for p in (MODEL_PATH, MLP_PATH)}
    for title, inputs in input_batches(images, args.mode):
        print(title)
        for name, model in models.items():
            matrix = evaluate(model, inputs, labels)
            correct = matrix.trace()
            print(f"{name}: {correct}/{len(labels)} ({correct / len(labels):.2%})")
            if args.details:
                print("Rows: actual 0-9. Columns: predicted 0-9.")
                print(matrix)
        print()


if __name__ == "__main__":
    main()
