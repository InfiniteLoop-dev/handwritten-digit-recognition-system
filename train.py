"""Train two CNN candidates and an MLP baseline without replacing the app models."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from preprocessing import normalize_mnist

ROOT = Path(__file__).resolve().parent
METRICS = ("accuracy", "loss", "val_accuracy", "val_loss")


def train_model(model, images, labels, epochs=5):
    # Integer labels and Adam follow the TensorFlow MNIST quickstart.
    # https://www.tensorflow.org/tutorials/quickstart/beginner
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    start = perf_counter()
    history = model.fit(
        images, labels, epochs=epochs, batch_size=128, validation_split=0.1, verbose=2
    )
    return history.history, perf_counter() - start


def select_cnn(history16, history32):
    """Use final validation accuracy, favoring the smaller network on ties."""
    return "CNN_16" if history16["val_accuracy"][-1] >= history32["val_accuracy"][-1] else "CNN_32"


def write_history(path, results, selected):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "epoch", *METRICS, "fit_seconds", "selected"))
        for name, (history, seconds) in results.items():
            # fit_seconds is the total fit time for this model, repeated per epoch.
            for i in range(len(history["loss"])):
                scores = [history[key][i] for key in METRICS]
                writer.writerow(
                    (name, i + 1, *scores, round(seconds, 2), name in (selected, "MLP"))
                )


def run_training(output_root, smoke=False):
    # Share the evaluation cache. This must be set before importing TensorFlow.
    os.environ.setdefault("KERAS_HOME", str(ROOT / "tmp" / "keras"))
    import tensorflow as tf
    from model import build_cnn, build_mlp

    # https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    if smoke:
        print("Smoke test only: one epoch on a small subset. Do not report these scores.")
        x_train, y_train = x_train[:1280], y_train[:1280]
        x_test, y_test = x_test[:256], y_test[:256]
    images = normalize_mnist(x_train)
    epochs = 1 if smoke else 5
    results = {}
    candidates = {}
    for filters in (16, 32):
        tf.keras.utils.set_random_seed(42)
        name = f"CNN_{filters}"
        print(f"Training {name}")
        candidates[name] = build_cnn(filters)
        results[name] = train_model(candidates[name], images, y_train, epochs)

    selected = select_cnn(results["CNN_16"][0], results["CNN_32"][0])
    print(f"Selected {selected}")
    tf.keras.utils.set_random_seed(42)
    mlp = build_mlp()
    print("Training MLP")
    results["MLP"] = train_model(mlp, images, y_train, epochs)

    output_root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="smoke-" if smoke else "mnist-", dir=output_root))
    write_history(folder / "training_history.csv", results, selected)
    test_images = normalize_mnist(x_test)
    for name, model in (("cnn", candidates[selected]), ("mlp", mlp)):
        model.save(folder / f"{name}_model.keras")
        loss, accuracy = model.evaluate(test_images, y_test, verbose=0)
        print(f"{name.upper()} test loss {loss:.4f}, accuracy {accuracy:.2%}")
    print(f"Saved results in {folder}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check the workflow on a small subset")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "runs",
        help="Parent directory for a new run (default: runs beside train.py)",
    )
    args = parser.parse_args()
    run_training(args.output_root, smoke=args.smoke)
