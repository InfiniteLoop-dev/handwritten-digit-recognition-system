"""Check the training protocol and the two supplied models offline."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from predictor import DigitPredictor, MLP_PATH, MODEL_PATH
from train import METRICS, select_cnn, train_model, write_history


class TrainingTests(unittest.TestCase):
    def test_model_definitions_match_saved_networks(self):
        from model import build_cnn, build_mlp

        images = np.random.default_rng(42).random((3, 28, 28, 1), dtype=np.float32)
        for path, network in [(MODEL_PATH, build_cnn(16)), (MLP_PATH, build_mlp())]:
            with self.subTest(path=path.name):
                loaded = DigitPredictor.load(path).model
                self.assertEqual(network.count_params(), loaded.count_params())
                network.set_weights(loaded.get_weights())
                np.testing.assert_allclose(
                    network(images, training=False), loaded(images, training=False), atol=1e-6
                )

    def test_training_settings(self):
        model = Mock()
        images, labels = object(), object()
        train_model(model, images, labels)
        model.compile.assert_called_once_with(
            optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
        )
        model.fit.assert_called_once_with(
            images, labels, epochs=5, batch_size=128, validation_split=0.1, verbose=2
        )

    def test_selection_uses_final_epoch_and_breaks_ties(self):
        smaller = {"val_accuracy": [0.99, 0.95]}
        self.assertEqual(select_cnn(smaller, {"val_accuracy": [0.91, 0.96]}), "CNN_32")
        self.assertEqual(select_cnn(smaller, {"val_accuracy": [0.92, 0.95]}), "CNN_16")

    def test_bundled_training_log_matches_selection(self):
        with MODEL_PATH.with_name("training_history.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 15)
        histories = {}
        for name in ("CNN_16", "CNN_32", "MLP"):
            group = [r for r in rows if r["model"] == name]
            self.assertEqual([int(r["epoch"]) for r in group], list(range(1, 6)))
            histories[name] = {"val_accuracy": [float(r["val_accuracy"]) for r in group]}
        chosen = select_cnn(histories["CNN_16"], histories["CNN_32"])
        self.assertEqual(chosen, "CNN_16")
        for row in rows:
            self.assertEqual(row["selected"], str(row["model"] in (chosen, "MLP")))

    def test_csv_round_trip_and_overwrite_protection(self):
        history = {key: [0.5, 0.75] for key in METRICS}
        results = {name: (history, 1.234) for name in ("CNN_16", "CNN_32", "MLP")}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "training_history.csv"
            write_history(path, results, "CNN_32")
            with self.assertRaises(FileExistsError):
                write_history(path, results, "CNN_16")
            with path.open(encoding="utf-8") as file:
                reader = csv.DictReader(file)
                self.assertEqual(
                    reader.fieldnames, ["model", "epoch", *METRICS, "fit_seconds", "selected"]
                )
                rows = list(reader)
            self.assertEqual(len(rows), 6)
            self.assertEqual([r["selected"] for r in rows[::2]], ["False", "True", "True"])
            self.assertEqual([r["fit_seconds"] for r in rows], ["1.23"] * 6)
