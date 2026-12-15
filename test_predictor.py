"""Run with python -m unittest test_predictor -v. No model or third-party packages required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import sys

import main
from predictor import DigitPredictor, demo_predict, format_prediction


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.batch = Mock(shape=(1, 28, 28, 1), dtype="float32")
        self.batch.min.return_value = 0
        self.batch.max.return_value = 1
        self.preprocess = Mock(return_value=self.batch)
        self.output = Mock(shape=(1, 10))
        self.output.__getitem__ = Mock(return_value=[0.0] * 9 + [1.0])
        self.model = Mock()
        self.model.predict.return_value = self.output
        self.predictor = DigitPredictor(self.model, self.preprocess)
        self.save = Mock()
        self.recognize = main.make_recognizer(self.predictor.predict, self.save)
        self.image = object()

    def reject(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.recognize(self.image)
        self.save.assert_not_called()

    def test_success(self):
        result = self.recognize(self.image)
        self.preprocess.assert_called_once_with(self.image)
        self.model.predict.assert_called_once_with(self.batch, verbose=0)
        self.output.__getitem__.assert_called_once_with(0)
        self.assertEqual(result["digit"], 9)
        self.save.assert_called_once_with(9, 1.0)

    def test_missing_image(self):
        self.image = None
        self.reject("手写")
        self.preprocess.assert_not_called()

    def test_corrupt_image(self):
        self.preprocess.side_effect = OSError("truncated")
        self.reject("重新上传")
        self.model.predict.assert_not_called()

    def test_preprocessor_message(self):
        self.preprocess.side_effect = ValueError("没有笔迹")
        self.reject("没有笔迹")

    def test_bad_batch(self):
        for batch in (None, [], Mock(shape=(28, 28)), Mock(shape=self.batch.shape, dtype="uint8")):
            with self.subTest(batch=batch):
                self.preprocess.return_value = batch
                self.reject("float32")
        self.model.predict.assert_not_called()

    def test_invalid_pixels(self):
        for low, high in [(-0.1, 1), (0, 255), (float("nan"), 1), (0, float("inf"))]:
            with self.subTest(low=low, high=high):
                self.batch.min.return_value = low
                self.batch.max.return_value = high
                self.reject("像素")
        self.model.predict.assert_not_called()

    def test_blank_image(self):
        for value in (0, 1, 0.5):
            self.batch.min.return_value = self.batch.max.return_value = value
            self.reject("空白")
        self.model.predict.assert_not_called()

    def test_model_failure_and_retry(self):
        self.model.predict.side_effect = [RuntimeError("backend"), self.output]
        self.reject("预测失败")
        self.recognize(self.image)
        self.save.assert_called_once()

    def test_wrong_output(self):
        for output in (None, [], Mock(shape=(10,)), Mock(shape=(2, 10))):
            self.model.predict.return_value = output
            self.reject("输出形状")

    def test_invalid_scores(self):
        for scores in (None, [None], [0] * 9, [0] * 10, [0.2] * 10,
                       [1.1, -0.1] + [0] * 8, [float("nan")] * 10, [float("inf")] * 10):
            with self.subTest(scores=scores):
                self.output.__getitem__.return_value = scores
                self.reject("概率")

    def test_rounding_and_tie(self):
        self.assertEqual(format_prediction([0.10000001] * 10)["digit"], 0)

    def test_history_failure_preserves_prediction(self):
        for error in (PermissionError(), ValueError("invalid JSON")):
            self.save.side_effect = error
            result = self.recognize(self.image)
            self.assertEqual(result["digit"], 9)
            self.assertIn("历史保存失败", result["warning"])

    def test_overlapping_request(self):
        def save(digit, confidence):
            with self.assertRaisesRegex(ValueError, "正在识别"):
                self.recognize(self.image)

        self.save.side_effect = save
        self.recognize(self.image)
        self.model.predict.assert_called_once()
        self.save.assert_called_once()

    def test_missing_model(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                DigitPredictor.load(Path(folder) / "missing.keras")

    def test_broken_model(self):
        models = Mock()
        models.load_model.side_effect = RuntimeError("incompatible")
        with patch.dict(sys.modules, {"tensorflow.keras.models": models, "preprocessing": Mock()}):
            with self.assertRaisesRegex(ValueError, "无法加载模型"):
                DigitPredictor.load(Path(__file__))

    def test_demo(self):
        with self.assertRaises(ValueError):
            demo_predict(None)
        result = demo_predict(self.image)
        self.assertEqual(result["digit"], 7)
        self.assertEqual(result["probabilities"][7], 0.9)

    def test_startup_and_reuse(self):
        gui, history = Mock(), Mock()
        with patch.dict(sys.modules, {"gui": gui, "history": history}), \
                patch.object(DigitPredictor, "load", return_value=self.predictor) as load, \
                patch.object(sys, "argv", ["main.py"]):
            main.main()
            recognize, read, clear = gui.run_app.call_args.args
            self.assertIs(read, history.load_history)
            self.assertIs(clear, history.clear_history)
            recognize(self.image)
            recognize(self.image)
            load.assert_called_once()
            self.assertEqual(history.add_record.call_count, 2)


if __name__ == "__main__":
    unittest.main()
