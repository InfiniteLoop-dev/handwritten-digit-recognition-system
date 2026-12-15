"""Integration checks with the supplied models. No network or user history required."""
import json
import sys
import tkinter as tk
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import history
import main
from gui import DigitApp
from main import make_recognizer
from predictor import DigitPredictor, MLP_PATH
from preprocessing import dataset, preprocess_image, process_canvas


def seven():
    image = Image.new("L", (300, 300), 255)
    ImageDraw.Draw(image).line([(78, 47), (223, 47), (122, 250)], fill=0, width=22)
    return image


class PreprocessingTests(unittest.TestCase):
    def test_canvas_and_upload(self):
        image = seven()
        original = process_canvas(np.asarray(image))
        expected = preprocess_image(image)
        self.assertEqual(expected.shape, (1, 28, 28, 1))
        self.assertEqual(expected.dtype, np.float32)
        self.assertEqual(expected.max(), 1)
        self.assertEqual(expected.min(), 0)
        self.assertEqual(np.flatnonzero(original[0].max(axis=(1, 2))).tolist(), list(range(4, 24)))
        self.assertAlmostEqual(float(original.sum()), float(expected.sum()), places=4)
        for axis in (0, 1):
            weights = expected[0, :, :, 0].sum(axis=axis)
            self.assertAlmostEqual(np.average(np.arange(28), weights=weights), 13.5, delta=0.51)
        for color in ("white", "black"):
            transparent = Image.new("RGBA", image.size, color)
            transparent.putalpha(ImageOps.invert(image))
            np.testing.assert_array_equal(preprocess_image(transparent), expected)
        np.testing.assert_array_equal(preprocess_image(ImageOps.invert(image)), expected)
        np.testing.assert_array_equal(preprocess_image(image.convert("RGB")), expected)

    def test_blank(self):
        for color in (0, 127, 255):
            with self.assertRaisesRegex(ValueError, "空白"):
                preprocess_image(Image.new("L", (28, 28), color))

    def test_dataset_normalizes_both_splits(self):
        images = np.full((2, 28, 28), 255, dtype=np.uint8)
        labels = np.array([1, 2], dtype=np.uint8)
        data = ((images, labels), (images[:1], labels[:1]))
        with TemporaryDirectory() as folder, patch("tensorflow.keras.datasets.mnist.load_data", return_value=data):
            dataset(folder)
            for name, n in (("train", 2), ("test", 1)):
                x = np.load(Path(folder) / f"x_{name}.npy")
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(x.shape, (n, 28, 28, 1))
                self.assertTrue((x == 1).all())
                np.testing.assert_array_equal(np.load(Path(folder) / f"y_{name}.npy"), labels[:n])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.history_file = self.folder / "history.json"
        self.enterContext(patch.object(history, "HISTORY_FILE", self.history_file))

    def test_history_round_trip(self):
        self.assertEqual(history.load_history(), [])
        history.add_record(3, 0.86)
        history.add_record(6, 0.92)
        records = json.loads(self.history_file.read_text(encoding="utf-8"))
        self.assertEqual(records, history.load_history())
        self.assertEqual([item["digit"] for item in records], [6, 3])
        history.clear_history()
        self.assertFalse(self.history_file.exists())
        self.assertEqual(history.load_history(), [])

    def test_existing_history_compatible(self):
        previous = {"digit": 5, "confidence": 0.72, "timestamp": "2026-12-14 09:01:02"}
        self.history_file.write_text(json.dumps([previous], indent=2), encoding="utf-8")
        self.assertEqual(history.load_history(), [previous])
        recognize = make_recognizer(main.demo_predict, history.add_record)
        recognize(seven())
        newest, older = history.load_history()
        self.assertEqual(older, previous)
        self.assertEqual((newest["digit"], newest["confidence"]), (7, 0.9))

    def test_invalid_file_preserved(self):
        self.history_file.write_text("[", encoding="utf-8")
        with self.assertRaises(OSError):
            history.add_record(1, 0.95)
        self.assertEqual(self.history_file.read_text(encoding="utf-8"), "[")

    def test_real_mlp(self):
        result = DigitPredictor.load(MLP_PATH).predict(seven())
        self.assertEqual(result["digit"], 7)
        self.assertAlmostEqual(sum(result["probabilities"]), 1, places=5)
        self.assertFalse(self.history_file.exists())

    def make_root(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        root.withdraw()
        self.addCleanup(root.destroy)
        return root

    def test_demo_does_not_touch_history(self):
        history.add_record(4, 0.85)
        saved = self.history_file.read_bytes()
        root = self.make_root()
        with patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop"), \
                patch.object(sys, "argv", ["main.py", "--demo"]), \
                patch.object(history, "load_history") as read:
            main.main()
            panel, = root.winfo_children()
            canvas = next(w for w in panel.winfo_children() if isinstance(w, tk.Canvas))
            records = next(w for w in panel.winfo_children() if isinstance(w, tk.Listbox))
            controls = next(w for w in panel.winfo_children() if isinstance(w, ttk.Frame))
            canvas.create_line(20, 20, 50, 50)
            next(w for w in controls.winfo_children() if w.cget("text") == "识别").invoke()
            self.assertEqual(records.size(), 1)
            read.assert_not_called()
        self.assertEqual(self.history_file.read_bytes(), saved)

    def test_save_failure_keeps_gui_result_and_previous_history(self):
        history.add_record(3, 0.83)
        original = self.history_file.read_bytes()
        recognize = make_recognizer(main.demo_predict, history.add_record)
        app = DigitApp(self.make_root(), recognize, history.load_history, history.clear_history)
        app.image = seven()
        with patch.object(Path, "replace", side_effect=PermissionError("read only")):
            app.submit.invoke()
        self.assertIn("历史保存失败", app.status.cget("text"))
        texts = [app.result.itemcget(i, "text") for i in app.result.find_all() if app.result.type(i) == "text"]
        self.assertIn("置信度  90.00%", texts)
        self.assertEqual(self.history_file.read_bytes(), original)
        self.assertFalse((self.folder / "history.json.tmp").exists())
        self.assertEqual(len(app.records.get_children()), 1)

    def test_real_cnn_app(self):
        predictor = DigitPredictor.load()
        root = self.make_root()
        recognize = make_recognizer(predictor.predict, history.add_record)
        app = DigitApp(root, recognize, history.load_history, history.clear_history)
        app.submit.invoke()
        self.assertIn("空白", app.status.cget("text"))
        self.assertEqual(history.load_history(), [])

        path = self.folder / "上传.png"
        with patch("gui.filedialog.askopenfilename", return_value=str(path)):
            path.write_bytes(b"bad image")
            app.upload()
            self.assertIn("无法读取", app.status.cget("text"))
            ImageOps.invert(seven()).save(path)
            app.upload()
            app.submit.invoke()
            app.submit.invoke()
        self.assertEqual([r["digit"] for r in history.load_history()], [7])

        app.begin(SimpleNamespace(x=78, y=47))
        for x, y in [(223, 47), (215, 63), (170, 142), (122, 250)]:
            app.draw(SimpleNamespace(x=x, y=y))
        app.submit.invoke()
        app.reset()
        self.assertEqual([r["digit"] for r in history.load_history()], [7, 7])
        self.assertEqual(len(app.records.get_children()), 2)
        with patch("gui.messagebox.askyesno", return_value=False):
            app.clear_records()
        self.assertEqual(len(history.load_history()), 2)
        with patch("gui.messagebox.askyesno", return_value=True):
            app.clear_records()
        self.assertEqual(history.load_history(), [])
        self.assertFalse(app.records.get_children())


if __name__ == "__main__":
    unittest.main()
