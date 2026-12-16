"""Integration checks with the supplied models. No network or user history required."""
import json
import sys
import tkinter as tk
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import history
import main
from evaluate import confusion_matrix, input_batches
from gui import DigitRecognitionGUI
from main import make_recognizer
from predictor import DigitPredictor, MLP_PATH
from preprocessing import dataset, preprocess_image, process_canvas


def seven():
    image = Image.new("L", (300, 300), 255)
    ImageDraw.Draw(image).line([(78, 47), (223, 47), (122, 250)], fill=0, width=22)
    return image


class PreprocessingTests(unittest.TestCase):
    def test_comparison_uses_current_upload_path(self):
        image = ImageOps.invert(seven().resize((28, 28)))
        images = np.asarray(image)[None, ...]
        standard, box, ink = [batch for _, batch in input_batches(images, "compare")]
        np.testing.assert_allclose(standard[0, :, :, 0], images[0] / 255.0)
        np.testing.assert_array_equal(box, process_canvas(255 - images[0]))
        np.testing.assert_array_equal(ink, preprocess_image(image))

    def test_confusion_matrix_counts_repeated_misses_by_true_digit(self):
        matrix = confusion_matrix([7, 7, 7, 9], [7, 9, 9, 9])
        self.assertEqual(matrix.trace(), 2)
        self.assertEqual(matrix[7, 9], 2)
        self.assertEqual(matrix[9, 7], 0)
        self.assertEqual(matrix.sum(), 4)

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

    def make_app(self, predict=main.demo_predict):
        recognize = make_recognizer(predict, history.add_record)
        return DigitRecognitionGUI(self.make_root(), recognize, history.load_history, history.clear_history)

    def draw_seven(self, app):
        app.start_drawing(SimpleNamespace(x=78, y=47))
        for x, y in [(223, 47), (215, 63), (170, 142), (122, 250)]:
            app.draw_digit(SimpleNamespace(x=x, y=y))
        app.stop_drawing(None)

    def test_demo_does_not_touch_history(self):
        history.add_record(4, 0.85)
        saved = self.history_file.read_bytes()
        with patch.object(sys, "argv", ["main.py", "--demo"]), \
                patch("gui.run_app") as run, patch.object(history, "load_history") as read, \
                patch.object(DigitPredictor, "load") as load:
            main.main()
            recognize, load_history, clear_history = run.call_args.args
            self.assertEqual(recognize.model_name, "DEMO")
            app = DigitRecognitionGUI(self.make_root(), recognize, load_history, clear_history)
            self.draw_seven(app)
            app.submit.invoke()
            self.assertEqual(app.result_label["text"], "7")
            self.assertEqual(len(app.history_table.get_children()), 1)
            self.assertEqual(len(load_history()), 1)
            with patch("gui.messagebox.askyesno", return_value=True):
                app.delete_history()
            self.assertEqual(load_history(), [])
            read.assert_not_called()
            load.assert_not_called()
        self.assertEqual(self.history_file.read_bytes(), saved)

    def test_save_failure_keeps_gui_result_and_previous_history(self):
        history.add_record(3, 0.83)
        original = self.history_file.read_bytes()
        app = self.make_app()
        self.draw_seven(app)
        with patch.object(Path, "replace", side_effect=PermissionError("read only")), \
                patch("gui.messagebox.showwarning") as warning:
            app.submit.invoke()
        warning.assert_called_once()
        self.assertIn("历史保存失败", warning.call_args.args[1])
        self.assertEqual(app.confidence_label["text"], "Confidence: 90.00%")
        self.assertEqual(self.history_file.read_bytes(), original)
        self.assertFalse((self.folder / "history.json.tmp").exists())
        self.assertEqual(len(app.history_table.get_children()), 1)

    def test_probability_bars_and_new_stroke(self):
        app = self.make_app()
        self.draw_seven(app)
        app.submit.invoke()
        self.assertEqual(len(app.progress_bars), 10)
        for i, score in enumerate(main.demo_predict(app.image)["probabilities"]):
            self.assertAlmostEqual(app.progress_bars[i]["value"], score * 100)
            self.assertEqual(app.percentage_labels[i]["text"], f"{score:.2%}")
        app.start_drawing(SimpleNamespace(x=150, y=130))
        self.assertEqual(app.submit["state"], "normal")
        self.assertEqual(app.result_label["text"], "-")
        self.assertTrue(all(bar["value"] == 0 for bar in app.progress_bars))
        self.assertEqual(len(app.history_table.get_children()), 1)

    def test_brush_and_undo_restore_pixels_and_canvas_items(self):
        app = self.make_app()
        self.draw_seven(app)
        pixels, items = app.image.tobytes(), app.canvas.find_all()
        app.brush_scale.set(32)
        self.assertEqual(app.brush_value_label["text"], "32px")
        app.start_drawing(SimpleNamespace(x=35, y=120))
        app.draw_digit(SimpleNamespace(x=45, y=140))
        app.stop_drawing(None)
        self.assertNotEqual(app.image.tobytes(), pixels)
        app.undo_button.invoke()
        self.assertEqual(app.image.tobytes(), pixels)
        self.assertEqual(app.canvas.find_all(), items)
        app.undo_button.invoke()
        self.assertIsNone(app.image.getbbox())
        self.assertEqual(app.undo_button["state"], "disabled")

    def test_undo_mid_stroke_ignores_remaining_mouse_motion(self):
        app = self.make_app()
        app.start_drawing(SimpleNamespace(x=20, y=20))
        app._on_enter_key(SimpleNamespace(widget=app.canvas))
        self.assertEqual(history.load_history(), [])
        app.undo_stroke()
        for x in (25, 30):
            app.draw_digit(SimpleNamespace(x=x, y=30))
        self.assertIsNone(app.image.getbbox())
        self.assertFalse(app.canvas.find_all())

    def test_history_controls_and_enter_key(self):
        app = self.make_app()
        self.assertEqual(app.clear_history_button["state"], "disabled")
        self.draw_seven(app)
        for _ in range(2):
            app._on_enter_key(SimpleNamespace(widget=app.canvas))
        self.assertEqual(app.history_title_label["text"], "Recognition History (1)")
        self.assertEqual(app.progress_bars[7]["style"], "Top.Horizontal.TProgressbar")
        self.assertEqual(app.clear_history_button["state"], "normal")
        with patch("gui.messagebox.askyesno", return_value=True):
            app.clear_history_button.invoke()
        self.assertEqual(app.clear_history_button["state"], "disabled")
        self.assertEqual(app.result_label["text"], "7")

    def test_upload_transparency_and_cancel(self):
        app = self.make_app()
        path = self.folder / "transparent.png"
        for color in ("black", "white"):
            image = Image.new("RGBA", seven().size, color)
            image.putalpha(ImageOps.invert(seven()))
            image.save(path)
            with patch("gui.filedialog.askopenfilename", return_value=str(path)):
                app.upload_image()
            np.testing.assert_array_equal(preprocess_image(app.uploaded_image), preprocess_image(seven()))
            previous = app.uploaded_image
            with patch("gui.filedialog.askopenfilename", return_value=""):
                app.upload_image()
            self.assertIs(app.uploaded_image, previous)
            self.assertIsNotNone(app.photo)

    def test_real_mlp_gui_blank_upload_and_retry(self):
        app = self.make_app(DigitPredictor.load(MLP_PATH).predict)
        path = self.folder / "blank.png"
        Image.new("L", (100, 100), 255).save(path)
        with patch("gui.filedialog.askopenfilename", return_value=str(path)), \
                patch("gui.messagebox.showwarning") as warning:
            app.upload_image()
            app.submit.invoke()
            warning.assert_called_once()
            self.assertIn("空白", warning.call_args.args[1])
            self.assertEqual(app.submit["state"], "normal")
            self.assertFalse(self.history_file.exists())
            seven().save(path)
            app.upload_image()
            app.submit.invoke()
        self.assertEqual(app.result_label["text"], "7")
        self.assertEqual([r["digit"] for r in history.load_history()], [7])

    def test_real_cnn_app(self):
        app = self.make_app(DigitPredictor.load().predict)
        with patch("gui.messagebox.showwarning") as warning:
            app.submit.invoke()
            warning.assert_called_once()
        self.assertEqual(history.load_history(), [])

        path = self.folder / "上传.png"
        with patch("gui.filedialog.askopenfilename", return_value=str(path)):
            path.write_bytes(b"bad image")
            with patch("gui.messagebox.showerror") as error:
                app.upload_image()
                error.assert_called_once()
            self.assertIsNone(app.uploaded_image)
            ImageOps.invert(seven()).save(path)
            app.upload_image()
            app.submit.invoke()
            app.submit.invoke()
        self.assertEqual([r["digit"] for r in history.load_history()], [7])

        self.draw_seven(app)
        self.assertIsNone(app.uploaded_image)
        app.submit.invoke()
        self.assertEqual(app.result_label["text"], "7")
        app.clear_canvas()
        self.assertIsNone(app.image.getbbox())
        self.assertEqual([r["digit"] for r in history.load_history()], [7, 7])
        self.assertEqual(len(app.history_table.get_children()), 2)
        with patch("gui.messagebox.askyesno", return_value=False):
            app.delete_history()
        self.assertEqual(len(history.load_history()), 2)
        with patch("gui.messagebox.askyesno", return_value=True):
            app.delete_history()
        self.assertEqual(history.load_history(), [])
        self.assertFalse(app.history_table.get_children())


if __name__ == "__main__":
    unittest.main()
