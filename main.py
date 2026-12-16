"""Connect the prediction callback, history and GUI."""
import argparse
from datetime import datetime
from threading import Lock

from predictor import DigitPredictor, MLP_PATH, demo_predict


def make_recognizer(predict, add_record):
    # Non-blocking lock API: https://docs.python.org/3/library/threading.html#lock-objects
    busy = Lock()

    def recognize(image):
        if not busy.acquire(blocking=False):
            raise ValueError("正在识别，请稍候。")
        try:
            result = predict(image)
            digit = result["digit"]
            try:
                add_record(digit, result["probabilities"][digit])
            except (OSError, ValueError) as error:
                result = {**result, "warning": f"识别成功，历史保存失败：{error}"}
            return result
        finally:
            busy.release()

    return recognize


def run_demo():
    from gui import run_app

    records = []

    def add_record(digit, confidence):
        records.insert(0, {
            "digit": digit,
            "confidence": confidence,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    recognize = make_recognizer(demo_predict, add_record)
    recognize.model_name = "DEMO"
    run_app(recognize, records.copy, records.clear)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="使用固定概率测试交互")
    mode.add_argument("--model", choices=("cnn", "mlp"), default="cnn", help="选择识别模型，默认 CNN")
    args = parser.parse_args()
    try:
        if args.demo:
            run_demo()
            return
        predictor = DigitPredictor.load() if args.model == "cnn" else DigitPredictor.load(MLP_PATH)
        from gui import run_app
        from history import add_record, load_history, clear_history
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"启动失败：{error}\n请使用项目中的 start.cmd，环境配置见 README.md。\n")

    recognize = make_recognizer(predictor.predict, add_record)
    recognize.model_name = args.model.upper()
    run_app(recognize, load_history, clear_history)


if __name__ == "__main__":
    main()
