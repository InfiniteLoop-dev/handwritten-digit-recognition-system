"""Connect the prediction callback, history and GUI."""
import argparse
from datetime import datetime
from threading import Lock

from predictor import DigitPredictor, MLP_PATH, demo_predict


def make_recognizer(predict, add_record):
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
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("手写数字识别系统 · 模拟模式")
    panel = ttk.Frame(root, padding=20)
    panel.pack()
    ttk.Label(panel, text="模拟模式 · 任意笔迹固定返回 7 · 历史仅本次有效").pack()
    canvas = tk.Canvas(panel, width=260, height=260, bg="#18233a")
    canvas.pack(pady=10)
    status = tk.StringVar(value="按住鼠标左键书写一个数字")
    scores = tk.StringVar()
    history = tk.Listbox(panel, height=4, width=42)

    def add_record(digit, confidence):
        time = datetime.now().strftime("%H:%M:%S")
        history.insert(0, f"{time}       {digit}       {confidence:.1%}")

    recognize = make_recognizer(demo_predict, add_record)
    points = []

    def draw(event):
        point = (event.x, event.y)
        start = points[-1] if points else point
        canvas.create_line(*start, *point, width=14, fill="white", capstyle=tk.ROUND)
        points.append(point)
        submit_button.state(["!disabled"])
        status.set("点击识别以测试流程")
        scores.set("")

    def submit():
        try:
            result = recognize(canvas.find_all() or None)
        except ValueError as error:
            status.set(str(error))
            return
        submit_button.state(["disabled"])
        digit = result["digit"]
        values = result["probabilities"]
        status.set(f"模拟结果 {digit}    {values[digit]:.1%}")
        labels = [f"{i}  {p:.0%}" for i, p in enumerate(values)]
        scores.set("    ".join(labels[:5]) + "\n" + "    ".join(labels[5:]))

    def clear():
        canvas.delete("all")
        points.clear()
        submit_button.state(["!disabled"])
        status.set("请重新书写")
        scores.set("")

    canvas.bind("<Button-1>", draw)
    canvas.bind("<B1-Motion>", draw)
    canvas.bind("<ButtonRelease-1>", lambda event: points.clear())
    buttons = ttk.Frame(panel)
    buttons.pack()
    submit_button = ttk.Button(buttons, text="识别", command=submit)
    submit_button.pack(side="left")
    ttk.Button(buttons, text="清空画板", command=clear).pack(side="left")
    ttk.Label(panel, textvariable=status).pack(pady=6)
    ttk.Label(panel, textvariable=scores, width=44, anchor="center").pack()
    ttk.Label(panel, text="本次模拟记录").pack(pady=5)
    history.pack()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="使用固定概率测试交互")
    mode.add_argument("--model", choices=("cnn", "mlp"), default="cnn", help="选择识别模型，默认 CNN")
    args = parser.parse_args()
    if args.demo:
        run_demo()
        return

    try:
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
