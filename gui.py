"""Tkinter front end for handwritten digit recognition."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk

from preprocessing import prepare_image

BG, INK, MUTED = "#f0f4fa", "#132841", "#546982"
BLUE, TINT, WHITE = "#205bd8", "#eaf1ff", "#ffffff"
SIZE, PEN = 300, 22


def label(parent, text, size=14, color=INK, weight="normal", **options):
    return tk.Label(parent, text=text, fg=color, bg=parent["bg"],
                    font=("Microsoft YaHei UI", -size, weight), **options)


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, relief="flat", bd=0,
                     cursor="hand2", font=("Microsoft YaHei UI", -14, "bold"),
                     fg=WHITE if primary else BLUE, bg=BLUE if primary else TINT,
                     activeforeground=WHITE, activebackground="#1646aa",
                     disabledforeground="#a4bde9", padx=14, pady=8)


def open_digit(path):
    with Image.open(path) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("图片过大，请先裁剪到数字附近。")
        image = prepare_image(source)
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return image


class DigitApp:
    def __init__(self, root, recognize, load_history, clear_history):
        self.recognize = recognize
        self.load_history = load_history
        self.clear_history = clear_history
        root.title("手写数字识别系统")
        root.configure(bg=BG, padx=22, pady=16)
        root.resizable(False, False)

        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", pady=(0, 15))
        label(header, "手写数字识别", 25, INK, "bold").pack(side="left")
        model = getattr(recognize, "model_name", "")
        label(header, f"{model}   /   MNIST   ·   28 × 28", 14, BLUE, "bold").pack(side="right")
        body = tk.Frame(root, bg=BG)
        body.pack()
        drawing, output, history = [tk.Frame(body, bg=WHITE, padx=16, pady=16) for _ in range(3)]
        drawing.pack(side="left", fill="y")
        output.pack(side="left", fill="y", padx=14)
        history.pack(side="left", fill="y")
        self.status = label(root, "", 14, MUTED, wraplength=860, justify="left")
        self.status.pack(anchor="w", pady=(12, 0))

        label(drawing, "输入一个数字", 17, INK, "bold").pack(anchor="w")
        self.canvas = tk.Canvas(drawing, width=SIZE, height=SIZE, bg=WHITE,
                                highlightthickness=1, highlightbackground="#cbd6e6",
                                cursor="crosshair")
        self.canvas.pack(pady=14)
        self.canvas.bind("<Button-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.draw)
        controls = tk.Frame(drawing, bg=WHITE)
        controls.pack(fill="x")
        button(controls, "上传图片", self.upload).pack(side="left")
        button(controls, "清空画板", self.reset).pack(side="left", padx=8)
        self.submit = button(controls, "识别", self.predict, primary=True)
        self.submit.pack(side="left", fill="x", expand=True)

        label(output, "识别结果", 17, INK, "bold").pack(anchor="w")
        self.result = tk.Canvas(output, width=245, height=357, bg=WHITE, highlightthickness=0)
        self.result.pack(pady=(12, 0))
        bar = tk.Frame(history, bg=WHITE)
        bar.pack(fill="x")
        label(bar, "识别历史", 17, INK, "bold").pack(side="left")
        button(bar, "清空历史", self.clear_records).pack(side="right")
        self.records = ttk.Treeview(history, columns=("time", "digit", "score"),
                                    show="headings", height=12, selectmode="none")
        style = ttk.Style(root)
        style.configure("Treeview", rowheight=25, foreground=INK, font=("Segoe UI", -13))
        for key, title, width in (("time", "时间", 112), ("digit", "数字", 48), ("score", "置信度", 68)):
            self.records.heading(key, text=title)
            self.records.column(key, anchor="center", width=width, stretch=False)
        scroll = ttk.Scrollbar(history, command=self.records.yview)
        self.records.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", pady=(13, 0))
        self.records.pack(fill="both", expand=True, pady=(13, 0))
        self.reset()
        self.refresh()

    def reset(self):
        self.image = Image.new("L", (SIZE, SIZE), 255)
        self.uploaded = False
        self.canvas.delete("all")
        for line in ((150, 0, 150, SIZE), (0, 150, SIZE, 150)):
            self.canvas.create_line(*line, fill="#d8e2f1", dash=(5, 5))
        self.status.config(text="按住鼠标左键书写一个数字，也可以上传单个数字的图片。")
        self.show_scores()

    def begin(self, event):
        if self.uploaded:
            self.reset()
        self.last = (event.x, event.y)
        self.show_scores()
        self.draw(event)
        self.status.config(text="写好后点击「识别」。")

    def draw(self, event):
        x, y = event.x, event.y
        r = PEN // 2
        brush = ImageDraw.Draw(self.image)
        brush.line((*self.last, x, y), fill=0, width=PEN)
        brush.ellipse((x-r, y-r, x+r, y+r), fill=0)
        self.canvas.create_line(*self.last, x, y, fill=INK, width=PEN, capstyle=tk.ROUND)
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill=INK, outline="")
        self.last = (x, y)

    def upload(self):
        path = filedialog.askopenfilename(
            title="选择数字图片", filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("全部文件", "*.*")]
        )
        if not path:
            return
        try:
            image = open_digit(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.status.config(text="无法读取图片，请选择完整、清晰且不超过 2000 万像素的图片。")
            return
        self.image = image
        self.uploaded = True
        preview = ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.LANCZOS)
        self.preview = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        self.canvas.create_image(SIZE // 2, SIZE // 2, image=self.preview)
        self.show_scores()
        self.status.config(text="图片已载入，点击「识别」。在画板上书写会替换这张图片。")

    def predict(self):
        self.submit.config(state="disabled")
        self.status.config(text="正在识别…")
        self.canvas.update_idletasks()
        try:
            prediction = self.recognize(self.image)
        except ValueError as error:
            self.status.config(text=str(error))
            self.submit.config(state="normal")
            return
        self.show_scores(prediction)
        self.status.config(text="已保存识别记录。清空画板或上传图片可以继续。")
        self.refresh()
        if "warning" in prediction:
            self.status.config(text=prediction["warning"])

    def show_scores(self, prediction=None):
        self.submit.config(state="disabled" if prediction else "normal")
        box = self.result
        box.delete("all")
        digit = prediction["digit"] if prediction else None
        scores = prediction["probabilities"] if prediction else [0] * 10
        box.create_rectangle(0, 0, 245, 77, fill=TINT, outline="")
        box.create_text(43, 37, text=digit if prediction else "–", fill=BLUE, font=("Segoe UI", -50, "bold"))
        confidence = f"置信度  {scores[digit]:.2%}" if prediction else "等待识别"
        box.create_text(88, 38, anchor="w", text=confidence, fill=BLUE, font=("Microsoft YaHei UI", -15, "bold"))
        for i, score in enumerate(scores):
            y = 102 + i * 27
            color = BLUE if i == digit else MUTED
            box.create_text(9, y, text=str(i), fill=color, font=("Segoe UI", -15, "bold"))
            box.create_rectangle(28, y - 4, 171, y + 4, fill=BG, outline="")
            if score:
                box.create_rectangle(28, y - 4, 28 + 143 * score, y + 4, fill=color, outline="")
            box.create_text(244, y, text=f"{score:.2%}" if prediction else "–", fill=color,
                            anchor="e", font=("Segoe UI", -14))

    def refresh(self):
        try:
            entries = self.load_history()
        except (OSError, ValueError) as error:
            self.status.config(text=f"历史读取失败，原文件已保留。{error}")
            return
        self.records.delete(*self.records.get_children())
        for item in entries:
            self.records.insert("", "end", values=(
                item["timestamp"][5:], item["digit"], f'{item["confidence"]:.2%}'))
        self.records.yview_moveto(0)

    def clear_records(self):
        if not messagebox.askyesno("清空历史", "确认删除全部识别记录？此操作无法撤销。"):
            return
        try:
            self.clear_history()
        except (OSError, ValueError) as error:
            self.status.config(text=f"清空失败：{error}")
            return
        self.status.config(text="已清空识别历史。")
        self.refresh()


def run_app(recognize, load_history, clear_history):
    root = tk.Tk()
    DigitApp(root, recognize, load_history, clear_history)
    root.mainloop()
