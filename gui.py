"""Tkinter interface for drawing, uploading and recognizing handwritten digits."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageOps, ImageTk, UnidentifiedImageError

from preprocessing import prepare_image

# Event binding and preview API references checked during integration:
# https://docs.python.org/3/library/tkinter.html
# https://pillow.readthedocs.io/en/stable/reference/ImageOps.html
MAX_UNDO_STEPS = 30


def open_digit(path):
    try:
        with Image.open(path) as source:
            if source.width * source.height > 20_000_000:
                raise ValueError("Please crop the image to 20 megapixels or less.")
            image = prepare_image(source)
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            return image
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "Could not read the selected image. Please choose a valid PNG, JPG, BMP, or WEBP file."
        ) from error


def _format_backend_message(message):
    text = str(message)
    if "空白" in text:
        return (
            "The input appears blank or too faint. Please draw or upload a clearer digit.\n\n"
            f"Details: {text}"
        )
    if "历史保存失败" in text:
        return (
            "Prediction succeeded, but saving to history failed.\n\n"
            f"Details: {text}"
        )
    if "正在识别" in text:
        return f"Recognition is already in progress. Please wait.\n\nDetails: {text}"
    return text


class DigitRecognitionGUI:
    def __init__(self, root, recognize, load_history, clear_history):
        self.root = root
        self.recognize = recognize
        self.load_history = load_history
        self.clear_history = clear_history

        self.bg = "#F1F5F9"
        self.navy = "#14243D"
        self.navy_hover = "#1E3A5F"
        self.blue = "#2563EB"
        self.blue_active = "#1D4ED8"
        self.bar_muted = "#93C5FD"
        self.white = "#FFFFFF"
        self.muted = "#64748B"
        self.border = "#CBD5E1"
        self.secondary_bg = "#E2E8F0"
        self.secondary_active = "#CBD5E1"
        self.disabled_bg = "#CBD5E1"
        self.disabled_fg = "#64748B"
        self.danger_bg = "#DC2626"
        self.danger_active = "#B91C1C"

        self.root.title("AI Handwritten Digit Recognition")
        self.root.configure(bg=self.bg)

        self.canvas_size = 280
        self.brush_size = 18
        self._undo_stack = []
        self._current_stroke_items = None

        self.create_widgets()
        self.bind_shortcuts()
        self.clear_canvas()
        self.root.update_idletasks()
        self.root.minsize(self.root.winfo_reqwidth(), self.root.winfo_reqheight())
        self.refresh_history()

    # Create GUI
    def create_widgets(self):
        compact = self.root.winfo_screenheight() < 800
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Horizontal.TProgressbar",
            background=self.bar_muted,
            troughcolor="#E2E8F0",
            bordercolor="#E2E8F0",
            lightcolor=self.bar_muted,
            darkcolor=self.bar_muted,
        )
        style.configure(
            "Top.Horizontal.TProgressbar",
            background=self.blue,
            troughcolor="#E2E8F0",
            bordercolor="#E2E8F0",
            lightcolor=self.blue,
            darkcolor=self.blue,
        )

        style.configure(
            "Treeview",
            font=("Segoe UI", -14),
            rowheight=24,
            fieldbackground=self.white,
            background=self.white,
            foreground=self.navy,
        )
        style.configure(
            "Treeview.Heading",
            background=self.navy,
            foreground=self.white,
            font=("Segoe UI", -14, "bold"),
            relief="flat",
        )
        style.map(
            "Treeview.Heading",
            background=[("active", self.navy_hover), ("pressed", self.navy)],
            foreground=[("active", self.white), ("pressed", self.white)],
        )

        style.configure(
            "Brush.Horizontal.TScale",
            background=self.white,
            troughcolor="#E2E8F0",
        )

        # Header
        header = tk.Frame(self.root, bg=self.navy)
        header.pack(fill="x")

        tk.Label(
            header,
            text="AI Digit Recognition",
            font=("Segoe UI", -25, "bold"),
            bg=self.navy,
            fg=self.white,
        ).pack(side="left", padx=20, pady=2 if compact else 6)

        model = getattr(self.recognize, "model_name", "")
        subtitle = f"{model}  ·  MNIST" if model else "Handwritten Digit Recognition System"
        if model == "DEMO":
            subtitle = "DEMO  ·  Always predicts 7  ·  Temporary history"

        tk.Label(header, text=subtitle, font=("Segoe UI", -15), bg=self.navy, fg="#CBD5E1").pack(
            side="right", padx=20
        )

        # Main container
        main = tk.Frame(self.root, bg=self.bg)
        main.pack(fill="x", padx=16, pady=5 if compact else 8)

        main.columnconfigure(0, weight=1, uniform="panels", minsize=400)
        main.columnconfigure(1, weight=1, uniform="panels", minsize=400)
        main.rowconfigure(0, weight=1)

        # Left panel
        left = tk.Frame(main, bg=self.white, padx=20, pady=4 if compact else 8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left, text="Input Digit", font=("Segoe UI", -19, "bold"), bg=self.white, fg=self.navy
        ).pack()

        self.input_hint_label = tk.Label(
            left,
            text="Draw a number from 0 to 9",
            font=("Segoe UI", -13),
            bg=self.white,
            fg=self.muted,
        )
        self.input_hint_label.pack(pady=(1, 4))

        # Centered container aligned to the canvas width
        canvas_column = tk.Frame(left, bg=self.white)
        canvas_column.pack()

        # Drawing canvas
        self.canvas = tk.Canvas(
            canvas_column,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            highlightthickness=1,
            highlightbackground=self.border,
            cursor="crosshair",
        )
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw_digit)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        # Compact drawing toolbar (Brush size + Undo)
        toolbar = tk.Frame(canvas_column, bg=self.white)
        toolbar.pack(fill="x", pady=(3, 3) if compact else (6, 5))

        tk.Label(
            toolbar, text="Brush", font=("Segoe UI", -13), bg=self.white, fg=self.muted
        ).pack(side="left")

        self.brush_var = tk.IntVar(value=self.brush_size)
        self.brush_scale = ttk.Scale(
            toolbar,
            from_=8,
            to=32,
            length=100,
            orient="horizontal",
            variable=self.brush_var,
            command=self._on_brush_change,
            style="Brush.Horizontal.TScale",
        )
        self.brush_scale.pack(side="left", fill="x", expand=True, padx=6)

        self.brush_value_label = tk.Label(
            toolbar,
            text=f"{self.brush_size}px",
            font=("Segoe UI", -12),
            width=4,
            anchor="e",
            bg=self.white,
            fg=self.muted,
        )
        self.brush_value_label.pack(side="left", padx=(0, 6))

        self.undo_button = tk.Button(
            toolbar,
            text="Undo",
            command=self.undo_stroke,
            bg=self.secondary_bg,
            fg=self.navy,
            activebackground=self.secondary_active,
            activeforeground=self.navy,
            disabledforeground=self.disabled_fg,
            font=("Segoe UI", -13),
            relief="flat",
            padx=10,
            pady=1,
            cursor="hand2",
        )
        self.undo_button.pack(side="right")

        # Recognize button
        self.submit = tk.Button(
            canvas_column,
            text="Recognize Digit",
            command=self.recognize_digit,
            bg=self.blue,
            fg=self.white,
            activebackground=self.blue_active,
            activeforeground=self.white,
            disabledforeground=self.disabled_fg,
            font=("Segoe UI", -15, "bold"),
            relief="flat",
            cursor="hand2",
        )
        self.submit.pack(fill="x", pady=(0, 5), ipady=2)

        buttons = tk.Frame(canvas_column, bg=self.white)
        buttons.pack(fill="x")

        # Clear canvas button
        tk.Button(
            buttons,
            text="Clear Canvas",
            command=self.clear_canvas,
            bg=self.secondary_bg,
            fg=self.navy,
            activebackground=self.secondary_active,
            activeforeground=self.navy,
            font=("Segoe UI", -14),
            relief="flat",
            cursor="hand2",
        ).pack(side="left", fill="x", expand=True, padx=(0, 6), ipady=2)

        # Upload image button
        tk.Button(
            buttons,
            text="Upload Image",
            command=self.upload_image,
            bg=self.secondary_bg,
            fg=self.navy,
            activebackground=self.secondary_active,
            activeforeground=self.navy,
            font=("Segoe UI", -14),
            relief="flat",
            cursor="hand2",
        ).pack(side="left", fill="x", expand=True, ipady=2)

        tk.Label(
            left,
            text="Enter: Recognize · Ctrl+Z: Undo · Esc: Clear · Ctrl+O: Upload",
            font=("Segoe UI", -11),
            bg=self.white,
            fg="#94A3B8",
        ).pack(pady=(5, 0))

        # Right panel
        right = tk.Frame(main, bg=self.white, padx=20, pady=8)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right,
            text="Prediction Result",
            font=("Segoe UI", -19, "bold"),
            bg=self.white,
            fg=self.navy,
        ).pack()

        # Predicted digit
        self.result_label = tk.Label(
            right, text="-", font=("Segoe UI", -52, "bold"), bg=self.white, fg=self.muted
        )
        self.result_label.pack()

        # Confidence
        self.confidence_label = tk.Label(
            right,
            text="Confidence: -",
            font=("Segoe UI", -16, "bold"),
            bg=self.white,
            fg=self.muted,
        )
        self.confidence_label.pack(pady=2)

        ttk.Separator(right).pack(fill="x", pady=8)

        tk.Label(
            right,
            text="Digit Probabilities",
            font=("Segoe UI", -16, "bold"),
            bg=self.white,
            fg=self.navy,
        ).pack(pady=(0, 4))

        self.digit_labels = []
        self.progress_bars = []
        self.percentage_labels = []

        # Probability bars
        for digit in range(10):
            row = tk.Frame(right, bg=self.white)
            row.pack(fill="x", pady=1)

            digit_label = tk.Label(
                row, text=str(digit), font=("Segoe UI", -14), width=3, bg=self.white, fg=self.navy
            )
            digit_label.pack(side="left")

            progress = ttk.Progressbar(
                row, maximum=100, mode="determinate", style="Horizontal.TProgressbar"
            )
            progress.pack(side="left", fill="x", expand=True, padx=6)

            percentage = tk.Label(
                row,
                text="0.00%",
                font=("Segoe UI", -14),
                width=8,
                anchor="e",
                bg=self.white,
                fg=self.muted,
            )
            percentage.pack(side="right")

            self.digit_labels.append(digit_label)
            self.progress_bars.append(progress)
            self.percentage_labels.append(percentage)

        # History section
        history = tk.Frame(self.root, bg=self.white, padx=15, pady=4 if compact else 6)
        history.pack(fill="both", expand=True, padx=16, pady=(0, 5 if compact else 8))

        history_header = tk.Frame(history, bg=self.white)
        history_header.pack(fill="x", pady=(0, 5))

        self.history_title_label = tk.Label(
            history_header,
            text="Recognition History",
            font=("Segoe UI", -18, "bold"),
            bg=self.white,
            fg=self.navy,
        )
        self.history_title_label.pack(side="left")

        self.clear_history_button = tk.Button(
            history_header,
            text="Clear History",
            command=self.delete_history,
            bg=self.danger_bg,
            fg=self.white,
            activebackground=self.danger_active,
            activeforeground=self.white,
            disabledforeground=self.disabled_fg,
            font=("Segoe UI", -13),
            relief="flat",
            padx=10,
            pady=2,
            cursor="hand2",
        )
        self.clear_history_button.pack(side="right")

        # History table
        table_frame = tk.Frame(history, bg=self.white)
        table_frame.pack(fill="both", expand=True)

        columns = ("digit", "confidence", "timestamp")

        self.history_table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=2 if self.root.winfo_screenheight() < 850 else 4,
        )

        self.history_table.heading("digit", text="Predicted Digit")
        self.history_table.heading("confidence", text="Confidence")
        self.history_table.heading("timestamp", text="Recognition Time")

        self.history_table.column("digit", anchor="center", width=120)
        self.history_table.column("confidence", anchor="center", width=120)
        self.history_table.column("timestamp", anchor="center", width=220)

        self.history_table.tag_configure("odd", background=self.white)
        self.history_table.tag_configure("even", background="#F8FAFC")

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.history_table.yview)
        self.history_table.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.history_table.pack(side="left", fill="both", expand=True)

        self.empty_history_label = tk.Label(
            table_frame,
            text="No recognition records yet",
            font=("Segoe UI", -13),
            bg=self.white,
            fg="#94A3B8",
        )

    def bind_shortcuts(self):
        self.root.bind("<Return>", self._on_enter_key)
        self.root.bind("<Escape>", lambda _event: self.clear_canvas())
        self.root.bind("<Control-z>", lambda _event: self.undo_stroke())
        self.root.bind("<Control-Z>", lambda _event: self.undo_stroke())
        self.root.bind("<Control-o>", lambda _event: self.upload_image())
        self.root.bind("<Control-O>", lambda _event: self.upload_image())

    def _on_enter_key(self, event):
        if isinstance(event.widget, tk.Button):
            return
        self.recognize_digit()

    def _on_brush_change(self, value):
        self.brush_size = max(4, int(round(float(value))))
        self.brush_value_label.config(text=f"{self.brush_size}px")

    def _set_submit_state(self, state, text=None):
        if state == "disabled":
            self.submit.config(
                state="disabled",
                text=text or "Recognized",
                bg=self.disabled_bg,
                disabledforeground=self.disabled_fg,
                cursor="",
            )
        else:
            self.submit.config(
                state="normal",
                text=text or "Recognize Digit",
                bg=self.blue,
                fg=self.white,
                activebackground=self.blue_active,
                activeforeground=self.white,
                cursor="hand2",
            )

    def _update_undo_button(self):
        if self._undo_stack:
            self.undo_button.config(
                state="normal",
                bg=self.secondary_bg,
                fg=self.navy,
                cursor="hand2",
            )
        else:
            self.undo_button.config(
                state="disabled",
                bg="#F1F5F9",
                disabledforeground="#94A3B8",
                cursor="",
            )

    def _update_history_controls(self, count):
        title = f"Recognition History ({count})" if count else "Recognition History"
        self.history_title_label.config(text=title)
        if count:
            self.empty_history_label.place_forget()
            self.clear_history_button.config(
                state="normal",
                bg=self.danger_bg,
                fg=self.white,
                cursor="hand2",
            )
        else:
            self.empty_history_label.place(relx=0.49, rely=0.68, anchor="center")
            self.clear_history_button.config(
                state="disabled",
                bg=self.disabled_bg,
                disabledforeground=self.disabled_fg,
                cursor="",
            )

    def _confidence_color(self, confidence):
        if confidence >= 0.80:
            return "#15803D"
        if confidence >= 0.50:
            return "#D97706"
        return "#DC2626"

    # Start drawing
    def start_drawing(self, event):
        if self.uploaded_image is not None:
            self.clear_canvas()
        else:
            self.reset_prediction()

        snapshot = self.image.copy()
        self._current_stroke_items = []
        self._undo_stack.append((snapshot, self._current_stroke_items))
        if len(self._undo_stack) > MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._update_undo_button()

        self.last_x = event.x
        self.last_y = event.y

        radius = self.brush_size // 2
        coordinates = (event.x - radius, event.y - radius, event.x + radius, event.y + radius)

        item_id = self.canvas.create_oval(*coordinates, fill="white", outline="white")
        self._current_stroke_items.append(item_id)
        self.draw.ellipse(coordinates, fill=255)

    # Draw digit
    def draw_digit(self, event):
        # Undo or Escape can end a stroke while the mouse is still held down.
        if self._current_stroke_items is None:
            return
        if self.last_x is not None:
            item_id = self.canvas.create_line(
                self.last_x,
                self.last_y,
                event.x,
                event.y,
                fill="white",
                width=self.brush_size,
                capstyle=tk.ROUND,
            )
            self._current_stroke_items.append(item_id)

            self.draw.line(
                (self.last_x, self.last_y, event.x, event.y), fill=255, width=self.brush_size
            )

            radius = self.brush_size // 2
            self.draw.ellipse(
                (event.x - radius, event.y - radius, event.x + radius, event.y + radius), fill=255
            )

        self.last_x = event.x
        self.last_y = event.y

    # Stop drawing
    def stop_drawing(self, event):
        self.last_x = None
        self.last_y = None
        self._current_stroke_items = None

    # Undo last stroke
    def undo_stroke(self):
        if not self._undo_stack:
            return
        previous_image, item_ids = self._undo_stack.pop()
        for item_id in item_ids:
            self.canvas.delete(item_id)
        self.image = previous_image
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None
        self._current_stroke_items = None
        self._update_undo_button()
        self.reset_prediction()

    # Reset prediction
    def reset_prediction(self):
        self._set_submit_state("normal", "Recognize Digit")
        self.result_label.config(text="-", fg=self.muted)
        self.confidence_label.config(text="Confidence: -", fg=self.muted)

        for i in range(10):
            self.digit_labels[i].config(font=("Segoe UI", -14), fg=self.navy)
            self.progress_bars[i].configure(style="Horizontal.TProgressbar")
            self.progress_bars[i]["value"] = 0
            self.percentage_labels[i].config(
                text="0.00%", font=("Segoe UI", -14), fg=self.muted
            )

    # Clear canvas
    def clear_canvas(self):
        self.canvas.delete("all")

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.uploaded_image = None
        self.photo = None
        self.last_x = None
        self.last_y = None
        self._undo_stack = []
        self._current_stroke_items = None
        self._update_undo_button()
        self.input_hint_label.config(text="Draw a number from 0 to 9", fg=self.muted)

        self.reset_prediction()

    # Upload image
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All Files", "*.*")],
        )

        if not path:
            return

        try:
            original = open_digit(path)
            preview = ImageOps.contain(
                original, (self.canvas_size, self.canvas_size), Image.Resampling.LANCZOS
            )
            photo = ImageTk.PhotoImage(preview, master=self.root)
            self.clear_canvas()
            self.uploaded_image = original
            self.photo = photo

            self.canvas.create_image(self.canvas_size // 2, self.canvas_size // 2, image=self.photo)
            name = Path(path).name
            if len(name) > 22:
                name = name[:19] + "..."
            self.input_hint_label.config(
                text=f"Uploaded: {name} · Draw to replace", fg=self.blue
            )

        except Exception as error:
            messagebox.showerror("Upload Error", _format_backend_message(error))

    # Recognize digit
    def recognize_digit(self):
        if self.submit["state"] == "disabled" or self._current_stroke_items is not None:
            return

        if self.uploaded_image is not None:
            image = self.uploaded_image.copy()
        else:
            image = self.image.copy()

            if image.getbbox() is None:
                messagebox.showwarning("Input Error", "Please draw or upload a digit first.")
                return

        # Keep a successful input locked until the drawing or upload changes.
        self._set_submit_state("disabled", "Recognizing...")
        self.root.update_idletasks()
        try:
            result = self.recognize(image)

            digit = result["digit"]
            probabilities = result["probabilities"]
            confidence = probabilities[digit]

            self.result_label.config(text=str(digit), fg=self.blue)
            self.confidence_label.config(
                text=f"Confidence: {confidence * 100:.2f}%",
                fg=self._confidence_color(confidence),
            )

            for i in range(10):
                percentage = probabilities[i] * 100
                self.progress_bars[i]["value"] = percentage
                self.percentage_labels[i].config(text=f"{percentage:.2f}%")
                if i == digit:
                    self.digit_labels[i].config(font=("Segoe UI", -14, "bold"), fg=self.blue)
                    self.percentage_labels[i].config(font=("Segoe UI", -14, "bold"), fg=self.blue)
                    self.progress_bars[i].configure(style="Top.Horizontal.TProgressbar")
                else:
                    self.digit_labels[i].config(font=("Segoe UI", -14), fg=self.navy)
                    self.percentage_labels[i].config(font=("Segoe UI", -14), fg=self.muted)
                    self.progress_bars[i].configure(style="Horizontal.TProgressbar")

            self._set_submit_state("disabled", "Recognized")

            if result.get("warning"):
                messagebox.showwarning(
                    "History Warning", _format_backend_message(result["warning"])
                )
            else:
                self.refresh_history()

        except ValueError as error:
            self._set_submit_state("normal", "Recognize Digit")
            messagebox.showwarning("Input Error", _format_backend_message(error))

        except Exception as error:
            self._set_submit_state("normal", "Recognize Digit")
            messagebox.showerror("Recognition Error", _format_backend_message(error))

    # Display history
    def refresh_history(self):
        try:
            records = self.load_history()

            self.history_table.delete(*self.history_table.get_children())

            for index, record in enumerate(records):
                tag = "odd" if index % 2 == 0 else "even"
                self.history_table.insert(
                    "",
                    "end",
                    values=(
                        record["digit"],
                        f"{record['confidence'] * 100:.2f}%",
                        record["timestamp"],
                    ),
                    tags=(tag,),
                )

            self.history_table.yview_moveto(0)
            self._update_history_controls(len(records))

        except Exception as error:
            messagebox.showwarning("History Error", _format_backend_message(error))

    # Clear history
    def delete_history(self):
        confirm = messagebox.askyesno(
            "Clear History", "Are you sure you want to clear all history?"
        )

        if confirm:
            try:
                self.clear_history()
                self.refresh_history()

            except Exception as error:
                messagebox.showerror("History Error", _format_backend_message(error))


def run_app(recognize, load_history, clear_history):
    root = tk.Tk()
    DigitRecognitionGUI(root, recognize, load_history, clear_history)
    root.mainloop()
