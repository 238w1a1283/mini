import os
import sys

# Add the project root (mini/) to Python's search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from realtime.inference_engine import InferenceEngine
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# =========================================================
# COLOR THEME / FONTS
# =========================================================
BG_MAIN = "#EEF1F6"          # app background
BG_HEADER = "#1F3A93"        # header bar
BG_CARD = "#FFFFFF"          # cards / frames
BG_FOOTER = "#1F3A93"

FG_HEADER = "#FFFFFF"
FG_TEXT = "#22293B"
FG_MUTED = "#5B6472"
FG_WORD = "#1F5FCC"          # blue
FG_CONF = "#1F9D55"          # green
FG_STATUS_OK = "#1F9D55"
FG_STATUS_WAIT = "#8A8F98"

ACCENT = "#1F5FCC"
ACCENT_DARK = "#173F8A"
ACCENT_DANGER = "#C0392B"
ACCENT_DANGER_DARK = "#96281B"
BORDER = "#D7DCE5"

FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_SUBTITLE = ("Segoe UI", 10)
FONT_SECTION = ("Segoe UI", 12, "bold")
FONT_LABEL = ("Segoe UI", 11)
FONT_LABEL_BOLD = ("Segoe UI", 11, "bold")
FONT_VALUE_BIG = ("Segoe UI", 26, "bold")
FONT_STATUS = ("Segoe UI", 11, "bold")
FONT_BUTTON = ("Segoe UI", 10, "bold")
FONT_FOOTER = ("Segoe UI", 9)


class RoundedButton(tk.Canvas):
    """
    A simple rounded-corner button built on Canvas so we don't depend on
    any extra GUI toolkit (keeps this pure Tkinter/ttk as required).
    """

    def __init__(self, parent, text, command=None, bg=ACCENT, hover=ACCENT_DARK,
                 fg="#FFFFFF", width=150, height=40, radius=14, font=FONT_BUTTON,
                 state="normal"):
        super().__init__(parent, width=width, height=height,
                          bg=parent["bg"] if isinstance(parent, (tk.Frame, tk.Tk)) else BG_CARD,
                          highlightthickness=0, bd=0, cursor="hand2")
        self.command = command
        self.bg_color = bg
        self.hover_color = hover
        self.fg_color = fg
        self.text = text
        self.width = width
        self.height = height
        self.radius = radius
        self.font = font
        self.state = state

        self._draw(bg)

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _round_rect(self, x1, y1, x2, y2, r, **kwargs):
        points = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)

    def _draw(self, color):
        self.delete("all")
        self._round_rect(2, 2, self.width - 2, self.height - 2, self.radius,
                          fill=color, outline=color)
        self.create_text(self.width / 2, self.height / 2, text=self.text,
                          fill=self.fg_color, font=self.font)

    def _on_enter(self, _event):
        if self.state == "normal":
            self._draw(self.hover_color)

    def _on_leave(self, _event):
        if self.state == "normal":
            self._draw(self.bg_color)

    def _on_click(self, _event):
        if self.state == "normal" and self.command:
            self.command()

    def set_state(self, state):
        self.state = state
        self.itemconfig("all", fill=(self.bg_color if state == "normal" else "#B9C2D0"))


class EEGApp:
    def __init__(self, root):

        self.root = root
        self.root.title("Offline Imagined Speech Decoder")
        self.root.geometry("1280x900")
        self.root.minsize(1050, 750)
        self.root.configure(bg=BG_MAIN)

        # Load trained model (backend unchanged)
        self.engine = InferenceEngine()

        # Loaded EEG sample
        self.eeg_data = None
        self.file_path = None

        # ---- Root grid configuration -------------------------------
        # Row 0: header | Row 1: toolbar | Row 2: main content (expands)
        # Row 3: result | Row 4: footer
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_toolbar()
        self._build_main_content()
        self._build_result_section()
        self._build_footer()

    # =====================================================
    # HEADER
    # =====================================================
    def _build_header(self):
        header = tk.Frame(self.root, bg=BG_HEADER, height=70)
        header.grid(row=0, column=0, sticky="nsew")
        header.grid_propagate(False)
        header.grid_columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="Offline Imagined Speech Decoder",
            font=FONT_TITLE,
            bg=BG_HEADER,
            fg=FG_HEADER,
        ).grid(row=0, column=0, sticky="w", padx=30, pady=(12, 0))

        tk.Label(
            header,
            text="Augmented EEG Signal Decoding for Assistive Communication",
            font=FONT_SUBTITLE,
            bg=BG_HEADER,
            fg="#C9D6F5",
        ).grid(row=1, column=0, sticky="w", padx=30, pady=(0, 10))

    # =====================================================
    # TOOLBAR (buttons + progress bar)
    # =====================================================
    def _build_toolbar(self):
        toolbar = tk.Frame(self.root, bg=BG_CARD, bd=0,
                            highlightbackground=BORDER, highlightthickness=1)
        toolbar.grid(row=1, column=0, sticky="ew", padx=20, pady=(15, 10))
        toolbar.grid_columnconfigure(4, weight=1)  # spacer pushes progress bar to fill

        btn_bar = tk.Frame(toolbar, bg=BG_CARD)
        btn_bar.grid(row=0, column=0, columnspan=5, sticky="ew", padx=15, pady=12)

        self.load_btn = RoundedButton(
            btn_bar, "Load EEG File", command=self.load_file,
            bg=ACCENT, hover=ACCENT_DARK, width=160, height=42,
        )
        self.load_btn.grid(row=0, column=0, padx=(0, 10))

        self.predict_btn = RoundedButton(
            btn_bar, "Predict", command=self.predict_word,
            bg="#1F9D55", hover="#167A41", width=140, height=42,
        )
        self.predict_btn.grid(row=0, column=1, padx=10)

        self.clear_btn = RoundedButton(
            btn_bar, "Clear", command=self.clear_result,
            bg="#8A8F98", hover="#6E7480", width=140, height=42,
        )
        self.clear_btn.grid(row=0, column=2, padx=10)

        self.exit_btn = RoundedButton(
            btn_bar, "Exit", command=self.root.destroy,
            bg=ACCENT_DANGER, hover=ACCENT_DANGER_DARK, width=140, height=42,
        )
        self.exit_btn.grid(row=0, column=3, padx=10)

        # Progress bar row
        progress_row = tk.Frame(toolbar, bg=BG_CARD)
        progress_row.grid(row=1, column=0, columnspan=5, sticky="ew", padx=15, pady=(0, 15))
        progress_row.grid_columnconfigure(1, weight=1)

        tk.Label(progress_row, text="Progress:", font=FONT_LABEL_BOLD,
                 bg=BG_CARD, fg=FG_TEXT).grid(row=0, column=0, sticky="w", padx=(0, 10))

        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#E4E8F0",
            background=ACCENT,
            thickness=16,
            bordercolor="#E4E8F0",
            lightcolor=ACCENT,
            darkcolor=ACCENT,
        )

        self.progress = ttk.Progressbar(
            progress_row,
            orient="horizontal",
            mode="determinate",
            style="Custom.Horizontal.TProgressbar",
        )
        self.progress.grid(row=0, column=1, sticky="ew")

    # =====================================================
    # MAIN CONTENT: EEG graph (left) + EEG info (right)
    # =====================================================
    def _build_main_content(self):
        content = tk.Frame(self.root, bg=BG_MAIN)
        content.grid(row=2, column=0, sticky="nsew", padx=20, pady=5)

        # Two columns: graph gets more space, info panel is fixed-ish width
        content.grid_columnconfigure(0, weight=3)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(0, weight=1)

        # ---------------- Graph card ----------------
        graph_card = tk.Frame(content, bg=BG_CARD, highlightbackground=BORDER,
                               highlightthickness=1)
        graph_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        graph_card.grid_rowconfigure(1, weight=1)
        graph_card.grid_columnconfigure(0, weight=1)

        tk.Label(
            graph_card, text="EEG Waveform", font=FONT_SECTION,
            bg=BG_CARD, fg=FG_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=15, pady=(12, 5))

        graph_body = tk.Frame(graph_card, bg=BG_CARD)
        graph_body.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        graph_body.grid_rowconfigure(0, weight=1)
        graph_body.grid_columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(6, 3.2), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("EEG Signal", fontsize=10)
        self.ax.set_xlabel("Samples", fontsize=9)
        self.ax.set_ylabel("Amplitude", fontsize=9)
        self.figure.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_body)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # ---------------- Info card ----------------
        info_card = tk.Frame(content, bg=BG_CARD, highlightbackground=BORDER,
                              highlightthickness=1)
        info_card.grid(row=0, column=1, sticky="nsew")
        info_card.grid_columnconfigure(0, weight=1)

        tk.Label(
            info_card, text="EEG Information", font=FONT_SECTION,
            bg=BG_CARD, fg=FG_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=15, pady=(12, 10))

        info_body = tk.Frame(info_card, bg=BG_CARD)
        info_body.grid(row=1, column=0, sticky="new", padx=15, pady=(0, 15))
        info_body.grid_columnconfigure(1, weight=1)

        self.info_fields = {}
        field_names = ["File Name", "Channels", "Sampling Rate", "Total Samples"]
        for i, name in enumerate(field_names):
            tk.Label(
                info_body, text=f"{name}:", font=FONT_LABEL_BOLD,
                bg=BG_CARD, fg=FG_MUTED, anchor="w",
            ).grid(row=i, column=0, sticky="w", pady=6)

            value_lbl = tk.Label(
                info_body, text="--", font=FONT_LABEL,
                bg=BG_CARD, fg=FG_TEXT, anchor="w", wraplength=180, justify="left",
            )
            value_lbl.grid(row=i, column=1, sticky="w", padx=(10, 0), pady=6)
            self.info_fields[name] = value_lbl

    # =====================================================
    # PREDICTION RESULT (always visible)
    # =====================================================
    def _build_result_section(self):
        result_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER,
                                highlightthickness=1)
        result_card.grid(row=3, column=0, sticky="ew", padx=20, pady=10)

        result_card.grid_columnconfigure(0, weight=1)
        result_card.grid_columnconfigure(1, weight=1)
        result_card.grid_columnconfigure(2, weight=1)

        tk.Label(
            result_card, text="Prediction Result", font=FONT_SECTION,
            bg=BG_CARD, fg=FG_TEXT,
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=20, pady=(12, 10))

        # --- Predicted Word block ---
        word_block = tk.Frame(result_card, bg=BG_CARD)
        word_block.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
        tk.Label(word_block, text="Predicted Word", font=FONT_LABEL_BOLD,
                 bg=BG_CARD, fg=FG_MUTED).grid(row=0, column=0, sticky="w")
        self.word_label = tk.Label(
            word_block, text="------", font=FONT_VALUE_BIG,
            bg=BG_CARD, fg=FG_WORD,
        )
        self.word_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

        # --- Confidence block ---
        conf_block = tk.Frame(result_card, bg=BG_CARD)
        conf_block.grid(row=1, column=1, sticky="nsew", padx=20, pady=(0, 15))
        tk.Label(conf_block, text="Confidence", font=FONT_LABEL_BOLD,
                 bg=BG_CARD, fg=FG_MUTED).grid(row=0, column=0, sticky="w")
        self.conf_label = tk.Label(
            conf_block, text="0%", font=FONT_VALUE_BIG,
            bg=BG_CARD, fg=FG_CONF,
        )
        self.conf_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

        # --- Status block ---
        status_block = tk.Frame(result_card, bg=BG_CARD)
        status_block.grid(row=1, column=2, sticky="nsew", padx=20, pady=(0, 15))
        tk.Label(status_block, text="Status", font=FONT_LABEL_BOLD,
                 bg=BG_CARD, fg=FG_MUTED).grid(row=0, column=0, sticky="w")
        self.status_label = tk.Label(
            status_block, text="Waiting for prediction", font=FONT_STATUS,
            bg=BG_CARD, fg=FG_STATUS_WAIT, wraplength=260, justify="left",
        )
        self.status_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

    # =====================================================
    # FOOTER
    # =====================================================
    def _build_footer(self):
        footer = tk.Frame(self.root, bg=BG_FOOTER, height=32)
        footer.grid(row=4, column=0, sticky="ew")
        footer.grid_propagate(False)
        footer.grid_columnconfigure(0, weight=1)

        self.footer_label = tk.Label(
            footer, text="Model Loaded Successfully", font=FONT_FOOTER,
            bg=BG_FOOTER, fg="#C9D6F5",
        )
        self.footer_label.grid(row=0, column=0, sticky="w", padx=20)

    # =====================================================
    # BACKEND-CONNECTED METHODS (logic unchanged)
    # =====================================================

    def load_file(self):

        file_path = filedialog.askopenfilename(
            title="Select EEG File",
            filetypes=[
                ("CNT EEG Files", "*.cnt"),
            ]
        )

        if not file_path:
            return

        self.file_path = file_path

        from realtime.eeg_loader import load_eeg
        import os

        # Load EEG data
        self.eeg_data = load_eeg(file_path)

        # EEG Information
        channels = self.eeg_data.shape[0]
        samples = self.eeg_data.shape[1]
        sampling_rate = 1000

        filename = os.path.basename(file_path)

        self.info_fields["File Name"].config(text=filename)
        self.info_fields["Channels"].config(text=str(channels))
        self.info_fields["Sampling Rate"].config(text=f"{sampling_rate} Hz")
        self.info_fields["Total Samples"].config(text=str(samples))

        # Plot EEG waveform
        self.ax.clear()

        self.ax.plot(
            self.eeg_data[0][:2500],
            linewidth=0.8,
            color=ACCENT,
        )

        self.ax.set_title("EEG Waveform (Channel FP1)", fontsize=10)
        self.ax.set_xlabel("Samples", fontsize=9)
        self.ax.set_ylabel("Amplitude", fontsize=9)
        self.figure.tight_layout()

        self.canvas.draw()

        self.status_label.config(
            text="EEG file loaded. Ready to predict.",
            fg=FG_STATUS_WAIT,
        )

        messagebox.showinfo(
            "Success",
            "EEG file loaded successfully!"
        )

    def predict_word(self):

        if self.file_path is None:
            messagebox.showwarning(
                "Warning",
                "Please load a CNT file first."
            )
            return

        try:
            # Reset progress bar
            self.progress["value"] = 0
            self.root.update_idletasks()

            self.progress["value"] = 20
            self.root.update_idletasks()

            print("Calling inference engine...")

            # Predict
            word, confidence = self.engine.predict_file(self.file_path)

            print("Prediction returned:", word, confidence)

            # Complete progress
            self.progress["value"] = 100
            self.root.update_idletasks()

            # Display result (always-visible labels)
            self.word_label.config(text=word.upper())
            self.conf_label.config(text=f"{confidence * 100:.2f}%")
            self.status_label.config(
                text="Prediction Completed Successfully",
                fg=FG_STATUS_OK,
            )
            self.root.update()

            print("GUI Updated Successfully")

        except Exception as e:
            print("Prediction Error:", e)
            self.status_label.config(
                text="Prediction Failed",
                fg=ACCENT_DANGER,
            )
            messagebox.showerror(
                "Prediction Error",
                str(e)
            )

    def clear_result(self):

        self.file_path = None
        self.eeg_data = None

        self.word_label.config(text="------")
        self.conf_label.config(text="0%")
        self.status_label.config(text="Waiting for prediction", fg=FG_STATUS_WAIT)

        self.progress["value"] = 0

        for name in self.info_fields:
            self.info_fields[name].config(text="--")

        self.ax.clear()
        self.ax.set_title("EEG Signal", fontsize=10)
        self.ax.set_xlabel("Samples", fontsize=9)
        self.ax.set_ylabel("Amplitude", fontsize=9)
        self.figure.tight_layout()

        self.canvas.draw()

        print("Application Reset Successfully")


if __name__ == "__main__":

    root = tk.Tk()

    app = EEGApp(root)

    root.mainloop()