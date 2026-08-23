import os
import sys
import time
from tkinter import messagebox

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
FG_STATUS_ERR = "#C0392B"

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
FONT_VALUE_MED = ("Segoe UI", 16, "bold")
FONT_STATUS = ("Segoe UI", 11, "bold")
FONT_BUTTON = ("Segoe UI", 10, "bold")
FONT_FOOTER = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 10)


# =========================================================
# REUSABLE WIDGETS
# =========================================================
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
        self._draw(self.bg_color if state == "normal" else "#B9C2D0")


class ScrollableFrame(tk.Frame):
    """
    A vertically-scrollable container. Put content in `.body` and it will
    scroll if it exceeds the available height, instead of being clipped.
    Mouse wheel scrolling is wired up so it actually works (not a fake bar).
    """

    def __init__(self, parent, bg=BG_MAIN):
        super().__init__(parent, bg=bg)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vbar.grid(row=0, column=1, sticky="ns")

        self.body = tk.Frame(self.canvas, bg=bg)
        self.body_id = self.canvas.create_window((0, 0), window=self.body, anchor="nw")

        self.body.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_body_configure(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.body_id, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


def make_card(parent, title):
    """Standard white card with a section header, returns (card, body_frame)."""
    card = tk.Frame(parent, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    tk.Label(card, text=title, font=FONT_SECTION, bg=BG_CARD, fg=FG_TEXT).grid(
        row=0, column=0, sticky="w", padx=15, pady=(12, 5)
    )
    body = tk.Frame(card, bg=BG_CARD)
    body.grid(row=1, column=0, sticky="nsew", padx=15, pady=(0, 15))
    card.grid_columnconfigure(0, weight=1)
    return card, body


def kv_grid(parent, pairs, value_font=FONT_LABEL, cols=1):
    """
    Render a compact key/value grid instead of many separate large labels.
    pairs: list of (label, value_text) tuples.
    Returns dict label -> value Label widget, for later .config(text=...) updates.
    """
    labels = {}
    per_col_rows = (len(pairs) + cols - 1) // cols
    for i, (name, value) in enumerate(pairs):
        col_block = i // per_col_rows
        row = i % per_col_rows
        base_col = col_block * 2
        tk.Label(parent, text=f"{name}:", font=FONT_LABEL_BOLD, bg=BG_CARD,
                  fg=FG_MUTED, anchor="w").grid(row=row, column=base_col, sticky="w", pady=4, padx=(0, 8))
        val_lbl = tk.Label(parent, text=value, font=value_font, bg=BG_CARD,
                            fg=FG_TEXT, anchor="w", wraplength=260, justify="left")
        val_lbl.grid(row=row, column=base_col + 1, sticky="w", pady=4, padx=(0, 20))
        labels[name] = val_lbl
    return labels


# =========================================================
# MAIN APPLICATION
# =========================================================
class EEGApp:
    def __init__(self, root):

        self.root = root
        self.root.title("Offline Imagined Speech Decoder")
        self.root.geometry("1320x900")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG_MAIN)

        # Load trained model (backend unchanged)
        self.engine = InferenceEngine()

        # Loaded EEG sample
        self.eeg_data = None
        self.file_path = None

        # History / logs kept in memory so nothing is lost between predictions
        self.prediction_history = []   # list of dicts
        self.log_entries = []          # list of (timestamp, message)

        # ---- Root grid configuration -------------------------------
        # Row 0: header | Row 1: status strip | Row 2: toolbar
        # Row 3: notebook (expands) | Row 4: footer
        self.root.grid_rowconfigure(3, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_status_strip()
        self._build_toolbar()
        self._build_notebook()
        self._build_footer()

        self._log("Application started. Model loaded successfully.")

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
    # LEVEL-1 STATUS STRIP (always visible: system/model/input status)
    # =====================================================
    def _build_status_strip(self):
        strip = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        strip.grid(row=1, column=0, sticky="ew", padx=20, pady=(15, 0))
        for c in range(3):
            strip.grid_columnconfigure(c, weight=1)

        def status_block(col, title, initial, fg=FG_STATUS_OK):
            block = tk.Frame(strip, bg=BG_CARD)
            block.grid(row=0, column=col, sticky="w", padx=20, pady=10)
            tk.Label(block, text=title, font=FONT_LABEL_BOLD, bg=BG_CARD,
                      fg=FG_MUTED).grid(row=0, column=0, sticky="w")
            lbl = tk.Label(block, text=initial, font=FONT_STATUS, bg=BG_CARD, fg=fg)
            lbl.grid(row=1, column=0, sticky="w")
            return lbl

        self.system_status_lbl = status_block(0, "System Status", "Ready")
        self.model_status_lbl = status_block(1, "Model Status", "Loaded")
        self.input_status_lbl = status_block(2, "EEG Input Status", "No file loaded", fg=FG_STATUS_WAIT)

    # =====================================================
    # TOOLBAR (buttons + progress bar)
    # =====================================================
    def _build_toolbar(self):
        toolbar = tk.Frame(self.root, bg=BG_CARD, bd=0,
                            highlightbackground=BORDER, highlightthickness=1)
        toolbar.grid(row=2, column=0, sticky="ew", padx=20, pady=(10, 10))
        toolbar.grid_columnconfigure(4, weight=1)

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
        style.configure("Treeview", font=FONT_LABEL, rowheight=26)
        style.configure("Treeview.Heading", font=FONT_LABEL_BOLD)

        self.progress = ttk.Progressbar(
            progress_row,
            orient="horizontal",
            mode="determinate",
            style="Custom.Horizontal.TProgressbar",
        )
        self.progress.grid(row=0, column=1, sticky="ew")

    # =====================================================
    # NOTEBOOK (5 tabs)
    # =====================================================
    def _build_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.grid(row=3, column=0, sticky="nsew", padx=20, pady=(0, 10))

        tab1 = tk.Frame(self.notebook, bg=BG_MAIN)
        tab2 = tk.Frame(self.notebook, bg=BG_MAIN)
        tab3 = tk.Frame(self.notebook, bg=BG_MAIN)
        tab4 = tk.Frame(self.notebook, bg=BG_MAIN)
        tab5 = tk.Frame(self.notebook, bg=BG_MAIN)

        self.notebook.add(tab1, text="  Live / Prediction  ")
        self.notebook.add(tab2, text="  EEG Signal  ")
        self.notebook.add(tab3, text="  Model / Inference  ")
        self.notebook.add(tab4, text="  Performance / Analytics  ")
        self.notebook.add(tab5, text="  Details / Logs  ")

        self._build_tab_live(tab1)
        self._build_tab_signal(tab2)
        self._build_tab_model(tab3)
        self._build_tab_performance(tab4)
        self._build_tab_logs(tab5)

    # ---------------------------------------------------
    # TAB 1: LIVE / PREDICTION
    # ---------------------------------------------------
    def _build_tab_live(self, parent):
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=1)
        parent.grid_columnconfigure(0, weight=1)

        # --- Result card: FINAL PREDICTION is the headline, decision
        # summary underneath keeps majority candidate / vote confidence /
        # model confidence / threshold / status clearly distinct (rule #4).
        result_card, body = make_card(parent, "Final Prediction")
        result_card.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 10))
        body.grid_columnconfigure(0, weight=1)

        self.word_label = tk.Label(body, text="------", font=("Segoe UI", 40, "bold"),
                                     bg=BG_CARD, fg=FG_WORD)
        self.word_label.grid(row=0, column=0, sticky="w", pady=(0, 10))

        self.status_label = tk.Label(body, text="Waiting for prediction", font=FONT_STATUS,
                                       bg=BG_CARD, fg=FG_STATUS_WAIT, anchor="w")
        self.status_label.grid(row=1, column=0, sticky="w", pady=(0, 12))

        summary = tk.Frame(body, bg=BG_CARD)
        summary.grid(row=2, column=0, sticky="ew")
        summary_pairs = [
            ("Majority Candidate", "--"), ("Vote Confidence", "--"),
            ("Average Model Confidence", "--"), ("Required Threshold", "--"),
            ("Confidence Check", "--"), ("Decision", "--"),
        ]
        self.decision_fields = kv_grid(summary, summary_pairs, value_font=FONT_LABEL_BOLD, cols=2)
        # backward-compat alias used elsewhere in this file
        self.conf_label = self.decision_fields["Average Model Confidence"]

        # --- Prediction history (Treeview, scrolls, nothing overwritten) ---
        hist_card, hist_body = make_card(parent, "Prediction History")
        hist_card.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        hist_card.grid_rowconfigure(1, weight=1)
        hist_body.grid_rowconfigure(0, weight=1)
        hist_body.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)

        columns = ("time", "word", "top_candidate", "model_conf", "vote_conf", "status")
        self.history_tree = ttk.Treeview(hist_body, columns=columns, show="headings", height=8)
        headings = {
            "time": "Time", "word": "Predicted Word", "top_candidate": "Top Candidate",
            "model_conf": "Model Conf.", "vote_conf": "Vote Conf.", "status": "Status",
        }
        widths = {"time": 90, "word": 140, "top_candidate": 140, "model_conf": 100,
                  "vote_conf": 100, "status": 160}
        for col in columns:
            self.history_tree.heading(col, text=headings[col])
            self.history_tree.column(col, width=widths[col], anchor="w")

        hist_vbar = ttk.Scrollbar(hist_body, orient="vertical", command=self.history_tree.yview)
        hist_hbar = ttk.Scrollbar(hist_body, orient="horizontal", command=self.history_tree.xview)
        self.history_tree.configure(yscrollcommand=hist_vbar.set, xscrollcommand=hist_hbar.set)

        self.history_tree.grid(row=0, column=0, sticky="nsew")
        hist_vbar.grid(row=0, column=1, sticky="ns")
        hist_hbar.grid(row=1, column=0, sticky="ew")

    # ---------------------------------------------------
    # TAB 2: EEG SIGNAL
    # ---------------------------------------------------
    def _build_tab_signal(self, parent):
        parent.grid_columnconfigure(0, weight=3)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        # Graph card
        graph_card, graph_body = make_card(parent, "EEG Waveform")
        graph_card.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        graph_card.grid_rowconfigure(1, weight=1)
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

        # Info + stats card (scrollable so it can grow with more fields)
        info_scroll = ScrollableFrame(parent)
        info_scroll.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)

        info_card, info_body = make_card(info_scroll.body, "EEG Information")
        info_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.info_fields = kv_grid(info_body, [
            ("File Name", "--"), ("Channels", "--"),
            ("Sampling Rate", "--"), ("Total Samples", "--"),
            ("Duration (s)", "--"),
        ])

        stats_card, stats_body = make_card(info_scroll.body, "Signal Statistics (Ch. FP1)")
        stats_card.grid(row=1, column=0, sticky="ew")
        self.signal_stats_fields = kv_grid(stats_body, [
            ("Min", "--"), ("Max", "--"), ("Mean", "--"), ("Std Dev", "--"),
        ])

    # ---------------------------------------------------
    # TAB 3: MODEL / INFERENCE
    # ---------------------------------------------------
    def _build_tab_model(self, parent):
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)

        # Merged into a single compact card (was two separate cards) to
        # free up vertical space so the vote table below can show all
        # classes at once without scrolling.
        model_card, model_body = make_card(parent, "Input / Window / Model Information")
        model_card.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 10))
        self.model_info_fields = kv_grid(model_body, [
            ("Input Shape", "--"), ("Window Shape", "--"),
            ("Window Size", "--"), ("Total Windows", "--"),
            ("Predictions Generated", "--"),
            ("Inference Time (ms)", "--"), ("Confidence Threshold", "--"),
            ("Monte Carlo", "--"), ("Decision Rule", "--"),
        ], cols=2)

        # Renamed: this table shows vote counts / vote percentage / average
        # per-class confidence - NOT a full softmax probability distribution
        # (the model only returns top-1 confidence per window; see Details/Logs
        # for why). "Class Probabilities" would be a misleading label.
        prob_card, prob_body = make_card(parent, "Majority Vote Distribution")
        prob_card.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        prob_card.grid_rowconfigure(1, weight=1)
        prob_body.grid_rowconfigure(0, weight=1)
        prob_body.grid_columnconfigure(0, weight=1)

        columns = ("class", "votes", "vote_pct", "avg_conf")
        # height=6 so all current classes (iy/uw/piy/tiy/pat/pot) are visible
        # without scrolling; _refresh_prob_tree bumps this if more appear.
        self.prob_tree = ttk.Treeview(prob_body, columns=columns, show="headings", height=6)
        self.prob_tree.heading("class", text="Class / Word")
        self.prob_tree.heading("votes", text="Votes")
        self.prob_tree.heading("vote_pct", text="Vote %")
        self.prob_tree.heading("avg_conf", text="Avg. Confidence")
        self.prob_tree.column("class", width=160, anchor="w")
        self.prob_tree.column("votes", width=100, anchor="w")
        self.prob_tree.column("vote_pct", width=100, anchor="w")
        self.prob_tree.column("avg_conf", width=140, anchor="w")

        prob_vbar = ttk.Scrollbar(prob_body, orient="vertical", command=self.prob_tree.yview)
        self.prob_tree.configure(yscrollcommand=prob_vbar.set)
        self.prob_tree.grid(row=0, column=0, sticky="nsew")
        prob_vbar.grid(row=0, column=1, sticky="ns")

    # ---------------------------------------------------
    # TAB 4: PERFORMANCE / ANALYTICS
    # ---------------------------------------------------
    def _build_tab_performance(self, parent):
        parent.grid_columnconfigure(0, weight=1)

        scroll = ScrollableFrame(parent)
        scroll.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        parent.grid_rowconfigure(0, weight=1)
        scroll.body.grid_columnconfigure(0, weight=1)
        scroll.body.grid_columnconfigure(1, weight=1)

        metrics_card, metrics_body = make_card(scroll.body, "Model Performance Metrics")
        metrics_card.grid(row=0, column=0, sticky="new", padx=(0, 5), pady=(0, 10))
        self.performance_fields = kv_grid(metrics_body, [
            ("Training Accuracy", "N/A — not available from current inference session"),
            ("Validation Accuracy", "N/A — not available from current inference session"),
            ("Test Accuracy", "N/A — not available from current inference session"),
            ("Avg. Inference Time (ms)", "--"), ("Current Inference Time (ms)", "--"),
            ("Predictions This Session", "0"), ("Accepted / Rejected", "0 / 0"),
        ], cols=1)

        # This card uses the space that used to sit empty next to the
        # metrics card, and shows the LATEST run's real vote distribution
        # (same source data as the Model/Inference tab) so it's visible
        # here too without having to switch tabs.
        latest_card, latest_body = make_card(scroll.body, "Latest Run — Vote Distribution")
        latest_card.grid(row=0, column=1, sticky="new", padx=(5, 0), pady=(0, 10))
        latest_body.grid_columnconfigure(0, weight=1)
        columns = ("class", "votes", "vote_pct", "avg_conf")
        self.latest_run_tree = ttk.Treeview(latest_body, columns=columns, show="headings", height=6)
        self.latest_run_tree.heading("class", text="Class")
        self.latest_run_tree.heading("votes", text="Votes")
        self.latest_run_tree.heading("vote_pct", text="Vote %")
        self.latest_run_tree.heading("avg_conf", text="Avg. Conf.")
        for col, w in (("class", 90), ("votes", 70), ("vote_pct", 80), ("avg_conf", 90)):
            self.latest_run_tree.column(col, width=w, anchor="w")
        self.latest_run_tree.grid(row=0, column=0, sticky="ew")

        # Session-level aggregate: for every class that has appeared in ANY
        # run's real vote_counts/class_avg_confidence this session, how many
        # runs it appeared in and its vote-weighted average confidence.
        # (Previously this table tallied by final_word, which is almost
        # always "uncertain" on rejection - not a real class-wise result.)
        classwise_card, classwise_body = make_card(scroll.body, "Class-wise Results (Session Aggregate)")
        classwise_card.grid(row=1, column=0, columnspan=2, sticky="ew")
        classwise_body.grid_columnconfigure(0, weight=1)
        columns = ("class", "count", "avg_conf")
        self.classwise_tree = ttk.Treeview(classwise_body, columns=columns, show="headings", height=6)
        self.classwise_tree.heading("class", text="Word / Class")
        self.classwise_tree.heading("count", text="Runs Appeared In")
        self.classwise_tree.heading("avg_conf", text="Weighted Avg. Confidence")
        for col in columns:
            self.classwise_tree.column(col, width=200, anchor="w")
        self.classwise_tree.grid(row=0, column=0, sticky="ew")

    # ---------------------------------------------------
    # TAB 5: DETAILS / LOGS
    # ---------------------------------------------------
    def _build_tab_logs(self, parent):
        parent.grid_rowconfigure(0, weight=1)
        parent.grid_columnconfigure(0, weight=1)

        log_card, log_body = make_card(parent, "Processing Log")
        log_card.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        log_card.grid_rowconfigure(1, weight=1)
        log_body.grid_rowconfigure(0, weight=1)
        log_body.grid_columnconfigure(0, weight=1)

        text_frame = tk.Frame(log_body, bg=BG_CARD)
        text_frame.grid(row=0, column=0, sticky="nsew")
        text_frame.grid_rowconfigure(0, weight=1)
        text_frame.grid_columnconfigure(0, weight=1)

        self.log_text = tk.Text(text_frame, font=FONT_MONO, bg="#0F1420", fg="#D7E0F5",
                                  wrap="word", state="disabled", relief="flat")
        log_vbar = ttk.Scrollbar(text_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_vbar.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_vbar.grid(row=0, column=1, sticky="ns")

        self.log_text.tag_config("error", foreground="#FF6B6B")
        self.log_text.tag_config("warn", foreground="#F5C451")
        self.log_text.tag_config("info", foreground="#8FD3FF")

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
    # LOGGING HELPER
    # =====================================================
    def _log(self, message, level="info"):
        timestamp = time.strftime("%H:%M:%S")
        self.log_entries.append((timestamp, message))
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"[{timestamp}] {message}\n", level)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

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

        try:
            # Load EEG data
            self.eeg_data = load_eeg(file_path)
        except Exception as e:
            self._log(f"Failed to load EEG file: {e}", level="error")
            self.input_status_lbl.config(text="Load failed", fg=FG_STATUS_ERR)
            messagebox.showerror("Load Error", str(e))
            return

        # EEG Information
        channels = self.eeg_data.shape[0]
        samples = self.eeg_data.shape[1]
        sampling_rate = 1000

        filename = os.path.basename(file_path)

        self.info_fields["File Name"].config(text=filename)
        self.info_fields["Channels"].config(text=str(channels))
        self.info_fields["Sampling Rate"].config(text=f"{sampling_rate} Hz")
        self.info_fields["Total Samples"].config(text=str(samples))
        self.info_fields["Duration (s)"].config(text=f"{samples / sampling_rate:.2f}")

        # Signal statistics (Level-2 info that was previously not shown at all)
        channel0 = self.eeg_data[0]
        self.signal_stats_fields["Min"].config(text=f"{channel0.min():.4f}")
        self.signal_stats_fields["Max"].config(text=f"{channel0.max():.4f}")
        self.signal_stats_fields["Mean"].config(text=f"{channel0.mean():.4f}")
        self.signal_stats_fields["Std Dev"].config(text=f"{channel0.std():.4f}")

        # Plot EEG waveform
        self.ax.clear()
        self.ax.plot(self.eeg_data[0][:2500], linewidth=0.8, color=ACCENT)
        self.ax.set_title("EEG Waveform (Channel FP1)", fontsize=10)
        self.ax.set_xlabel("Samples", fontsize=9)
        self.ax.set_ylabel("Amplitude", fontsize=9)
        self.figure.tight_layout()
        self.canvas.draw()

        self.status_label.config(text="EEG file loaded. Ready to predict.", fg=FG_STATUS_WAIT)
        self.input_status_lbl.config(text=f"Loaded: {filename}", fg=FG_STATUS_OK)
        self.system_status_lbl.config(text="Ready to predict", fg=FG_STATUS_OK)

        self._log(f"EEG file loaded: {filename} ({channels} channels, {samples} samples).")

        messagebox.showinfo("Success", "EEG file loaded successfully!")

    def predict_word(self):

        if self.file_path is None:
            messagebox.showwarning("Warning", "Please load a CNT file first.")
            return

        try:
            # -----------------------------------------
            # Reset progress bar
            # -----------------------------------------
            self.progress["value"] = 0
            self.root.update_idletasks()

            self.progress["value"] = 20
            self.root.update_idletasks()

            self._log("Calling inference engine...")
            self.system_status_lbl.config(text="Running inference...", fg=ACCENT)

            t_start = time.time()

            # -----------------------------------------
            # Prediction (backend call unchanged)
            # -----------------------------------------
            result = self.engine.predict_eeg(self.eeg_data)

            inference_ms = (time.time() - t_start) * 1000
            self._log(f"Prediction result: {result}")

            # -----------------------------------------
            # Extract required fields (unchanged contract)
            # -----------------------------------------
            final_word = result["final_word"]
            top_candidate = result["top_candidate"]
            vote_confidence = result["vote_confidence"]
            model_confidence = result["model_confidence"]
            threshold = result["threshold"]
            status = result["status"]

            # -----------------------------------------
            # Optional / extended fields: shown IF the engine provides
            # them, without breaking anything if it doesn't.
            # -----------------------------------------
            # As of the last audit, InferenceEngine.predict_eeg() returns only:
            # final_word, top_candidate, vote_confidence, model_confidence,
            # threshold, status. The fields below are NOT currently in that
            # dict. We use .get() so if the engine is later updated to return
            # them, they populate automatically with zero code changes here.
            vote_counts = result.get("vote_counts")          # dict {word: count} or None
            class_avg_confidence = result.get("class_avg_confidence")  # dict {word: avg_conf} or None
            class_probabilities = result.get("class_probabilities")  # dict or None (true softmax, if ever added)
            input_shape = result.get("input_shape", str(getattr(self.eeg_data, "shape", "Not returned by engine")))
            window_shape = result.get("window_shape", "Not returned by engine")
            window_size = result.get("window_size", "Not returned by engine")
            total_windows = result.get("total_windows", "Not returned by engine")
            num_predictions = result.get("num_predictions", "Not returned by engine")
            monte_carlo_passes = result.get("mc_passes", "Not used")
            decision_rule = result.get("decision_rule", "Majority Vote + Confidence Threshold")
            train_acc = result.get("train_accuracy", "N/A — not available from current inference session")
            val_acc = result.get("val_accuracy", "N/A — not available from current inference session")
            test_acc = result.get("test_accuracy", "N/A — not available from current inference session")

            # -----------------------------------------
            # Complete progress
            # -----------------------------------------
            self.progress["value"] = 100
            self.root.update_idletasks()

            # -----------------------------------------
            # TAB 1: headline result
            # -----------------------------------------
            # FINAL PREDICTION is the headline. This is the post-decision-rule
            # result and is NEVER the same field as "majority candidate" (rule #4).
            self.word_label.config(text=final_word.upper())

            check_passed = model_confidence >= threshold
            accepted = status == "accepted"
            self.status_label.config(
                text=("Prediction Accepted" if accepted else "Prediction Rejected — Low Confidence"),
                fg=(FG_STATUS_OK if accepted else ACCENT_DANGER),
            )

            self.decision_fields["Majority Candidate"].config(text=top_candidate.upper())
            self.decision_fields["Vote Confidence"].config(text=f"{vote_confidence * 100:.2f}%")
            self.decision_fields["Average Model Confidence"].config(text=f"{model_confidence * 100:.2f}%")
            self.decision_fields["Required Threshold"].config(text=f"{threshold * 100:.2f}%")
            self.decision_fields["Confidence Check"].config(
                text="PASSED" if check_passed else "FAILED",
                fg=(FG_STATUS_OK if check_passed else ACCENT_DANGER),
            )
            self.decision_fields["Decision"].config(
                text=status.upper(),
                fg=(FG_STATUS_OK if accepted else ACCENT_DANGER),
            )

            self.system_status_lbl.config(text="Ready", fg=FG_STATUS_OK)

            # History row (nothing is overwritten, each prediction is kept)
            timestamp = time.strftime("%H:%M:%S")
            self.history_tree.insert("", 0, values=(
                timestamp, final_word.upper(), top_candidate.upper(),
                f"{model_confidence * 100:.2f}%", f"{vote_confidence * 100:.2f}%",
                status.capitalize(),
            ))
            self.prediction_history.append({
                "time": timestamp, "word": final_word, "top_candidate": top_candidate,
                "model_confidence": model_confidence, "vote_confidence": vote_confidence,
                "status": status, "vote_counts": vote_counts, "class_avg_confidence": class_avg_confidence,
            })

            # -----------------------------------------
            # TAB 3: model / inference detail
            # -----------------------------------------
            self.model_info_fields["Input Shape"].config(text=str(input_shape))
            self.model_info_fields["Window Shape"].config(text=str(window_shape))
            self.model_info_fields["Window Size"].config(text=str(window_size))
            self.model_info_fields["Total Windows"].config(text=str(total_windows))
            self.model_info_fields["Predictions Generated"].config(text=str(num_predictions))
            self.model_info_fields["Inference Time (ms)"].config(text=f"{inference_ms:.2f}")
            self.model_info_fields["Confidence Threshold"].config(text=f"{threshold * 100:.2f}%")
            self.model_info_fields["Monte Carlo"].config(text=str(monte_carlo_passes))
            self.model_info_fields["Decision Rule"].config(text=str(decision_rule))

            # IMPORTANT: model class probabilities and vote-count distribution
            # are two different things (rule #10). We show whichever the
            # engine actually returns, correctly labeled, and never relabel
            # one as the other. Populates BOTH the Model/Inference tab table
            # and the Performance tab's "Latest Run" table from the same data.
            self._populate_vote_table(self.prob_tree, vote_counts, class_avg_confidence, class_probabilities)
            self._populate_vote_table(self.latest_run_tree, vote_counts, class_avg_confidence, class_probabilities)

            # -----------------------------------------
            # TAB 4: performance / analytics
            # -----------------------------------------
            self.performance_fields["Training Accuracy"].config(
                text=f"{train_acc * 100:.2f}%" if isinstance(train_acc, (int, float)) else str(train_acc))
            self.performance_fields["Validation Accuracy"].config(
                text=f"{val_acc * 100:.2f}%" if isinstance(val_acc, (int, float)) else str(val_acc))
            self.performance_fields["Test Accuracy"].config(
                text=f"{test_acc * 100:.2f}%" if isinstance(test_acc, (int, float)) else str(test_acc))
            self.performance_fields["Current Inference Time (ms)"].config(text=f"{inference_ms:.2f}")

            n = len(self.prediction_history)
            accepted = sum(1 for p in self.prediction_history if p["status"] == "accepted")
            rejected = n - accepted
            avg_ms = inference_ms if n == 1 else float(self.performance_fields["Avg. Inference Time (ms)"]["text"] or 0)
            self.performance_fields["Predictions This Session"].config(text=str(n))
            self.performance_fields["Accepted / Rejected"].config(text=f"{accepted} / {rejected}")
            self.performance_fields["Avg. Inference Time (ms)"].config(text=f"{inference_ms:.2f}")

            self._refresh_classwise_table()

            self._log(f"GUI updated successfully. Status: {status}.")

        except Exception as e:
            self._log(f"Prediction error: {e}", level="error")
            self.status_label.config(text="Prediction Failed", fg=ACCENT_DANGER)
            self.system_status_lbl.config(text="Error", fg=FG_STATUS_ERR)
            messagebox.showerror("Prediction Error", str(e))

    def _populate_vote_table(self, tree, vote_counts, class_avg_confidence, class_probabilities):
        """Fill a 4-column (class, votes, vote_pct, avg_conf) Treeview from
        real backend data. Never fabricates a value: if class_avg_confidence
        wasn't returned for a class, that cell shows '--', not a guess."""
        for row in tree.get_children():
            tree.delete(row)

        if not vote_counts:
            tree.insert("", "end", values=(
                "Vote counts not returned by engine — see Details/Logs.", "", "", ""))
            return

        total_votes = sum(vote_counts.values()) or 1
        class_avg_confidence = class_avg_confidence or {}
        n_rows = 0
        for cls, count in sorted(vote_counts.items(), key=lambda x: -x[1]):
            pct = count / total_votes * 100
            conf = class_avg_confidence.get(cls)
            conf_text = f"{conf * 100:.2f}%" if conf is not None else "--"
            tree.insert("", "end", values=(cls.upper(), count, f"{pct:.2f}%", conf_text))
            n_rows += 1

        # Show every class without requiring scrolling (fix from review).
        try:
            tree.configure(height=max(6, min(n_rows, 12)))
        except tk.TclError:
            pass

        if class_probabilities:
            # If the engine is ever updated to return true softmax
            # probabilities, prefer showing those explicitly instead.
            tree.heading("avg_conf", text="Model Probability")
            for item, (cls, _count) in zip(tree.get_children(), sorted(vote_counts.items(), key=lambda x: -x[1])):
                prob = class_probabilities.get(cls)
                if prob is not None:
                    tree.set(item, "avg_conf", f"{prob * 100:.2f}%")

    def _refresh_classwise_table(self):
        for row in self.classwise_tree.get_children():
            self.classwise_tree.delete(row)

        # Session-level aggregate built from REAL per-run vote_counts /
        # class_avg_confidence (not from final_word, which is usually
        # "uncertain" on rejection and would make this table meaningless).
        tally = {}
        for p in self.prediction_history:
            vc = p.get("vote_counts") or {}
            cac = p.get("class_avg_confidence") or {}
            for cls, votes in vc.items():
                entry = tally.setdefault(cls, {"runs": 0, "weighted_conf_sum": 0.0, "weight": 0})
                entry["runs"] += 1
                conf = cac.get(cls)
                if conf is not None:
                    entry["weighted_conf_sum"] += conf * votes
                    entry["weight"] += votes

        for cls, data in sorted(tally.items(), key=lambda x: -x[1]["runs"]):
            avg_conf = data["weighted_conf_sum"] / data["weight"] if data["weight"] else None
            conf_text = f"{avg_conf * 100:.2f}%" if avg_conf is not None else "--"
            self.classwise_tree.insert("", "end", values=(cls.upper(), data["runs"], conf_text))

        if not tally:
            self.classwise_tree.insert("", "end", values=(
                "No vote data yet this session.", "", ""))

    def clear_result(self):

        self.file_path = None
        self.eeg_data = None

        self.word_label.config(text="------")
        self.status_label.config(text="Waiting for prediction", fg=FG_STATUS_WAIT)
        for name in self.decision_fields:
            self.decision_fields[name].config(text="--", fg=FG_TEXT)

        self.progress["value"] = 0

        for name in self.info_fields:
            self.info_fields[name].config(text="--")
        for name in self.signal_stats_fields:
            self.signal_stats_fields[name].config(text="--")

        self.input_status_lbl.config(text="No file loaded", fg=FG_STATUS_WAIT)
        self.system_status_lbl.config(text="Ready", fg=FG_STATUS_OK)

        self.ax.clear()
        self.ax.set_title("EEG Signal", fontsize=10)
        self.ax.set_xlabel("Samples", fontsize=9)
        self.ax.set_ylabel("Amplitude", fontsize=9)
        self.figure.tight_layout()
        self.canvas.draw()

        # Note: prediction history / logs are intentionally kept, since
        # "Clear" resets the current sample, not the historical record.
        self._log("Application reset (current sample cleared; history retained).")


if __name__ == "__main__":

    root = tk.Tk()

    app = EEGApp(root)

    root.mainloop()