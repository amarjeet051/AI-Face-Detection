# -*- coding: utf-8 -*-
"""
=============================================================================
  gui_app.py  –  Tkinter GUI Dashboard for Face Recognition System
  
  Run:  python gui_app.py
  
  Layout:
    LEFT   – Live webcam feed with face boxes
    CENTER – Stats cards (FPS, Faces Detected, Known, Unknown)
    RIGHT  – Real-time attendance log table
    BOTTOM – Control toolbar (Start/Stop, Add Face, Screenshot, Reload)
=============================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import cv2
import threading
import time
import os
import csv
import queue
import logging
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageTk            # pip install Pillow

# ── Import core engine from the main module ──────────────────────────────────
from face_recognition_system import (
    load_images, encode_faces, recognize_faces,
    mark_attendance, save_unknown_face,
    draw_face_box, draw_hud,
    DATASET_DIR, ATTENDANCE_FILE, UNKNOWN_DIR,
    FRAME_SCALE, PROCESS_EVERY_N,
    UNKNOWN_SAVE_COOLDOWN, ATTENDANCE_COOLDOWN,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Theme / Palette
# ─────────────────────────────────────────────────────────────────────────────
BG_DARK     = "#0d1117"
BG_CARD     = "#161b22"
BG_SIDEBAR  = "#161b22"
ACCENT      = "#00e5a0"
ACCENT2     = "#4d94ff"
RED_ACCENT  = "#ff4d6d"
TEXT_MAIN   = "#e6edf3"
TEXT_MUTED  = "#8b949e"
BORDER      = "#30363d"
TABLE_ALT   = "#1c2128"

FONT_TITLE  = ("Segoe UI", 22, "bold")
FONT_CARD_V = ("Segoe UI", 32, "bold")
FONT_CARD_L = ("Segoe UI", 10)
FONT_BTN    = ("Segoe UI", 10, "bold")
FONT_TABLE  = ("Consolas", 10)
FONT_LOG    = ("Consolas", 9)

FEED_W, FEED_H = 760, 500          # Canvas size for webcam feed

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GUI")


# ─────────────────────────────────────────────────────────────────────────────
#  StatCard widget
# ─────────────────────────────────────────────────────────────────────────────
class StatCard(tk.Frame):
    """A rounded card showing a label + live value."""

    def __init__(self, parent, label: str, color: str = ACCENT, **kw):
        super().__init__(parent, bg=BG_CARD, **kw)
        self.configure(highlightbackground=BORDER, highlightthickness=1)
        self._var = tk.StringVar(value="0")

        tk.Label(self, text=label, font=FONT_CARD_L,
                 fg=TEXT_MUTED, bg=BG_CARD).pack(pady=(14, 0))
        tk.Label(self, textvariable=self._var, font=FONT_CARD_V,
                 fg=color, bg=BG_CARD).pack(pady=(0, 14))

    def set(self, value):
        self._var.set(str(value))


# ─────────────────────────────────────────────────────────────────────────────
#  Main Application
# ─────────────────────────────────────────────────────────────────────────────
class FaceRecognitionApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("🎯 Face Recognition System")
        self.configure(bg=BG_DARK)
        self.resizable(True, True)
        self.state('zoomed')
        self.minsize(1280, 760)

        # ── State ─────────────────────────────────────────────────────────────
        self._running       = False
        self._cap           = None
        self._thread        = None
        self._frame_queue   = queue.Queue(maxsize=2)   # BGR frames from thread
        self._known_enc     = []
        self._known_names   = []
        self._last_logged   = {}
        self._last_unknown  = [0.0]
        self._fps           = 0.0
        self._face_count    = 0
        self._known_count   = 0
        self._frame_idx     = 0
        self._cached_names  = []
        self._cached_locs   = []

        # ── Build UI ──────────────────────────────────────────────────────────
        self._build_header()
        self._build_body()
        self._build_status_bar()

        # ── Load dataset on startup ───────────────────────────────────────────
        self._reload_dataset()

        # ── Periodic UI refresh ───────────────────────────────────────────────
        self._refresh_ui()
        self._refresh_attendance_table()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─────────────────────────────────────────────────────────────────────────
    #  UI Construction
    # ─────────────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=BG_CARD, height=60)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        tk.Label(hdr, text="🎯  Face Recognition System",
                 font=FONT_TITLE, fg=ACCENT, bg=BG_CARD).pack(side="left", padx=20, pady=10)

        self._clock_var = tk.StringVar()
        tk.Label(hdr, textvariable=self._clock_var,
                 font=("Segoe UI", 12), fg=TEXT_MUTED, bg=BG_CARD).pack(side="right", padx=20)
        self._tick_clock()

    def _build_body(self):
        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill="both", expand=True)

        # ── LEFT: webcam + cards ───────────────────────────────────────────────
        left = tk.Frame(body, bg=BG_DARK)
        left.pack(side="left", fill="both", expand=True, padx=(12, 6), pady=12)

        self._canvas = tk.Canvas(left, width=FEED_W, height=FEED_H,
                                 bg="#000000", highlightthickness=2,
                                 highlightbackground=BORDER)
        self._canvas.pack(fill="both", expand=True)
        self._draw_idle_screen()

        # Stat cards row
        cards_row = tk.Frame(left, bg=BG_DARK)
        cards_row.pack(fill="x", pady=(10, 0))

        self._card_fps     = StatCard(cards_row, "FPS",            ACCENT)
        self._card_faces   = StatCard(cards_row, "Faces Detected", ACCENT2)
        self._card_known   = StatCard(cards_row, "Recognised",     "#ffd700")
        self._card_unknown = StatCard(cards_row, "Unknown",        RED_ACCENT)

        for card in (self._card_fps, self._card_faces,
                     self._card_known, self._card_unknown):
            card.pack(side="left", fill="both", expand=True, padx=4)

        # Toolbar
        self._build_toolbar(left)

        # ── RIGHT: attendance panel ────────────────────────────────────────────
        right = tk.Frame(body, bg=BG_SIDEBAR, width=380)
        right.pack(side="right", fill="y", padx=(0, 12), pady=12)
        right.pack_propagate(False)
        self._build_attendance_panel(right)

    def _build_toolbar(self, parent):
        bar = tk.Frame(parent, bg=BG_DARK)
        bar.pack(fill="x", pady=(10, 0))

        btn_cfg = dict(font=FONT_BTN, relief="flat", cursor="hand2",
                       padx=16, pady=8, bd=0)

        self._btn_start = tk.Button(bar, text="▶  Start Camera",
                                    bg=ACCENT, fg="#000",
                                    command=self._start_camera, **btn_cfg)
        self._btn_start.pack(side="left", padx=(0, 6))

        self._btn_stop = tk.Button(bar, text="■  Stop",
                                   bg=RED_ACCENT, fg="#fff",
                                   command=self._stop_camera,
                                   state="disabled", **btn_cfg)
        self._btn_stop.pack(side="left", padx=(0, 6))

        tk.Button(bar, text="➕  Add Face",
                  bg=ACCENT2, fg="#fff",
                  command=self._add_face_dialog, **btn_cfg).pack(side="left", padx=(0, 6))

        tk.Button(bar, text="🔄  Reload Dataset",
                  bg=BG_CARD, fg=TEXT_MAIN,
                  command=self._reload_dataset, **btn_cfg).pack(side="left", padx=(0, 6))

        tk.Button(bar, text="📷  Screenshot",
                  bg=BG_CARD, fg=TEXT_MAIN,
                  command=self._take_screenshot, **btn_cfg).pack(side="left", padx=(0, 6))

    def _build_attendance_panel(self, parent):
        tk.Label(parent, text="📋  Attendance Log",
                 font=("Segoe UI", 13, "bold"),
                 fg=ACCENT, bg=BG_SIDEBAR).pack(anchor="w", padx=14, pady=(14, 6))

        # Search bar
        search_frame = tk.Frame(parent, bg=BG_SIDEBAR)
        search_frame.pack(fill="x", padx=14, pady=(0, 8))
        tk.Label(search_frame, text="🔍", fg=TEXT_MUTED, bg=BG_SIDEBAR,
                 font=("Segoe UI", 11)).pack(side="left")
        self._search_var = tk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._refresh_attendance_table())
        tk.Entry(search_frame, textvariable=self._search_var,
                 bg=BG_DARK, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
                 relief="flat", font=FONT_TABLE, bd=4).pack(side="left", fill="x", expand=True)

        # Treeview
        cols = ("Name", "Date", "Time")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.Treeview",
                        background=BG_CARD, fieldbackground=BG_CARD,
                        foreground=TEXT_MAIN, rowheight=26,
                        borderwidth=0, font=FONT_TABLE)
        style.configure("Dark.Treeview.Heading",
                        background=BG_DARK, foreground=ACCENT,
                        font=("Segoe UI", 10, "bold"), relief="flat")
        style.map("Dark.Treeview", background=[("selected", ACCENT2)])

        frame_tree = tk.Frame(parent, bg=BG_SIDEBAR)
        frame_tree.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        self._tree = ttk.Treeview(frame_tree, columns=cols, show="headings",
                                  style="Dark.Treeview")
        for col, w in zip(cols, (130, 100, 80)):
            self._tree.heading(col, text=col)
            self._tree.column(col, width=w, anchor="center")

        sb = ttk.Scrollbar(frame_tree, orient="vertical",
                           command=self._tree.yview)
        self._tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._tree.pack(fill="both", expand=True)

        # Record count label
        self._att_count_var = tk.StringVar(value="0 records")
        tk.Label(parent, textvariable=self._att_count_var,
                 font=FONT_CARD_L, fg=TEXT_MUTED,
                 bg=BG_SIDEBAR).pack(anchor="e", padx=14, pady=(0, 6))

        # Export button
        tk.Button(parent, text="💾  Export CSV",
                  font=FONT_BTN, bg=BG_CARD, fg=TEXT_MAIN,
                  relief="flat", cursor="hand2", padx=12, pady=6,
                  command=self._export_csv).pack(padx=14, pady=(0, 14), anchor="e")

        # Activity log
        tk.Label(parent, text="🗒  Activity Log",
                 font=("Segoe UI", 11, "bold"),
                 fg=ACCENT2, bg=BG_SIDEBAR).pack(anchor="w", padx=14, pady=(4, 4))

        self._log_text = tk.Text(parent, height=8, bg=BG_DARK, fg=TEXT_MUTED,
                                 font=FONT_LOG, relief="flat", state="disabled",
                                 wrap="word", bd=0)
        self._log_text.pack(fill="x", padx=14, pady=(0, 14))

    def _build_status_bar(self):
        bar = tk.Frame(self, bg=BG_CARD, height=28)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        self._status_var = tk.StringVar(value="Ready — Load your dataset and press Start Camera.")
        tk.Label(bar, textvariable=self._status_var,
                 font=("Segoe UI", 9), fg=TEXT_MUTED,
                 bg=BG_CARD, anchor="w").pack(side="left", padx=12, pady=4)

        self._known_total_var = tk.StringVar(value="Known People: 0")
        tk.Label(bar, textvariable=self._known_total_var,
                 font=("Segoe UI", 9), fg=ACCENT,
                 bg=BG_CARD).pack(side="right", padx=12, pady=4)

    # ─────────────────────────────────────────────────────────────────────────
    #  Idle screen on canvas
    # ─────────────────────────────────────────────────────────────────────────
    def _draw_idle_screen(self):
        self._canvas.delete("all")
        cx, cy = FEED_W // 2, FEED_H // 2
        self._canvas.create_text(cx, cy - 20, text="📷",
                                 font=("Segoe UI", 52), fill=BORDER)
        self._canvas.create_text(cx, cy + 52, fill=TEXT_MUTED,
                                 font=("Segoe UI", 13),
                                 text="Press  ▶ Start Camera  to begin")

    # ─────────────────────────────────────────────────────────────────────────
    #  Clock
    # ─────────────────────────────────────────────────────────────────────────
    def _tick_clock(self):
        self._clock_var.set(datetime.now().strftime("%A, %d %b %Y   %H:%M:%S"))
        self.after(1000, self._tick_clock)

    # ─────────────────────────────────────────────────────────────────────────
    #  Dataset
    # ─────────────────────────────────────────────────────────────────────────
    def _reload_dataset(self):
        self._set_status("Loading dataset…")
        self.update_idletasks()

        images, labels = load_images(DATASET_DIR)
        self._known_enc, self._known_names = encode_faces(images, labels)

        people = len(set(self._known_names))
        self._known_total_var.set(f"Known People: {people}")
        self._set_status(f"Dataset loaded — {len(self._known_enc)} encoding(s) for {people} person(s).")
        self._log(f"Dataset reloaded: {len(self._known_enc)} faces from {people} people.")

    # ─────────────────────────────────────────────────────────────────────────
    #  Camera thread
    # ─────────────────────────────────────────────────────────────────────────
    def _start_camera(self):
        if self._running:
            return

        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam.\n"
                                 "Check that it is connected and not in use.")
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._running   = True
        self._frame_idx = 0
        self._btn_start.configure(state="disabled")
        self._btn_stop.configure(state="normal")
        self._set_status("Camera running…")
        self._log("Camera started.")

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _stop_camera(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._btn_start.configure(state="normal")
        self._btn_stop.configure(state="disabled")
        self._set_status("Camera stopped.")
        self._log("Camera stopped.")
        self._draw_idle_screen()

    def _capture_loop(self):
        """Runs in background thread: reads frames, does recognition, queues results."""
        fps_start  = time.time()
        fps_frames = 0
        fps        = 0.0

        cached_names: list = []
        cached_locs:  list = []

        while self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                break

            self._frame_idx += 1
            fps_frames      += 1

            # FPS
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps        = fps_frames / elapsed
                fps_frames = 0
                fps_start  = time.time()
                self._fps  = fps

            # Recognition every N frames
            if self._frame_idx % PROCESS_EVERY_N == 0:
                names, locs, _ = recognize_faces(
                    frame, self._known_enc, self._known_names
                )
                cached_names = names
                cached_locs  = locs

                known_c = 0
                for name, (top, right, bottom, left) in zip(names, locs):
                    if name != "Unknown":
                        known_c += 1
                        self._last_logged = mark_attendance(name, self._last_logged)
                    else:
                        save_unknown_face(frame, top, right, bottom, left,
                                          self._last_unknown)

                self._face_count  = len(names)
                self._known_count = known_c

            # Draw overlays
            for name, (top, right, bottom, left) in zip(cached_names, cached_locs):
                draw_face_box(frame, name, top, right, bottom, left)

            draw_hud(frame, self._fps, self._face_count, self._known_count)

            # Push to queue (drop oldest if full)
            if not self._frame_queue.full():
                self._frame_queue.put(frame)
            else:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self._frame_queue.put(frame)

        self._running = False

    # ─────────────────────────────────────────────────────────────────────────
    #  UI refresh loop (runs on main thread via after())
    # ─────────────────────────────────────────────────────────────────────────
    def _refresh_ui(self):
        # Pull latest frame
        if not self._frame_queue.empty():
            try:
                frame = self._frame_queue.get_nowait()
                self._show_frame(frame)
            except queue.Empty:
                pass

        # Update stat cards
        self._card_fps.set(f"{self._fps:.1f}")
        self._card_faces.set(self._face_count)
        self._card_known.set(self._known_count)
        self._card_unknown.set(self._face_count - self._known_count)

        self.after(30, self._refresh_ui)   # ~33 fps UI refresh

    def _show_frame(self, frame: np.ndarray):
        """Convert BGR frame → PhotoImage and display on canvas."""
        h, w = frame.shape[:2]
        canvas_w = self._canvas.winfo_width()  or FEED_W
        canvas_h = self._canvas.winfo_height() or FEED_H

        scale = min(canvas_w / w, canvas_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h))
        rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img     = Image.fromarray(rgb)
        imgtk   = ImageTk.PhotoImage(image=img)

        self._canvas.delete("all")
        cx = (canvas_w - new_w) // 2
        cy = (canvas_h - new_h) // 2
        self._canvas.create_image(cx, cy, anchor="nw", image=imgtk)
        self._canvas._imgtk = imgtk   # prevent GC

    def _refresh_attendance_table(self):
        """Reload CSV into the Treeview every 3 seconds."""
        query = self._search_var.get().lower() if hasattr(self, "_search_var") else ""
        rows  = self._read_attendance()

        if query:
            rows = [r for r in rows if query in r[0].lower()]

        # Rebuild tree
        for item in self._tree.get_children():
            self._tree.delete(item)

        for i, (name, date, time_) in enumerate(rows):
            tag = "odd" if i % 2 else "even"
            self._tree.insert("", 0, values=(name, date, time_), tags=(tag,))

        self._tree.tag_configure("odd",  background=TABLE_ALT)
        self._tree.tag_configure("even", background=BG_CARD)
        self._att_count_var.set(f"{len(rows)} record(s)")
        self.after(3000, self._refresh_attendance_table)

    def _read_attendance(self) -> list[tuple]:
        if not os.path.isfile(ATTENDANCE_FILE):
            return []
        try:
            with open(ATTENDANCE_FILE, newline="") as f:
                reader = csv.DictReader(f)
                return [(r["Name"], r["Date"], r["Time"]) for r in reader]
        except Exception:
            return []

    # ─────────────────────────────────────────────────────────────────────────
    #  Add face dialog
    # ─────────────────────────────────────────────────────────────────────────
    def _add_face_dialog(self):
        """Pause recognition, capture 5 webcam shots, save to dataset."""
        name = simpledialog.askstring(
            "Add New Face",
            "Enter person's name:",
            parent=self
        )
        if not name or not name.strip():
            return
        name = name.strip()

        was_running = self._running
        if was_running:
            self._stop_camera()
            time.sleep(0.3)

        # Open webcam for capture
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam for capture.")
            return

        person_dir = os.path.join(DATASET_DIR, name)
        Path(person_dir).mkdir(parents=True, exist_ok=True)

        saved = 0
        needed = 5
        self._set_status(f"Capturing face for '{name}' — SPACE to snap, ESC to stop…")

        while saved < needed:
            ret, frame = cap.read()
            if not ret:
                break

            overlay = frame.copy()
            msg = f"Capturing '{name}'  [{saved}/{needed}]  SPACE=Snap  ESC=Done"
            cv2.putText(overlay, msg, (10, 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 220, 120), 2)
            cv2.imshow(f"Capture — {name}", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == 32:
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = os.path.join(person_dir, f"{ts}.jpg")
                cv2.imwrite(path, frame)
                saved += 1
                self._log(f"Captured {saved}/{needed} for '{name}'")

        cap.release()
        cv2.destroyAllWindows()

        self._log(f"Saved {saved} image(s) for '{name}'. Reloading dataset…")
        self._reload_dataset()

        if was_running:
            self._start_camera()

    # ─────────────────────────────────────────────────────────────────────────
    #  Screenshot
    # ─────────────────────────────────────────────────────────────────────────
    def _take_screenshot(self):
        if self._frame_queue.empty():
            messagebox.showinfo("Screenshot", "No live frame available yet.")
            return
        try:
            frame = self._frame_queue.queue[-1]   # peek latest
            ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
            path  = f"screenshot_{ts}.jpg"
            cv2.imwrite(path, frame)
            self._log(f"Screenshot saved: {path}")
            self._set_status(f"Screenshot saved → {path}")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # ─────────────────────────────────────────────────────────────────────────
    #  Export CSV
    # ─────────────────────────────────────────────────────────────────────────
    def _export_csv(self):
        from tkinter.filedialog import asksaveasfilename
        import shutil
        path = asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"attendance_export_{datetime.now().strftime('%Y%m%d')}.csv"
        )
        if path:
            shutil.copy2(ATTENDANCE_FILE, path)
            self._log(f"Exported attendance → {path}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _set_status(self, msg: str):
        self._status_var.set(msg)

    def _log(self, msg: str):
        """Append a timestamped line to the activity log widget."""
        if not hasattr(self, "_log_text"):
            return
        ts   = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        self._log_text.configure(state="normal")
        self._log_text.insert("end", line)
        self._log_text.see("end")
        self._log_text.configure(state="disabled")
        logger.info(msg)

    def _on_close(self):
        self._running = False
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()
