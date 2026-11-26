# -*- coding: utf-8 -*-
"""香蕉黑斑人工标注工具。"""
import argparse
import json
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from roi_final import load_cube  # noqa: E402
from seg_core import fruit_mask  # noqa: E402
from spot_core import spot_mask  # noqa: E402
from raster import (add_polygon, add_stroke, erase_polygon, erase_stroke,
                    load_mask, new_mask, save_mask)  # noqa: E402


TOOLS = {
    "brush": ("画刷 B", "左键拖动涂抹 · [ / ] 或 Shift+滚轮调半径"),
    "erase": ("橡皮 E", "左键拖动擦除 · [ / ] 或 Shift+滚轮调半径"),
    "poly": ("多边形 P", "左键加点 · Enter 或右键闭合 · Backspace 退一点 · Esc 取消"),
    "polyerase": ("多边擦 X", "左键圈出擦除区域 · Enter 或右键闭合 · Backspace 退一点 · Esc 取消"),
    "pan": ("平移 H", "左键拖动画面 · 滚轮缩放 · F 适应窗口"),
}


def false_rgb(cube, lo=2.0, hi=98.0, gamma=0.7):
    rgb = np.stack([cube[13], cube[8], cube[4]], axis=-1)
    v = np.quantile(rgb, [lo / 100, hi / 100], axis=(0, 1))
    x = (rgb - v[0]) / np.maximum(v[1] - v[0], 1e-6)
    return np.clip(x, 0, 1) ** gamma


class View:
    def __init__(self):
        self.scale = 3.0
        self.ox = self.oy = 0.0


class SpotAnnotator:
    def __init__(self, root, items, out_dir, start=None, reviewer=None):
        self.root = root
        self.reviewer = reviewer
        self.items = items
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out_dir / "_state.json"
        self.state = self._load_state()
        self.done = {item["image"] for item in items if self.mask_path(item).is_file()}
        self.idx = start if start is not None else next(
            (i for i, item in enumerate(items) if item["image"] not in self.done), 0)
        self.view = View()
        self.sync_view = tk.BooleanVar(value=False)
        self.hi_contrast = tk.BooleanVar(value=False)
        self.show_auto = tk.BooleanVar(value=False)
        self.var_lock = tk.BooleanVar(value=False)
        self.tool = tk.StringVar(value="brush")
        self.radius = 3
        self.cube = self.rgb = self.mask = self.auto_mask = self.roi_edge = None
        self.saved_mask = None
        self.undo_stack = []
        self.redo_stack = []
        self.poly_pts = []
        self.stroke_last = self.stroke_before = None
        self._photo = None
        self._space = False
        self._enter_held = False
        self._pan_last = None
        self._pointer = None
        self._fit_view = True
        self._render_job = None
        self._build_ui()
        if not self._load_item(self.idx):
            self.root.after_idle(self.root.destroy)

    def _load_state(self):
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else {}
        except (OSError, ValueError):
            return {}

    def mask_path(self, item):
        return self.out_dir / f"{item['image']}_spotmask.png"

    def _build_ui(self):
        title = f"香蕉黑斑独立复画 · 标注员 {self.reviewer}" if self.reviewer else "香蕉黑斑人工标注"
        self.root.title(title)
        self.root.geometry("1120x760")
        self.root.minsize(780, 480)

        header = ttk.Frame(self.root, padding=(10, 7))
        header.pack(fill="x")
        self.lbl_info = ttk.Label(header)
        self.lbl_info.pack(side="left")
        self.lbl_pos = ttk.Label(header)
        self.lbl_pos.pack(side="right")

        tools = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        tools.pack(fill="x")
        for name, (label, _) in TOOLS.items():
            ttk.Radiobutton(tools, text=label, variable=self.tool, value=name,
                            style="Toolbutton", command=self._tool_changed).pack(side="left", padx=2)
        ttk.Separator(tools, orient="vertical").pack(side="left", fill="y", padx=7)
        self.var_radius = tk.DoubleVar(value=self.radius)
        self.lbl_radius = ttk.Label(tools, text="半径 3 px", width=11)
        self.lbl_radius.pack(side="left")
        ttk.Scale(tools, from_=1, to=14, variable=self.var_radius, length=85,
                  command=self._set_radius).pack(side="left", padx=(0, 8))
        self.btn_undo = ttk.Button(tools, text="撤销 Z", command=self.undo)
        self.btn_undo.pack(side="left", padx=2)
        self.btn_redo = ttk.Button(tools, text="重做 Y", command=self.redo)
        self.btn_redo.pack(side="left", padx=2)
        ttk.Button(tools, text="清空", width=5, command=self.clear).pack(side="left", padx=2)

        view = ttk.Frame(self.root, padding=(8, 0, 8, 5))
        view.pack(fill="x")
        ttk.Button(view, text="适应 F", width=7, command=self.fit).pack(side="left", padx=2)
        ttk.Button(view, text="3×", width=4, command=lambda: self._set_scale(3)).pack(side="left", padx=2)
        self.lbl_zoom = ttk.Label(view, width=6, anchor="center")
        self.lbl_zoom.pack(side="left")
        ttk.Checkbutton(view, text="锁定视图", variable=self.var_lock,
                        command=self._update_cursor).pack(side="left", padx=3)
        ttk.Checkbutton(view, text="换图沿用视图", variable=self.sync_view).pack(side="left", padx=3)
        ttk.Separator(view, orient="vertical").pack(side="left", fill="y", padx=7)
        ttk.Checkbutton(view, text="高对比", variable=self.hi_contrast,
                        command=self._refresh_rgb).pack(side="left", padx=3)
        if self.reviewer is None:
            ttk.Checkbutton(view, text="显示自动 V", variable=self.show_auto,
                            command=self._request_render).pack(side="left", padx=3)
            ttk.Button(view, text="载入自动 A", command=self.load_auto).pack(side="left", padx=3)

        footer = ttk.Frame(self.root, padding=(8, 5))
        footer.pack(side="bottom", fill="x")
        self.lbl_hint = ttk.Label(footer, foreground="#4b5563")
        self.lbl_hint.pack(anchor="w", padx=2, pady=(0, 6))
        actions = ttk.Frame(footer)
        actions.pack(fill="x")
        self.btn_prev = ttk.Button(actions, text="← 上一张", command=self.prev)
        self.btn_prev.pack(side="left", padx=2)
        self.btn_next = ttk.Button(actions, text="下一张 →", command=self.next)
        self.btn_next.pack(side="left", padx=2)
        ttk.Button(actions, text="跳转 G", command=self.goto).pack(side="left", padx=2)
        ttk.Button(actions, text="保存 S", command=self.save).pack(side="right", padx=2)
        self.btn_save_next = ttk.Button(actions, text="保存并下一张 Enter", command=self.save_next)
        self.btn_save_next.pack(side="right", padx=2)
        self.lbl_status = ttk.Label(actions)
        self.lbl_status.pack(side="left", padx=9)

        self.canvas = tk.Canvas(self.root, bg="#171b21", highlightthickness=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self._image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self._resize)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_drag)
        self.canvas.bind("<ButtonRelease-2>", self.on_release)
        self.canvas.bind("<Button-3>", lambda e: self._finish_polygon())
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", self._leave_canvas)
        self.canvas.bind("<KeyPress-space>", lambda e: self._hold_space(True))
        self.canvas.bind("<KeyRelease-space>", lambda e: self._hold_space(False))
        self.canvas.bind("<FocusOut>", lambda e: self._hold_space(False))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        shortcuts = {
            "b": lambda: self._set_tool("brush"), "e": lambda: self._set_tool("erase"),
            "p": lambda: self._set_tool("poly"), "x": lambda: self._set_tool("polyerase"),
            "h": lambda: self._set_tool("pan"), "z": self.undo, "y": self.redo,
            "c": self.clear, "a": self.load_auto, "v": self._toggle_auto,
            "s": self.save, "g": self.goto, "f": self.fit, "1": lambda: self._set_scale(3),
            "Left": self.prev, "Right": self.next,
            "Escape": self._cancel_polygon, "BackSpace": self._remove_polygon_point,
            "bracketleft": lambda: self._radius_delta(-1),
            "bracketright": lambda: self._radius_delta(1),
        }
        for key, action in shortcuts.items():
            self.root.bind(f"<{key}>", lambda e, fn=action: self._shortcut(fn))
        for key, action in [("z", self.undo), ("y", self.redo), ("s", self.save)]:
            self.root.bind(f"<Control-{key}>", lambda e, fn=action: self._shortcut(fn))
        self.root.bind("<KeyPress-Return>", self._enter_press)
        self.root.bind("<KeyRelease-Return>", lambda e: setattr(self, "_enter_held", False))
        self.canvas.focus_set()

    def _shortcut(self, action):
        if self.mask is not None and self.stroke_last is None and self._pan_last is None:
            action()
        return "break"

    def _resize(self, event):
        if self._fit_view and not self.var_lock.get():
            self.fit()
        else:
            self._request_render()

    def fit(self):
        if self.mask is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        h, w = self.mask.shape
        self._fit_view = True
        self.view.scale = min(10.0, (width - 1) / w, (height - 1) / h)
        self.view.ox = (w - width / self.view.scale) / 2
        self.view.oy = (h - height / self.view.scale) / 2
        self._view_changed()

    def _set_scale(self, scale):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self._zoom_at(width / 2, height / 2, scale / self.view.scale)

    def _zoom_at(self, cx, cy, factor):
        if self.mask is None:
            return
        ix, iy = self._img_pt(cx, cy)
        self._fit_view = False
        self.view.scale = max(0.6, min(10.0, self.view.scale * factor))
        self.view.ox = ix - cx / self.view.scale
        self.view.oy = iy - cy / self.view.scale
        self._view_changed()

    def _view_changed(self):
        self.lbl_zoom.config(text=f"{self.view.scale:.1f}×")
        self._request_render()
        self._draw_guides()

    def _img_pt(self, x, y):
        return self.view.ox + x / self.view.scale, self.view.oy + y / self.view.scale

    def _on_image(self, point):
        if self.mask is None:
            return False
        x, y = point
        h, w = self.mask.shape
        return 0 <= x < w and 0 <= y < h

    def _set_tool(self, tool):
        if self.tool.get() != tool:
            self.tool.set(tool)
            self._tool_changed()

    def _tool_changed(self):
        self._finish_stroke()
        self._cancel_polygon()
        self.canvas.focus_set()
        self._update_cursor()

    def _set_radius(self, value):
        self.radius = max(1, min(14, round(float(value))))
        self.lbl_radius.config(text=f"半径 {self.radius} px")
        self._draw_guides()

    def _radius_delta(self, delta):
        self._set_radius(self.radius + delta)
        self.var_radius.set(self.radius)

    def _make_rgb(self, cube):
        rgb = false_rgb(cube, lo=1.0, hi=99.0, gamma=0.55) if self.hi_contrast.get() else false_rgb(cube)
        return Image.fromarray((rgb * 255).astype(np.uint8)).convert("RGBA")

    def _refresh_rgb(self):
        if self.cube is not None:
            self.rgb = self._make_rgb(self.cube)
            self._request_render()

    def _load_item(self, index, fit=True):
        item = self.items[index]
        try:
            cube = load_cube(item["bsq"])
            rgb = self._make_rgb(cube)
            mp = self.mask_path(item)
            exists = mp.is_file()
            mask = load_mask(mp, rgb.size[::-1]) if exists else new_mask(rgb.size[::-1])
            roi = fruit_mask(cube)
            auto_mask = spot_mask(cube, roi) if self.reviewer is None else None
            roi_edge = roi & ~binary_erosion(roi)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法打开图像", f"{item['image']}\n{exc}", parent=self.root)
            return False
        self.idx = index
        if exists:
            self.done.add(item["image"])
        else:
            self.done.discard(item["image"])
        self.cube, self.rgb, self.mask = cube, rgb, mask
        self.auto_mask, self.roi_edge = auto_mask, roi_edge
        self.saved_mask = mask.copy()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.poly_pts.clear()
        self.stroke_last = self.stroke_before = self._pan_last = None
        self._hold_space(False)
        if fit:
            self._fit_view = True
            self.fit()
        else:
            self._view_changed()
        self._update_status()
        self._request_render()
        self.canvas.focus_set()
        return True

    def _has_changes(self):
        return self.mask is not None and not np.array_equal(self.mask, self.saved_mask)

    def _update_status(self):
        item = self.items[self.idx]
        details = [f"第 {item['day']} 天" if item.get("day") else "", item.get("capture_date"),
                   item.get("group"), item.get("side")]
        self.lbl_info.config(text="   ".join([item["image"], *(value for value in details if value)]))
        self.lbl_pos.config(text=f"{self.idx + 1} / {len(self.items)}   已标 {len(self.done)}")
        if self._has_changes():
            status, color = "未保存", "#a45108"
        elif item["image"] in self.done:
            status, color = "已保存", "#146447"
        else:
            status, color = "待标注", "#4b5563"
        self.lbl_status.config(text=f"{status} · {np.count_nonzero(self.mask)} 斑像元", foreground=color)
        self.btn_prev.state(["!disabled" if self.idx > 0 else "disabled"])
        self.btn_next.state(["!disabled" if self.idx + 1 < len(self.items) else "disabled"])
        self.btn_save_next.config(text="保存并下一张 Enter" if self.idx + 1 < len(self.items) else "保存末张 Enter")
        self.btn_undo.state(["!disabled" if self.undo_stack or self.poly_pts else "disabled"])
        self.btn_redo.state(["!disabled" if self.redo_stack and not self.poly_pts else "disabled"])

    def _update_hint(self):
        hint = TOOLS[self.tool.get()][1]
        if self.poly_pts:
            hint = f"{len(self.poly_pts)} 个顶点 · {hint}"
        elif self.tool.get() in ("brush", "erase"):
            hint += " · 滚轮缩放 · 空格+左键或中键平移"
        self.lbl_hint.config(text=hint)

    def _request_render(self):
        if self._render_job is None:
            self._render_job = self.root.after_idle(self._render)

    def _render(self):
        self._render_job = None
        if self.rgb is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        s, ox, oy = self.view.scale, self.view.ox, self.view.oy
        w, h = self.rgb.size
        x0, y0 = max(0, math.floor(ox)), max(0, math.floor(oy))
        x1, y1 = min(w, math.ceil(ox + width / s)), min(h, math.ceil(oy + height / s))
        if x1 <= x0 or y1 <= y0:
            self.canvas.itemconfigure(self._image_item, state="hidden")
            self._draw_guides()
            return

        box = (x0, y0, x1, y1)
        img = self.rgb.crop(box)
        layers = [(self.mask, (60, 230, 60, 120)), (self.roi_edge, (0, 220, 220, 210))]
        if self.show_auto.get():
            layers.insert(0, (self.auto_mask, (255, 70, 70, 110)))
        for mask, rgba in layers:
            alpha = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * rgba[3]
            if alpha.any():
                overlay = Image.new("RGBA", img.size, rgba)
                overlay.putalpha(Image.fromarray(alpha))
                img.alpha_composite(overlay)

        px, py = round((x0 - ox) * s), round((y0 - oy) * s)
        dw = max(1, round((x1 - ox) * s) - px)
        dh = max(1, round((y1 - oy) * s) - py)
        self._photo = ImageTk.PhotoImage(img.resize((dw, dh), Image.Resampling.NEAREST), master=self.canvas)
        self.canvas.coords(self._image_item, px, py)
        self.canvas.itemconfigure(self._image_item, image=self._photo, state="normal")
        self._draw_guides()

    def _draw_guides(self):
        self.canvas.delete("guides")
        s, ox, oy = self.view.scale, self.view.ox, self.view.oy
        if self.poly_pts:
            points = [((x - ox) * s, (y - oy) * s) for x, y in self.poly_pts]
            if len(points) > 1:
                self.canvas.create_line(*points, fill="#ffe16c", width=2, tags="guides")
            if self._pointer is not None:
                self.canvas.create_line(*points[-1], *self._pointer, fill="#ffe16c",
                                        dash=(4, 3), tags="guides")
            for x, y in points:
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                        fill="#ffe16c", outline="#171b21", tags="guides")
        tool = self.tool.get()
        if (self._pointer is not None and not self._space and self._pan_last is None
                and tool in ("brush", "erase") and self._on_image(self._img_pt(*self._pointer))):
            x, y = self._pointer
            r = self.radius * s
            color = "#ffad9b" if tool == "erase" else "#ffe16c"
            self.canvas.create_oval(x - r, y - r, x + r, y + r, outline="#171b21",
                                    width=3, tags="guides")
            self.canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, tags="guides")

    def _update_cursor(self):
        tool = self.tool.get()
        if self._pan_last is not None:
            cursor = "fleur"
        elif self._space or tool == "pan":
            cursor = "arrow" if self.var_lock.get() else "fleur"
        else:
            cursor = "crosshair"
        self.canvas.configure(cursor=cursor)
        self._draw_guides()

    def _hold_space(self, pressed):
        self._space = pressed
        self._update_cursor()
        return "break"

    def _leave_canvas(self, event):
        self._pointer = None
        self._draw_guides()

    def on_motion(self, event):
        self._pointer = (event.x, event.y)
        self._draw_guides()

    def on_press(self, event):
        self.canvas.focus_set()
        self._pointer = (event.x, event.y)
        tool = self.tool.get()
        if self._space or tool == "pan":
            self.on_pan_start(event)
            return
        if self._pan_last is not None:
            return
        point = self._img_pt(event.x, event.y)
        if not self._on_image(point):
            return
        if tool in ("brush", "erase"):
            self.stroke_before = self.mask
            self.stroke_last = point
            self._apply_stroke(point)
        else:
            if not self.poly_pts or point != self.poly_pts[-1]:
                self.poly_pts.append(point)
            self._polygon_changed()

    def _apply_stroke(self, point):
        draw = add_stroke if self.tool.get() == "brush" else erase_stroke
        self.mask = draw(self.mask, self.stroke_last, point, self.radius)
        self.stroke_last = point
        self._request_render()
        self._draw_guides()

    def on_drag(self, event):
        self._pointer = (event.x, event.y)
        if self._pan_last is not None:
            self.on_pan_drag(event)
        elif self.stroke_last is not None:
            self._apply_stroke(self._img_pt(event.x, event.y))

    def _finish_stroke(self):
        if self.stroke_before is not None:
            self._record_change(self.stroke_before)
        self.stroke_before = self.stroke_last = None

    def on_release(self, event):
        self._finish_stroke()
        self._pan_last = None
        self._update_cursor()

    def on_pan_start(self, event):
        if not self.var_lock.get() and self.stroke_last is None:
            self.canvas.focus_set()
            self._pan_last = (event.x, event.y)
            self._update_cursor()

    def on_pan_drag(self, event):
        if self._pan_last is not None and not self.var_lock.get():
            self._pointer = (event.x, event.y)
            self.view.ox -= (event.x - self._pan_last[0]) / self.view.scale
            self.view.oy -= (event.y - self._pan_last[1]) / self.view.scale
            self._pan_last = (event.x, event.y)
            self._fit_view = False
            self._view_changed()

    def on_wheel(self, event):
        self._pointer = (event.x, event.y)
        if not event.delta:
            return
        if event.state & 0x0001:
            self._radius_delta(1 if event.delta > 0 else -1)
        elif not self.var_lock.get() and self.stroke_last is None and self._pan_last is None:
            self._zoom_at(event.x, event.y, 1.25 ** (event.delta / 120))

    def _toggle_auto(self):
        if self.auto_mask is not None:
            self.show_auto.set(not self.show_auto.get())
            self._request_render()

    def _polygon_changed(self):
        self._draw_guides()
        self._update_hint()
        self._update_status()

    def _remove_polygon_point(self):
        if self.poly_pts:
            self.poly_pts.pop()
            self._polygon_changed()

    def _cancel_polygon(self):
        self.poly_pts.clear()
        self._polygon_changed()

    def _finish_polygon(self):
        if len(set(self.poly_pts)) < 3:
            return False
        draw = add_polygon if self.tool.get() == "poly" else erase_polygon
        before = self.mask
        self.mask = draw(before, self.poly_pts)
        self._cancel_polygon()
        self._record_change(before)
        return True

    def _enter_press(self, event):
        if self._enter_held:
            return "break"
        self._enter_held = True
        return self._shortcut(self._enter)

    def _enter(self):
        if self.poly_pts:
            self._finish_polygon()
        else:
            self.save_next()

    def _record_change(self, before):
        if not np.array_equal(before, self.mask):
            self.undo_stack.append(before)
            if len(self.undo_stack) > 80:
                self.undo_stack.pop(0)
            self.redo_stack.clear()
            self._request_render()
            self._update_status()

    def load_auto(self):
        if self.auto_mask is not None:
            self._finish_stroke()
            self._cancel_polygon()
            before = self.mask
            self.mask = (self.auto_mask > 0).astype(np.uint8) * 255
            self._record_change(before)

    def undo(self):
        if self.poly_pts:
            self._remove_polygon_point()
        elif self.undo_stack:
            self.redo_stack.append(self.mask)
            self.mask = self.undo_stack.pop()
            self._request_render()
            self._update_status()

    def redo(self):
        if self.redo_stack and not self.poly_pts:
            self.undo_stack.append(self.mask)
            self.mask = self.redo_stack.pop()
            self._request_render()
            self._update_status()

    def clear(self):
        self._finish_stroke()
        self._cancel_polygon()
        before = self.mask
        self.mask = new_mask(before.shape)
        self._record_change(before)

    def save(self):
        if self.mask is None:
            return False
        self._finish_stroke()
        if self.poly_pts and not self._finish_polygon():
            messagebox.showinfo("多边形尚未闭合", "至少需要 3 个不同的顶点。请继续加点，或按 Esc 取消。",
                                parent=self.root)
            return False
        item = self.items[self.idx]
        path = self.mask_path(item)
        temp_path = path.with_suffix(".tmp.png")
        try:
            save_mask(self.mask, temp_path)
            temp_path.replace(path)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)
            return False
        self.saved_mask = self.mask.copy()
        self.done.add(item["image"])
        self.state[item["image"]] = str(path)
        self._update_status()
        try:
            temp_state = self.state_path.with_suffix(".tmp")
            temp_state.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
            temp_state.replace(self.state_path)
        except OSError as exc:
            messagebox.showwarning("进度文件写入失败", f"掩膜已保存。\n{exc}", parent=self.root)
        return True

    def _confirm_leave(self):
        self._finish_stroke()
        if not self._has_changes() and not self.poly_pts:
            return True
        prompt = "保存当前标注后继续？"
        if 0 < len(set(self.poly_pts)) < 3:
            prompt = "当前多边形顶点不足。选“否”放弃本张修改，或选“取消”继续编辑。"
        choice = messagebox.askyesnocancel("当前图像有未保存的修改", prompt, parent=self.root)
        self.canvas.focus_set()
        return self.save() if choice is True else choice is False

    def _navigate(self, index):
        if 0 <= index < len(self.items) and index != self.idx and self._confirm_leave():
            self._load_item(index, fit=not (self.sync_view.get() or self.var_lock.get()))

    def save_next(self):
        if self.save() and self.idx + 1 < len(self.items):
            self._load_item(self.idx + 1, fit=not (self.sync_view.get() or self.var_lock.get()))

    def prev(self):
        self._navigate(self.idx - 1)

    def next(self):
        self._navigate(self.idx + 1)

    def goto(self):
        index = simpledialog.askinteger("跳转", f"输入图像序号（1–{len(self.items)}）",
                                        initialvalue=self.idx + 1, minvalue=1,
                                        maxvalue=len(self.items), parent=self.root)
        self.canvas.focus_set()
        if index is not None:
            self._navigate(index - 1)

    def close(self):
        if self._confirm_leave():
            self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list_csv", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--reviewer", type=int, choices=(1, 2), help="打开指定标注员的独立复画")
    ap.add_argument("--start", type=int, help="从指定的零基序号开始，默认从首张未标注图像开始")
    args = ap.parse_args()
    if args.reviewer:
        if args.list_csv is not None or args.out is not None:
            ap.error("独立复画使用固定清单和各自的输出目录")
        list_csv = HERE / "annotation_recheck.csv"
        out_dir = HERE / "spot_recheck" / f"reviewer_{args.reviewer}"
    else:
        list_csv = args.list_csv or HERE / "annotation_supplement.csv"
        out_dir = args.out or HERE / "spot_annotations"
    df = pd.read_csv(list_csv, dtype=str, keep_default_na=False)
    if not {"image", "bsq"}.issubset(df.columns) or df.empty:
        ap.error("清单需含 image 与 bsq 两列且至少有一张图像")
    if args.start is not None and not 0 <= args.start < len(df):
        ap.error("--start 超出清单范围")
    root = tk.Tk()
    SpotAnnotator(root, df.to_dict("records"), out_dir, args.start, args.reviewer)
    root.mainloop()


if __name__ == "__main__":
    main()
