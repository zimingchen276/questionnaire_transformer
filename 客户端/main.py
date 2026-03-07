import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinterdnd2 import DND_FILES, TkinterDnD
import re
from pathlib import Path

from api_client import call_vision_chat_completions, extract_assistant_text
from prompt_builder import build_prompt, DEFAULT_PROMPT, DEFAULT_RULES_KB
from db import DB
from project_io import Project, save_project, load_project
from export_excel import export_records_to_excel

from PIL import Image, ImageTk
import os
import sys
import subprocess

from prompt_builder import build_prompt_from_schema


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DB_PATH = str(DATA_DIR / "app.db")


import json
import re

def try_parse_json(s: str):
    if not s:
        return None

    s2 = s.replace("\ufeff", "").strip()

    # 1) 先尝试直接解析（纯JSON情况）
    s2_fixed = s2.replace(",}", "}").replace(",]", "]")
    try:
        return json.loads(s2_fixed)
    except Exception:
        pass

    # 2) 截取文本中最外层 JSON（处理前面夹杂 system/user/assistant 的情况）
    first = s2.find("{")
    last = s2.rfind("}")
    if first != -1 and last != -1 and last > first:
        chunk = s2[first:last+1].strip()
        chunk = chunk.replace(",}", "}").replace(",]", "]")
        try:
            return json.loads(chunk)
        except Exception:
            return None

    return None

import re

_SCHEMA_MARKER = "【目标JSON结构】"
_SPLIT_RE = re.compile(r"[、，,;；\s]+")

def extract_schema_from_prompt(prompt: str):
    if not prompt:
        return None
    idx = prompt.rfind(_SCHEMA_MARKER)
    if idx < 0:
        return None
    tail = prompt[idx + len(_SCHEMA_MARKER):]
    first = tail.find("{")
    last = tail.rfind("}")
    if first < 0 or last < 0 or last <= first:
        return None
    chunk = tail[first:last+1].strip()
    return try_parse_json(chunk)

def sanitize_leaf_value_generic(v):
    if v is None:
        return ""
    if not isinstance(v, str):
        v = str(v)
    v = v.strip()
    if v == "":
        return ""
    parts = [p.strip() for p in _SPLIT_RE.split(v) if p.strip()]
    if len(parts) <= 1:
        return v
    uniq = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    return "、".join(uniq)

def align_to_schema(schema, output):
    if not isinstance(schema, dict):
        return sanitize_leaf_value_generic(output)
    if not isinstance(output, dict):
        output = {}
    clean = {}
    for k, sub_schema in schema.items():
        if isinstance(sub_schema, dict):
            clean[k] = align_to_schema(sub_schema, output.get(k))
        else:
            clean[k] = sanitize_leaf_value_generic(output.get(k, ""))
    return clean


class App(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("社会调查问卷识别客户端 (Desktop)")
        self.geometry("1400x920")  # 默认更舒适，保证底部数据库可见
        self.minsize(1100, 720)  # 防止缩太小把数据库彻底挤没

        DATA_DIR.mkdir(parents=True, exist_ok=True)

        self.db = DB(DB_PATH)
        self.project = Project(image_paths=[], last_result_json={})

        self._build_ui()
        self._refresh_db_table()

    # ---------------- UI ----------------
    def _build_ui(self):
        # top toolbar
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, padx=8, pady=6)

        ttk.Button(bar, text="新建项目", command=self.new_project).pack(side=tk.LEFT)
        ttk.Button(bar, text="导入项目(.qproj.json)", command=self.import_project).pack(side=tk.LEFT, padx=6)
        ttk.Button(bar, text="导出项目(.qproj.json)", command=self.export_project).pack(side=tk.LEFT)

        ttk.Label(bar, text="  项目名:").pack(side=tk.LEFT, padx=(16, 2))
        self.var_project_name = tk.StringVar(value=self.project.name)
        self.var_project_name.trace_add("write",
                                        lambda *_: self._refresh_db_table() if getattr(self, "var_only_current_project",
                                                                                       tk.BooleanVar()).get() else None)

        ttk.Entry(bar, textvariable=self.var_project_name, width=24).pack(side=tk.LEFT)

        ttk.Button(bar, text="修改项目名", command=self.rename_current_project).pack(side=tk.LEFT, padx=6)

        ttk.Label(bar, text="  服务器URL:").pack(side=tk.LEFT, padx=(16, 2))
        self.var_server = tk.StringVar(value=self.project.server_url)
        ttk.Entry(bar, textvariable=self.var_server, width=32).pack(side=tk.LEFT)

        ttk.Label(bar, text="  model:").pack(side=tk.LEFT, padx=(10, 2))
        self.var_model = tk.StringVar(value=self.project.model)
        ttk.Entry(bar, textvariable=self.var_model, width=18).pack(side=tk.LEFT)

        # main panes
        # 整体纵向分割：上（主区）+ 下（数据库）
        self.vpaned = ttk.Panedwindow(self, orient=tk.VERTICAL)
        vpaned = self.vpaned
        vpaned.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # 上半部分仍然是横向分割：左/中/右
        paned = ttk.Panedwindow(vpaned, orient=tk.HORIZONTAL)
        # 关键：允许主区域伸缩
        paned.pack(fill=tk.BOTH, expand=True)
        vpaned.add(paned, weight=6)  # 上面占主要空间

        # left: images
        left = ttk.Labelframe(paned, text="1) 问卷图片")
        paned.add(left, weight=2)

        # ===== 左侧再做一个上下分割 =====
        left_paned = ttk.Panedwindow(left, orient=tk.VERTICAL)
        left_paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # 等界面完全渲染后再设置分割位置
        def init_left_paned():
            self.update_idletasks()
            try:
                left_paned.sashpos(0, 300)  # 文件列表高度,给预览和按钮留足空间
            except:
                pass

        self.after(500, init_left_paned)

        # 上半部分：图片文件列表
        frame_list = ttk.Frame(left_paned)
        left_paned.add(frame_list, weight=2)
        self.lst_images = tk.Listbox(frame_list, selectmode=tk.EXTENDED)
        self.lst_images.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.lst_images.drop_target_register(DND_FILES)
        self.lst_images.dnd_bind("<<Drop>>", self.on_drop_files)
        self.lst_images.bind("<<ListboxSelect>>", self.on_select_image)
        self.lst_images.bind("<Delete>", lambda e: self.remove_selected_images())
        self.lst_images.bind("<BackSpace>", lambda e: self.remove_selected_images())

        # 按钮区
        btns = ttk.Frame(frame_list)
        btns.pack(fill=tk.X, padx=6, pady=(0, 6))
        ttk.Button(btns, text="添加图片", command=self.add_images).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btns, text="移除选中", command=self.remove_selected_images).grid(row=0, column=1, sticky="ew",
                                                                                    padx=4, pady=4)
        ttk.Button(btns, text="上移", command=lambda: self.move_image(-1)).grid(row=1, column=0, sticky="ew", padx=4,
                                                                                pady=4)
        ttk.Button(btns, text="下移", command=lambda: self.move_image(1)).grid(row=1, column=1, sticky="ew", padx=4,
                                                                               pady=4)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        # ---------- 图片列表右键菜单 ----------
        self.image_menu = tk.Menu(self, tearoff=0)

        # 删除图片
        self.image_menu.add_command(
            label="删除图片",
            command=self.remove_selected_images
        )

        self.image_menu.add_separator()

        # 上移
        self.image_menu.add_command(
            label="上移",
            command=lambda: self.move_image(-1)
        )

        self.image_menu.add_separator()

        # 下移
        self.image_menu.add_command(
            label="下移",
            command=lambda: self.move_image(1)
        )

        self.image_menu.add_separator()

        # 添加图片
        self.image_menu.add_command(
            label="添加图片",
            command=self.add_images
        )

        # 绑定右键
        self.lst_images.bind("<Button-3>", self._show_image_menu)

        # 下半部分：图片预览（更大）
        frame_preview = ttk.Labelframe(left_paned, text="图片预览（可拖动调整大小）")
        left_paned.add(frame_preview, weight=5)
        self.preview_label = ttk.Label(frame_preview, anchor="center")
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6,2))
        # 图片预览右键菜单
        self.preview_menu = tk.Menu(self, tearoff=0)
        self.preview_menu.add_command(label="打开原图", command=self.open_selected_image)
        self.preview_menu.add_separator()
        self.preview_menu.add_command(label="删除图片", command=self.remove_selected_images)
        self.preview_menu.add_separator()
        self.preview_menu.add_command(label="上移", command=lambda: self.move_image(-1))
        self.preview_menu.add_separator()
        self.preview_menu.add_command(label="下移", command=lambda: self.move_image(1))

        # 绑定右键事件
        self.preview_label.bind("<Button-3>", lambda e: self.preview_menu.post(e.x_root, e.y_root))
        # 绑定双击打开原图
        self.preview_label.bind("<Double-Button-1>", lambda e: self.open_selected_image())

        # ← 新增：动态刷新预览图，适应 Label 大小
        self.preview_label.bind(
            "<Configure>",
            lambda e: self.show_preview(getattr(self, "_current_image_path", None))
        )
        row2 = ttk.Frame(frame_preview)
        row2.pack(fill=tk.X, padx=6, pady=(2, 6))
        ttk.Button(row2, text="打开原图", command=self.open_selected_image).pack(side=tk.LEFT)

        # center: prompt builder
        center = ttk.Labelframe(paned, text="3) 提示词生成器")
        paned.add(center, weight=2)

        ttk.Label(center, text="问卷结构").pack(anchor="w", padx=8, pady=(8, 2))

        outline_wrap = ttk.Frame(center)
        outline_wrap.pack(fill=tk.BOTH, expand=False, padx=8, pady=(0, 8))

        self.schema_tree = ttk.Treeview(outline_wrap, columns=("name",), show="tree", height=10)
        self.schema_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tree_btns = ttk.Frame(outline_wrap)
        tree_btns.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))

        ttk.Button(tree_btns, text="新增章节", command=self.add_section).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(tree_btns, text="新增字段", command=self.add_field).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(tree_btns, text="删除选中", command=self.delete_schema_node).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(tree_btns, text="导入示例", command=self.import_schema_example).pack(fill=tk.X)

        meta_box = ttk.Labelframe(center, text="问卷信息（可不填）")
        meta_box.pack(fill=tk.X, padx=8, pady=(0, 8))

        self.var_pages = tk.StringVar(value="")
        self.var_scale = tk.StringVar(value="")  # 例如 0-4 / 1-5
        self.var_answer_mode_circle = tk.BooleanVar(value=True)
        self.var_answer_mode_tick = tk.BooleanVar(value=True)
        self.var_answer_mode_fill = tk.BooleanVar(value=False)
        self.var_answer_mode_hand = tk.BooleanVar(value=True)

        # 追加描述 + 其它(自定义)
        self.var_answer_extra = tk.StringVar(value="")  # 追加描述
        self.var_answer_other_on = tk.BooleanVar(value=False)
        self.var_answer_other = tk.StringVar(value="")  # 其它内容

        # ---------- 第 1 行：页数 + 量表范围 ----------
        row1 = ttk.Frame(meta_box)
        row1.pack(fill=tk.X, padx=6, pady=(6, 2))

        ttk.Label(row1, text="页数:").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_pages, width=6).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(row1, text="量表范围:").pack(side=tk.LEFT)
        self.cbo_scale = ttk.Combobox(
            row1,
            textvariable=self.var_scale,
            width=28,
            values=[
                "",
                "0-4（0=完全不同意，4=完全同意）",
                "1-5（1=非常不满意，5=非常满意）",
                "1-7（1=完全不同意，7=完全同意）",
                "0-10（0=最低，10=最高）",
            ]
        )
        self.cbo_scale.pack(side=tk.LEFT, padx=(4, 12))
        self.cbo_scale.configure(state="normal")

        # 把示例做成短提示，避免占满一行
        ttk.Label(row1, text="示例：0-4（0=完全不同意，4=完全同意）").pack(side=tk.LEFT)

        # ---------- 第 2 行：填答方式（单独一行，永远不会被挤走） ----------
        row2 = ttk.Frame(meta_box)
        row2.pack(fill=tk.X, padx=6, pady=(2, 2))

        ttk.Label(row2, text="填答方式:").pack(side=tk.LEFT)

        ttk.Checkbutton(row2, text="画圈", variable=self.var_answer_mode_circle).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Checkbutton(row2, text="打勾", variable=self.var_answer_mode_tick).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Checkbutton(row2, text="涂黑", variable=self.var_answer_mode_fill).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Checkbutton(row2, text="手写", variable=self.var_answer_mode_hand).pack(side=tk.LEFT, padx=(6, 0))

        # ---------- 第 3 行：追加描述 + 其它 ----------
        row3 = ttk.Frame(meta_box)
        row3.pack(fill=tk.X, padx=6, pady=(2, 6))

        ttk.Label(row3, text="追加描述:").pack(side=tk.LEFT)
        ttk.Entry(row3, textvariable=self.var_answer_extra, width=52).pack(side=tk.LEFT, padx=(4, 12), fill=tk.X,
                                                                           expand=True)

        ttk.Checkbutton(row3, text="其它", variable=self.var_answer_other_on, command=self._toggle_other_entry).pack(
            side=tk.LEFT)
        self.ent_answer_other = ttk.Entry(row3, textvariable=self.var_answer_other, width=24)
        self.ent_answer_other.pack(side=tk.LEFT, padx=(6, 0))

        self._toggle_other_entry()

        ttk.Label(center, text="自定义基础提示词（不填则使用默认）").pack(anchor="w", padx=8, pady=(0, 2))
        self.txt_custom_prompt = tk.Text(center, height=7)
        self.txt_custom_prompt.insert("1.0", "")
        self.txt_custom_prompt.pack(fill=tk.BOTH, expand=False, padx=8, pady=(0, 8))

        row = ttk.Frame(center)
        row.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Button(row, text="生成提示词", command=self.generate_prompt).pack(side=tk.LEFT)
        ttk.Button(row, text="识别(调用服务器)", command=self.run_recognize).pack(side=tk.LEFT, padx=8)
        ttk.Label(center, text="最终提示词（将用于请求）").pack(anchor="w", padx=8, pady=(0, 2))
        self.txt_final_prompt = tk.Text(center, height=10)
        self.txt_final_prompt.insert("1.0", DEFAULT_PROMPT.strip() + "\n\n" + DEFAULT_RULES_KB.strip())
        self.txt_final_prompt.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # right: result
        right = ttk.Labelframe(paned, text="2) 识别结果（JSON）")
        paned.add(right, weight=2)

        ttk.Button(right, text="加入数据库", command=self.add_to_db).pack(anchor="w", padx=8, pady=(8, 4))

        ttk.Label(right, text="模型原始输出").pack(anchor="w", padx=8)
        self.txt_raw = tk.Text(right, height=10)
        self.txt_raw.pack(fill=tk.BOTH, expand=False, padx=8, pady=(0, 8))

        ttk.Label(right, text="解析后的 JSON（可编辑后再入库/更新）").pack(anchor="w", padx=8)
        self.txt_json = tk.Text(right, height=18)
        self.txt_json.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # bottom: database table
        # ===== 数据库整体面板 =====
        self.bottom_panel = ttk.Labelframe(vpaned, text="数据库")
        vpaned.add(self.bottom_panel, weight=2)

        self.bottom_panel.pack_propagate(False)

        bottom = self.bottom_panel

        # 标题栏（永远可见）
        title_bar = ttk.Frame(bottom)
        title_bar.pack(fill=tk.X, padx=4, pady=(2, 0))

        self.var_db_count = tk.StringVar(value="▾ 数据库")

        # 数据库主体区域

        self.var_db_fold = tk.BooleanVar(value=False)

        self.var_db_count = tk.StringVar(value="数据库")
        self.btn_db_toggle = ttk.Button(
            title_bar,
            textvariable=self.var_db_count,
            width=12,
            command=self.toggle_db_panel
        )
        self.btn_db_toggle.pack(side=tk.LEFT, padx=4, pady=2)

        self.db_body = ttk.Frame(bottom)
        self.db_body.pack(fill=tk.BOTH, expand=True)

        ctrl = ttk.Frame(self.db_body)
        ctrl.pack(fill=tk.X, padx=8, pady=6)

        ttk.Button(ctrl, text="刷新", command=self._refresh_db_table).pack(side=tk.LEFT)
        ttk.Button(ctrl, text="删除选中记录", command=self.delete_selected_record).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="将编辑后的 JSON 更新到记录", command=self.update_selected_record_json).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="导出Excel", command=self.export_excel).pack(side=tk.LEFT, padx=6)
        ttk.Button(ctrl, text="清空所有记录", command=self.clear_all_records).pack(side=tk.LEFT, padx=6)

        # 仅显示当前项目 勾选框
        self.var_only_current_project = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            ctrl,
            text="仅显示当前项目",
            variable=self.var_only_current_project,
            command=self._refresh_db_table
        ).pack(side=tk.LEFT, padx=(18, 0))

        self.tree = ttk.Treeview(
            self.db_body,
            columns=("id", "created_at", "project_name", "n_images", "has_uncertain", "json_preview"),
            show="headings",
            height=8
        )
        # 允许多选
        self.tree.configure(selectmode="extended")
        self.tree.heading("id", text="ID")
        self.tree.heading("created_at", text="创建时间")
        self.tree.heading("project_name", text="项目名")
        self.tree.heading("n_images", text="图片数")
        self.tree.heading("has_uncertain", text="不确定")
        self.tree.heading("json_preview", text="JSON预览(截断)")

        self.tree.column("id", width=70, anchor="center")
        self.tree.column("created_at", width=160, anchor="center")
        self.tree.column("project_name", width=180, anchor="w")
        self.tree.column("n_images", width=80, anchor="center")
        self.tree.column("has_uncertain", width=100, anchor="center")
        self.tree.column("json_preview", width=520, anchor="w")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        # 防止 Treeview 抢占布局空间
        self.tree.pack_propagate(False)
        self.tree.bind("<<TreeviewSelect>>", self.on_select_record)
        # Delete / Backspace 删除记录
        self.tree.bind("<Delete>", lambda e: self.delete_selected_record())
        self.tree.bind("<BackSpace>", lambda e: self.delete_selected_record())

        # ---------- 数据库右键菜单 ----------
        self.db_menu = tk.Menu(self, tearoff=0)
        self.db_menu.add_command(
            label="刷新",
            command=self._refresh_db_table
        )
        self.db_menu.add_separator()
        self.db_menu.add_command(
            label="删除记录",
            command=self.delete_selected_record
        )
        self.db_menu.add_command(
            label="将编辑后的JSON更新到记录",
            command=self.update_selected_record_json
        )
        self.db_menu.add_separator()

        self.db_menu.add_command(
            label="导出Excel",
            command=self.export_excel
        )
        self.db_menu.add_command(
            label="清空所有记录",
            command=self.clear_all_records
        )
        # 绑定右键
        self.tree.bind("<Button-3>", self._show_db_menu)

        # 初始化数据库面板高度
        self.after(200, lambda: self.vpaned.sashpos(0, 700))

    # ---------------- Project ops ----------------
    def sync_project_from_ui(self):
        self.project.name = self.var_project_name.get().strip() or "未命名项目"
        self.project.server_url = self.var_server.get().strip() or self.project.server_url
        self.project.model = self.var_model.get().strip() or self.project.model

        self.project.schema = self.schema_tree_to_schema()
        self.project.meta = self.collect_meta()
        self.project.outline_text = ""  # 旧字段保留但不再使用（避免旧逻辑误用）

        self.project.custom_prompt = self.txt_custom_prompt.get("1.0", tk.END).strip()
        self.project.image_paths = list(self.lst_images.get(0, tk.END))
        # self.lst_images.bind("<<ListboxSelect>>", self.on_select_image)

        # last result
        raw = self.txt_raw.get("1.0", tk.END).strip()
        self.project.last_result_text = raw
        obj = try_parse_json(self.txt_json.get("1.0", tk.END).strip())
        self.project.last_result_json = obj or {}

    def apply_project_to_ui(self):
        self.var_project_name.set(self.project.name)
        self.var_server.set(self.project.server_url)
        self.var_model.set(self.project.model)

        self.schema_to_schema_tree(getattr(self.project, "schema", {}) or {})
        self.apply_meta_to_ui(getattr(self.project, "meta", {}) or {})

        self.txt_custom_prompt.delete("1.0", tk.END)
        self.txt_custom_prompt.insert("1.0", self.project.custom_prompt or "")

        self.lst_images.delete(0, tk.END)
        for p in (self.project.image_paths or []):
            self.lst_images.insert(tk.END, p)

        self.txt_raw.delete("1.0", tk.END)
        self.txt_raw.insert("1.0", self.project.last_result_text or "")

        self.txt_json.delete("1.0", tk.END)
        if self.project.last_result_json:
            self.txt_json.insert("1.0", json.dumps(self.project.last_result_json, ensure_ascii=False, indent=2))
        else:
            self.txt_json.insert("1.0", "")

    def new_project(self):
        self.project = Project(image_paths=[], last_result_json={})
        self.project.schema = {}
        self.project.meta = {}
        self.apply_project_to_ui()

        self.apply_project_to_ui()

    def import_project(self):
        path = filedialog.askopenfilename(
            title="导入项目",
            filetypes=[("Project JSON", "*.qproj.json"), ("JSON", "*.json"), ("All", "*.*")]
        )
        if not path:
            return
        try:
            self.project = load_project(path)
            self.apply_project_to_ui()
        except Exception as e:
            messagebox.showerror("导入失败", str(e))

    def export_project(self):
        self.sync_project_from_ui()
        path = filedialog.asksaveasfilename(
            title="导出项目",
            defaultextension=".qproj.json",
            filetypes=[("Project JSON", "*.qproj.json")]
        )
        if not path:
            return
        try:
            save_project(path, self.project)
            messagebox.showinfo("成功", f"已导出：{path}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def rename_current_project(self):
        old_name = (self.project.name or "").strip() or "未命名项目"
        new_name = (self.var_project_name.get() or "").strip()

        if not new_name:
            messagebox.showwarning("提示", "新项目名不能为空")
            return
        if new_name == old_name:
            messagebox.showinfo("提示", "项目名没有变化")
            return

        if not messagebox.askyesno("确认",
                                   f"确定把项目名从「{old_name}」改为「{new_name}」吗？\n\n将同步更新数据库中该项目的所有记录。"):
            return

        try:
            n = self.db.rename_project(old_name, new_name)
            # 同步内存中的项目对象
            self.project.name = new_name
            self.var_project_name.set(new_name)

            self._refresh_db_table()
            messagebox.showinfo("成功", f"已更新项目名。\n受影响记录数：{n}")
        except Exception as e:
            messagebox.showerror("失败", str(e))

    # ---------------- Images ----------------
    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="选择问卷图片（可多选）",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp"), ("All", "*.*")]
        )
        if not paths:
            return

        for p in paths:
            self.lst_images.insert(tk.END, p)

        last = self.lst_images.size() - 1
        if last >= 0:
            self.lst_images.selection_clear(0, tk.END)
            self.lst_images.selection_set(last)
            self.lst_images.see(last)
            self.on_select_image()

    def on_drop_files(self, event):
        """处理拖拽文件或文件夹到图片列表"""
        import os
        import re

        files = self.tk.splitlist(event.data)
        image_files = []

        for f in files:
            f = f.strip("{}")  # 去掉可能的花括号
            if os.path.isdir(f):
                # 如果是文件夹，遍历里面的图片文件
                for name in os.listdir(f):
                    path = os.path.join(f, name)
                    if path.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                        image_files.append(path)
            else:
                # 如果是单个图片文件
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                    image_files.append(f)

        # 自然排序（按数字顺序）
        def natural_key(s):
            return [int(t) if t.isdigit() else t.lower() for t in re.split('([0-9]+)', s)]

        image_files = sorted(image_files, key=natural_key)

        # 插入列表
        for img in image_files:
            self.lst_images.insert(tk.END, img)

        # 选中最后一张并滚动到可见
        last = self.lst_images.size() - 1
        if last >= 0:
            self.lst_images.selection_clear(0, tk.END)
            self.lst_images.selection_set(last)
            self.lst_images.see(last)
            self.on_select_image()

        def natural_key(s):
            return [int(t) if t.isdigit() else t.lower()
                    for t in re.split('([0-9]+)', s)]

        image_files = sorted(image_files, key=natural_key)

        for img in image_files:
            self.lst_images.insert(tk.END, img)

        last = self.lst_images.size() - 1
        if last >= 0:
            self.lst_images.selection_clear(0, tk.END)
            self.lst_images.selection_set(last)
            self.lst_images.see(last)
            self.on_select_image()

    def remove_selected_images(self):
        sel = list(self.lst_images.curselection())
        if not sel:
            return
        for i in reversed(sel):
            self.lst_images.delete(i)

    def _show_image_menu(self, event):
        """图片列表右键菜单"""
        idx = self.lst_images.nearest(event.y)

        if idx >= 0:
            if idx not in self.lst_images.curselection():
                self.lst_images.selection_clear(0, tk.END)
                self.lst_images.selection_set(idx)

        self.image_menu.post(event.x_root, event.y_root)

    def _show_db_menu(self, event):
        """数据库表格右键菜单"""
        item = self.tree.identify_row(event.y)
        if item:
            self.tree.selection_set(item)
        self.db_menu.post(event.x_root, event.y_root)

    def move_image(self, direction: int):
        sel = list(self.lst_images.curselection())
        if len(sel) != 1:
            messagebox.showwarning("提示", "请只选择一张图片进行上移/下移")
            return
        idx = sel[0]
        new_idx = idx + direction
        if new_idx < 0 or new_idx >= self.lst_images.size():
            return
        val = self.lst_images.get(idx)
        self.lst_images.delete(idx)
        self.lst_images.insert(new_idx, val)
        self.lst_images.selection_set(new_idx)

    # ---------------- Prompt ----------------



    def generate_prompt(self):
        schema = self.schema_tree_to_schema()
        meta = self.collect_meta()

        custom = self.txt_custom_prompt.get("1.0", tk.END).strip()
        final = build_prompt_from_schema(schema=schema, meta=meta, custom_base_prompt=custom)

        self.txt_final_prompt.delete("1.0", tk.END)
        self.txt_final_prompt.insert("1.0", final)

    # ---------------- Recognize ----------------
    def run_recognize(self):
        image_paths = list(self.lst_images.get(0, tk.END))
        if not image_paths:
            messagebox.showwarning("提示", "请先添加至少一张问卷图片")
            return

        prompt = self.txt_final_prompt.get("1.0", tk.END).strip()
        if not prompt:
            prompt = DEFAULT_PROMPT

        base_url = self.var_server.get().strip()
        model = self.var_model.get().strip()

        try:
            resp = call_vision_chat_completions(
                base_url=base_url,
                prompt=prompt,
                image_paths=image_paths,
                model=model,
                max_tokens=1024,
                temperature=0.1,
                timeout_sec=180,
            )
            text = extract_assistant_text(resp)
            self.txt_raw.delete("1.0", tk.END)
            self.txt_raw.insert("1.0", text)

            obj = try_parse_json(text)
            self.txt_json.delete("1.0", tk.END)

            if obj is None:
                self.txt_json.insert("1.0", "【解析失败】模型输出不是合法JSON。你可以手动修正后再入库。\n\n" + text)
            else:
                schema = extract_schema_from_prompt(prompt)  # prompt 是你这次发送给模型的最终prompt变量
                if schema and isinstance(schema, dict):
                    obj = align_to_schema(schema, obj)
                self.txt_json.insert("1.0", json.dumps(obj, ensure_ascii=False, indent=2))

        except Exception as e:
            messagebox.showerror("识别失败", str(e))

    # ---------------- DB ----------------
    def add_to_db(self):
        self.sync_project_from_ui()

        obj = try_parse_json(self.txt_json.get("1.0", tk.END).strip())
        if obj is None:
            messagebox.showwarning("提示", "当前 JSON 不合法，无法入库。请先修正。")
            return

        prompt_now = self.txt_final_prompt.get("1.0", tk.END).strip()
        schema = extract_schema_from_prompt(prompt_now)
        if schema and isinstance(schema, dict):
            obj = align_to_schema(schema, obj)

        rid = self.db.add_record(
            project_name=self.project.name,
            image_paths=self.project.image_paths or [],
            prompt=self.txt_final_prompt.get("1.0", tk.END).strip(),
            result_obj=obj,
        )
        messagebox.showinfo("成功", f"已加入数据库，记录ID={rid}")
        self._refresh_db_table()

    def clear_all_records(self):
        if not messagebox.askyesno("危险操作", "确定要清空【所有】数据库记录吗？此操作不可恢复。"):
            return
        # 二次确认，避免误点
        if not messagebox.askyesno("再次确认", "真的要清空吗？建议先导出Excel备份。"):
            return
        n = self.db.clear_all_records()
        self._refresh_db_table()
        messagebox.showinfo("完成", f"已清空记录数：{n}")

    def _refresh_db_table(self):
        for i in self.tree.get_children():
            self.tree.delete(i)
        # 勾选“仅显示当前项目”时按项目过滤
        if hasattr(self, "var_only_current_project") and self.var_only_current_project.get():
            project_name = (self.var_project_name.get() or "").strip() or "未命名项目"
            rows = self.db.list_records(project_name=project_name)
        else:
            rows = self.db.list_records()

        for r in rows:
            # 图片数
            try:
                img_paths = json.loads(r["image_paths"]) if r["image_paths"] else []
                n_images = len(img_paths)
            except Exception:
                n_images = 0

            # JSON预览 + uncertain
            has_uncertain = ""
            preview = ""
            try:
                obj = json.loads(r["result_json"]) if r["result_json"] else {}
                has_uncertain = "是" if isinstance(obj, dict) and obj.get("_uncertain") else ""
                # 生成一段短预览（去掉换行，截断）
                preview = json.dumps(obj, ensure_ascii=False)
                preview = preview.replace("\n", " ").replace("\r", " ")
                if len(preview) > 180:
                    preview = preview[:180] + "…"
            except Exception:
                preview = "(JSON解析失败)"
                has_uncertain = ""

            self.tree.insert(
                "",
                tk.END,
                values=(r["id"], r["created_at"], r["project_name"], n_images, has_uncertain, preview)
            )
        self.var_db_count.set(f"▾ 数据库 ({len(rows)})")

    def get_selected_record_id(self):
        sel = self.tree.selection()
        if not sel:
            return None
        item = self.tree.item(sel[0])
        rid = item["values"][0]
        return int(rid)

    def on_select_record(self, _evt):
        rid = self.get_selected_record_id()
        if not rid:
            return
        meta, result = self.db.get_record(rid)
        # show in right panel
        self.txt_json.delete("1.0", tk.END)
        self.txt_json.insert("1.0", json.dumps(result, ensure_ascii=False, indent=2))

    def delete_selected_record(self):
        rid = self.get_selected_record_id()
        if not rid:
            return
        if not messagebox.askyesno("确认", f"确定删除记录 ID={rid} 吗？"):
            return
        self.db.delete_record(rid)
        self._refresh_db_table()

    def update_selected_record_json(self):
        rid = self.get_selected_record_id()
        if not rid:
            messagebox.showwarning("提示", "请先在表格中选择一条记录")
            return
        obj = try_parse_json(self.txt_json.get("1.0", tk.END).strip())
        if obj is None:
            messagebox.showwarning("提示", "当前 JSON 不合法，无法更新。")
            return
        self.db.update_result_json(rid, obj)
        messagebox.showinfo("成功", f"已更新记录 ID={rid}")

    def export_excel(self):
        rows = self.db.list_records()
        if not rows:
            messagebox.showwarning("提示", "数据库为空")
            return

        out = filedialog.asksaveasfilename(
            title="导出Excel",
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx")]
        )
        if not out:
            return

        payload = []
        for r in rows:
            meta = dict(r)
            try:
                result = json.loads(r["result_json"]) if r["result_json"] else {}
            except Exception:
                result = {}
            payload.append((meta, result))

        try:
            export_records_to_excel(payload, out)
            messagebox.showinfo("成功", f"已导出：{out}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def on_select_image(self, _evt=None):
        """列表选中变化时，预览第一张选中的图片"""
        sel = list(self.lst_images.curselection())
        if not sel:
            self.preview_label.configure(image="", text="未选择图片")
            self._preview_photo = None
            self._current_image_path = None  # 新增：记录当前图片路径
            return

        path = self.lst_images.get(sel[0])
        self._current_image_path = path  # 新增
        self.show_preview(path)

    def show_preview(self, path: str):
        """加载并缩放图片到预览框"""
        if not path:
            return
        try:
            img = Image.open(path)
            img = img.convert("RGB")

            # 使用 Label 当前大小进行缩放
            w = max(200, self.preview_label.winfo_width())
            h = max(200, self.preview_label.winfo_height())

            # Pillow 10+ 推荐使用 Resampling.LANCZOS
            img.thumbnail((w, h), Image.Resampling.LANCZOS)

            photo = ImageTk.PhotoImage(img)
            self._preview_photo = photo  # 保存引用
            self.preview_label.configure(image=photo, text="")

        except Exception as e:
            self.preview_label.configure(image="", text=f"预览失败：{e}")
            self._preview_photo = None

    def open_selected_image(self):
        """用系统默认程序打开当前选中的图片"""
        sel = list(self.lst_images.curselection())
        if not sel:
            messagebox.showwarning("提示", "请先选择一张图片")
            return
        path = self.lst_images.get(sel[0])

        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except Exception as e:
            messagebox.showerror("打开失败", str(e))

    def collect_meta(self) -> dict:
        meta = {}

        pages = (self.var_pages.get() or "").strip()
        scale = (self.var_scale.get() or "").strip()
        if pages:
            meta["页数"] = pages
        if scale:
            meta["量表范围"] = scale

        modes = []
        if self.var_answer_mode_circle.get(): modes.append("画圈")
        if self.var_answer_mode_tick.get():   modes.append("打勾")
        if self.var_answer_mode_fill.get():   modes.append("涂黑")
        if self.var_answer_mode_hand.get():   modes.append("手写")

        other = (self.var_answer_other.get() or "").strip() if self.var_answer_other_on.get() else ""
        extra = (self.var_answer_extra.get() or "").strip()

        if modes or other or extra:
            parts = []
            if modes: parts.append("/".join(modes))
            if other: parts.append(f"其它：{other}")
            if extra: parts.append(f"补充：{extra}")
            meta["填答方式"] = "；".join(parts)

        return meta

    def schema_tree_to_schema(self) -> dict:
        schema = {}
        # 根节点下：章节；章节下：字段
        for sec_id in self.schema_tree.get_children(""):
            sec_name = self.schema_tree.item(sec_id, "text")
            schema.setdefault(sec_name, {})
            for field_id in self.schema_tree.get_children(sec_id):
                field_name = self.schema_tree.item(field_id, "text")
                schema[sec_name][field_name] = ""
        return schema

    def add_section(self):
        name = self.simple_input("新增章节", "请输入章节名称（例如：一、基本信息）")
        if not name:
            return
        self.schema_tree.insert("", tk.END, text=name.strip(), open=True)

    def add_field(self):
        sel = self.schema_tree.selection()
        if not sel:
            tk.messagebox.showwarning("提示", "请先在左侧结构树中选择一个章节，再新增字段")
            return
        node = sel[0]
        # 如果选的是字段，则取父章节
        parent = self.schema_tree.parent(node)
        sec_node = node if parent == "" else parent

        sec_name = self.schema_tree.item(sec_node, "text")
        field = self.simple_input("新增字段", f"请输入字段名称（将归入：{sec_name}）")
        if not field:
            return
        self.schema_tree.insert(sec_node, tk.END, text=field.strip())

    def delete_schema_node(self):
        sel = self.schema_tree.selection()
        if not sel:
            return
        for node in sel:
            self.schema_tree.delete(node)

    def import_schema_example(self):
        # 清空
        for node in self.schema_tree.get_children(""):
            self.schema_tree.delete(node)
        # 示例
        sec1 = self.schema_tree.insert("", tk.END, text="一、基本信息", open=True)
        self.schema_tree.insert(sec1, tk.END, text="您的性别")
        self.schema_tree.insert(sec1, tk.END, text="您的年龄")

        sec2 = self.schema_tree.insert("", tk.END, text="二、问卷 (评分 0-4 分)", open=True)
        self.schema_tree.insert(sec2, tk.END, text="我能适应变化")
        self.schema_tree.insert(sec2, tk.END, text="我有亲密、安全的关系")

    def simple_input(self, title: str, prompt: str) -> str | None:
        # 简单输入对话框（不依赖额外库）
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        win.grab_set()

        ttk.Label(win, text=prompt).pack(padx=10, pady=(10, 6), anchor="w")
        var = tk.StringVar()
        ent = ttk.Entry(win, textvariable=var, width=40)
        ent.pack(padx=10, pady=(0, 10))
        ent.focus_set()

        out = {"v": None}

        def ok():
            out["v"] = var.get().strip()
            win.destroy()

        def cancel():
            win.destroy()

        btns = ttk.Frame(win)
        btns.pack(padx=10, pady=(0, 10), fill=tk.X)
        ttk.Button(btns, text="确定", command=ok).pack(side=tk.LEFT)
        ttk.Button(btns, text="取消", command=cancel).pack(side=tk.LEFT, padx=6)

        self.wait_window(win)
        return out["v"]

    def _toggle_other_entry(self):
        if getattr(self, "var_answer_other_on", None) and self.var_answer_other_on.get():
            self.ent_answer_other.configure(state="normal")
        else:
            self.ent_answer_other.configure(state="disabled")
            self.var_answer_other.set("")

    def schema_to_schema_tree(self, schema: dict):
        # 清空树
        for node in self.schema_tree.get_children(""):
            self.schema_tree.delete(node)
        if not schema:
            return
        # 章节 -> 字段
        for sec, fields in schema.items():
            sec_id = self.schema_tree.insert("", tk.END, text=str(sec), open=True)
            if isinstance(fields, dict):
                for k in fields.keys():
                    self.schema_tree.insert(sec_id, tk.END, text=str(k))

    def meta_from_ui(self) -> dict:
        return self.collect_meta()

    def apply_meta_to_ui(self, meta: dict):
        meta = meta or {}
        self.var_pages.set(str(meta.get("页数", "")) if meta.get("页数") is not None else "")
        self.var_scale.set(str(meta.get("量表范围", "")) if meta.get("量表范围") is not None else "")

        # 填答方式：这里只做“最佳努力”恢复（因为你现在是合成字符串）
        # 你保存时会把 modes/other/extra 合并成一行，我们从字符串里反解析
        ans = str(meta.get("填答方式", "") or "")
        self.var_answer_mode_circle.set("画圈" in ans)
        self.var_answer_mode_tick.set("打勾" in ans)
        self.var_answer_mode_fill.set("涂黑" in ans)
        self.var_answer_mode_hand.set("手写" in ans)

        # 其它
        if "其它：" in ans:
            self.var_answer_other_on.set(True)
            self._toggle_other_entry()
            self.var_answer_other.set(ans.split("其它：", 1)[1].split("；", 1)[0].strip())
        else:
            self.var_answer_other_on.set(False)
            self._toggle_other_entry()

        # 追加描述
        if "补充：" in ans:
            self.var_answer_extra.set(ans.split("补充：", 1)[1].strip())
        else:
            self.var_answer_extra.set("")

    # 新增函数
    def toggle_db_panel(self):
        """折叠/展开数据库面板"""

        folded = self.var_db_fold.get()

        if not folded:
            # 折叠
            self.db_body.pack_forget()
            self.btn_db_toggle.configure(text="▸ 数据库")
            self.var_db_fold.set(True)

        else:
            # 展开
            self.db_body.pack(fill=tk.BOTH, expand=True)
            self.btn_db_toggle.configure(text="▾ 数据库")
            self.var_db_fold.set(False)

if __name__ == "__main__":
    App().mainloop()
