# GENAI: Gemini and Claude for UI implementation (pretty much whole file)
# Gemini - base code for GUI layout, widgets, and event handling (from previous tasks)
# Claude - adaptation for task 8: choice of the descriptors for PCA (checkboxes), PCA scatter plot with the
#          real categories, K-means in the PCA space with centroids and the cluster x category table,
#          explained variance and loadings, comparison of feature sets, tables of the input features and
#          of the PCA results with CSV export
#
# The GUI only calls the analysis functions and draws the results. All analysis is done in:
#   dataset.py      - load_dataset              mask_preparation.py - compute_mask (preview of the masks)
#   features.py     - build_feature_table       pca_analysis.py     - prepare_features, perform_pca, build_pca_table
#   clustering.py   - run_kmeans

import os
import traceback
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from mask_preparation import compute_mask
from dataset import load_dataset
from features import build_feature_table
from pca_analysis import NOT_FEATURES, prepare_features, perform_pca, build_pca_table
from clustering import run_kmeans

VIEW_IMAGES = "1. Images and masks"
VIEW_EXAMPLES = "2. Example objects"
VIEW_PCA = "3. PCA (real categories)"
VIEW_KMEANS = "4. K-means in the PCA space"
VIEW_VARIANCE = "5. Variance and loadings"
VIEW_SETS = "6. Comparison of feature sets"
VIEWS = [VIEW_IMAGES, VIEW_EXAMPLES, VIEW_PCA, VIEW_KMEANS, VIEW_VARIANCE, VIEW_SETS]
VIEWS_WITHOUT_PCA = (VIEW_IMAGES, VIEW_EXAMPLES, VIEW_SETS)

OBJECTS_DARKER, OBJECTS_BRIGHTER = "darker", "brighter"
THRESHOLD_OTSU, THRESHOLD_FIXED = "Otsu", "Fixed"

DEFAULT_FEATURES = ["area", "circularity", "contrast", "homogeneity"]
FEATURE_SETS = [
    ("default 4", DEFAULT_FEATURES),
    ("geometry", ["area", "perimeter", "aspect_ratio", "circularity", "rectangularity"]),
    ("texture", ["contrast", "homogeneity", "energy", "correlation"]),
    ("8 from the task text", ["area", "perimeter", "aspect_ratio", "circularity",
                              "contrast", "homogeneity", "energy", "correlation"]),
]

# categories and clusters are never told apart by color alone: markers for categories, numbers on the centroids
CATEGORY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CATEGORY_MARKERS = ["o", "^", "s", "D"]
CLUSTER_COLORS = ["#6250d6", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#2a78d6", "#eb6834", "#e34948"]
MAX_K = len(CLUSTER_COLORS)
TABLE_TAG_COLORS = ["#e8f1fa", "#fdeee6", "#e6f6ef", "#fdf4dc"]
INK, GRID = "#52514e", "#e1e0d9"
EXAMPLES_PER_CATEGORY = 6


class PcaClusteringGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("PCA and Clustering of Objects")
        self.root.geometry("1400x950")

        # --- Application state ---
        self.folder = None
        self.images = []            # [(file name, rgb, mask, number of objects, t)]
        self.objects = []
        self.df = None              # feature table
        self.categories = []
        self.feature_vars = {}      # descriptor -> BooleanVar (checkbox)
        self.pca = None             # dict: features, table, variance, loadings
        self.kmeans = None          # dict: k, clusters, centroids, comparison, ari
        self.problem = ""           # why PCA / K-means could not be computed
        self.hover = None           # (axes, annotation) of the current scatter plot

        # --- 1. Control panel ---
        control = tk.LabelFrame(root, text="Control Panel", padx=10, pady=8)
        control.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 4))
        tk.Button(control, text="Load dataset folder", command=self.choose_folder).pack(side=tk.LEFT, padx=5)
        tk.Button(control, text="Process dataset", command=self.process_dataset,
                  bg="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(control, text="Export current table (CSV)", command=self.export_csv).pack(side=tk.LEFT, padx=5)
        self.folder_var = tk.StringVar(value="Dataset: -")
        tk.Label(control, textvariable=self.folder_var, fg="#555").pack(side=tk.LEFT, padx=10)
        tk.Label(control, text="View:").pack(side=tk.LEFT, padx=(10, 2))
        self.view_var = tk.StringVar(value=VIEW_IMAGES)
        view_box = ttk.Combobox(control, textvariable=self.view_var, state="readonly", width=30, values=VIEWS)
        view_box.pack(side=tk.LEFT, padx=5)
        view_box.bind("<<ComboboxSelected>>", lambda event: self.draw_view())
        self.ids_var = tk.BooleanVar(value=True)
        tk.Checkbutton(control, text="Show object ids", variable=self.ids_var,
                       command=self.draw_view).pack(side=tk.LEFT, padx=10)

        # --- 2. Parameters: mask and K ---
        params = tk.Frame(root)
        params.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)
        mask_frame = tk.LabelFrame(params, text="Mask (click 'Process dataset' after a change)", padx=5, pady=3)
        mask_frame.pack(side=tk.LEFT)
        self.channel_var = tk.StringVar(value="Gray")
        self.objects_var = tk.StringVar(value=OBJECTS_DARKER)
        self.add_combobox(mask_frame, "Channel:", self.channel_var, ["Gray", "Blue"])
        self.add_combobox(mask_frame, "Objects:", self.objects_var, [OBJECTS_DARKER, OBJECTS_BRIGHTER])
        self.threshold_method_var = tk.StringVar(value=THRESHOLD_FIXED)
        self.threshold_box = self.add_combobox(mask_frame, "Threshold:", self.threshold_method_var,
                                               [THRESHOLD_OTSU, THRESHOLD_FIXED])
        self.threshold_box.bind("<<ComboboxSelected>>", lambda event: self.update_threshold_params())
        self.threshold_params = tk.Frame(mask_frame)
        self.threshold_value_var = tk.IntVar(value=250)
        self.add_spinbox(self.threshold_params, "t:", self.threshold_value_var, 0, 255, 1)
        self.update_threshold_params()
        self.se_size_var = tk.IntVar(value=3)
        self.add_spinbox(mask_frame, "Cleaning SE (0 = off):", self.se_size_var, 0, 51, 1)

        k_frame = tk.LabelFrame(params, text="K-means", padx=5, pady=3)
        k_frame.pack(side=tk.LEFT, padx=10)
        self.k_var = tk.IntVar(value=2)
        tk.Label(k_frame, text="K:").pack(side=tk.LEFT)
        k_box = tk.Spinbox(k_frame, from_=1, to=MAX_K, textvariable=self.k_var, width=4, command=self.update_analysis)
        k_box.pack(side=tk.LEFT, padx=5)
        k_box.bind("<Return>", lambda event: self.update_analysis())

        # --- 3. Descriptors for PCA (checkboxes are created after the dataset is processed) ---
        self.features_frame = tk.LabelFrame(root, text="Descriptors used in PCA (at least 3)", padx=5, pady=3)
        self.features_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)
        tk.Label(self.features_frame, text="Process the dataset first", fg="#555").pack(side=tk.LEFT)

        # --- 4. Status bar (packed before the main area, so it is never pushed out of the window) ---
        self.status_var = tk.StringVar(value="Ready. Load a dataset folder (images + labels.csv).")
        tk.Label(root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W,
                 padx=5, pady=3).pack(side=tk.BOTTOM, fill=tk.X)

        # --- 5. Figure and tables ---
        main = tk.Frame(root)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=4)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=3, uniform="row")
        main.grid_rowconfigure(1, weight=1, uniform="row")
        figure_frame = tk.LabelFrame(main, text="Results")
        figure_frame.grid(row=0, column=0, sticky="nsew")
        self.figure = Figure(figsize=(4, 3), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=figure_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)

        self.tabs = ttk.Notebook(main)
        self.tabs.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self.feature_tree = self.add_table("Input features (selected descriptors)")
        self.pca_tree = self.add_table("PCA results")

        default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
        if os.path.isfile(os.path.join(default, "labels.csv")):
            self.set_folder(default)

    # ------------------------------------------------------------------
    # Small widget helpers
    # ------------------------------------------------------------------
    def add_combobox(self, parent, label, variable, values):
        tk.Label(parent, text=label).pack(side=tk.LEFT, padx=(5, 2))
        box = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=7)
        box.pack(side=tk.LEFT, padx=(0, 8))
        return box

    def add_spinbox(self, parent, label, variable, from_, to, increment):
        tk.Label(parent, text=label).pack(side=tk.LEFT, padx=(5, 2))
        tk.Spinbox(parent, from_=from_, to=to, increment=increment, textvariable=variable,
                   width=5).pack(side=tk.LEFT, padx=(0, 8))

    def add_table(self, title):
        frame = tk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        tree = ttk.Treeview(frame, show="headings", height=5)
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree.sort_state = (None, False)
        return tree

    def update_threshold_params(self):
        self.threshold_params.pack_forget()
        if self.threshold_method_var.get() == THRESHOLD_FIXED:
            self.threshold_params.pack(side=tk.LEFT, after=self.threshold_box)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    def choose_folder(self):
        folder = filedialog.askdirectory(title="Dataset folder (images + labels.csv)")
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        self.folder = folder
        self.folder_var.set(f"Dataset: {os.path.basename(folder)}")
        self.status_var.set(f"Dataset folder: {folder} - click 'Process dataset'")

    def read_mask_params(self):
        se_size = int(self.se_size_var.get())
        if se_size != 0 and (se_size < 3 or se_size % 2 == 0):
            raise ValueError("Cleaning SE size must be 0 (no morphology) or an odd integer >= 3.")
        threshold = None
        if self.threshold_method_var.get() == THRESHOLD_FIXED:
            threshold = int(self.threshold_value_var.get())
            if not 0 <= threshold <= 255:
                raise ValueError("Threshold t must be between 0 and 255.")
        return {"channel": self.channel_var.get(), "dark_objects": self.objects_var.get() == OBJECTS_DARKER,
                "background": "None", "background_param": None, "se_size": se_size, "threshold": threshold}

    def process_dataset(self):
        if self.folder is None:
            self.status_var.set("Choose the dataset folder first.")
            return
        self.status_var.set("Processing the dataset...")
        self.root.update_idletasks()
        try:
            mask_params = self.read_mask_params()
            objects = load_dataset(self.folder, os.path.join(self.folder, "labels.csv"), mask_params)
            df = build_feature_table(objects)
            images = self.preview_images(mask_params, objects)
        except Exception as e:
            # the previous results stay on the screen
            traceback.print_exc()
            self.status_var.set(f"Dataset not processed - {type(e).__name__}: {e}")
            return
        self.objects, self.df, self.images = objects, df, images
        self.categories = sorted(df["category"].unique())
        self.create_checkboxes()
        self.update_analysis()
        if not self.problem:
            counts = ", ".join(f"{c}: {(df['category'] == c).sum()}" for c in self.categories)
            self.status_var.set(f"{len(images)} images, {len(df)} objects ({counts})")

    def preview_images(self, mask_params, objects):
        """Whole images with their masks; object counts come from load_dataset (labeling is not repeated)."""
        images = []
        for name in sorted(os.listdir(self.folder)):
            if name.lower().endswith((".jpg", ".png")):
                rgb = np.array(Image.open(os.path.join(self.folder, name)).convert("RGB"))
                mask, t = compute_mask(rgb, **mask_params)
                images.append((name, rgb, mask, sum(o["file"] == name for o in objects), t))
        return images

    # ------------------------------------------------------------------
    # Choice of the descriptors
    # ------------------------------------------------------------------
    def create_checkboxes(self):
        previous = {name: var.get() for name, var in self.feature_vars.items()}
        for widget in self.features_frame.winfo_children():
            widget.destroy()
        self.feature_vars = {}
        for name in [c for c in self.df.columns if c not in NOT_FEATURES]:
            var = tk.BooleanVar(value=previous.get(name, name in DEFAULT_FEATURES))
            self.feature_vars[name] = var
            tk.Checkbutton(self.features_frame, text=name, variable=var,
                           command=self.update_analysis).pack(side=tk.LEFT)
        for text, value in (("All", True), ("None", False)):
            tk.Button(self.features_frame, text=text,
                      command=lambda v=value: self.set_all_features(v)).pack(side=tk.RIGHT, padx=2)

    def set_all_features(self, value):
        for var in self.feature_vars.values():
            var.set(value)
        self.update_analysis()

    def selected_features(self):
        return [name for name, var in self.feature_vars.items() if var.get()]

    def read_k(self):
        limit = min(MAX_K, len(self.df))
        try:
            k = int(self.k_var.get())
        except (ValueError, tk.TclError):
            k = 0
        if not 1 <= k <= limit:
            raise ValueError(f"K must be an integer between 1 and {limit}.")
        return k

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def update_analysis(self):
        """Descriptors -> PCA -> K-means. The old results are cleared first, so they are never shown
        together with new parameters."""
        if self.df is None:
            return
        self.pca, self.kmeans, self.problem = None, None, ""
        try:
            features = self.selected_features()
            scores, variance, loadings = perform_pca(prepare_features(self.df, features))
            self.pca = {"features": features, "table": build_pca_table(self.df, scores),
                        "variance": variance, "loadings": loadings}
            k = self.read_k()
            clusters, centroids, comparison, ari = run_kmeans(self.pca["table"], k)
            self.kmeans = {"k": k, "clusters": clusters, "centroids": centroids,
                           "comparison": comparison, "ari": ari}
        except ValueError as e:
            self.problem = str(e)
        except Exception as e:
            traceback.print_exc()
            self.problem = f"{type(e).__name__}: {e} (traceback in the console)"
        self.fill_tables()
        self.draw_view()

    @staticmethod
    def agreement(comparison):
        return int(comparison.max(axis=1).sum())

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw_view(self):
        self.figure.clear()
        self.hover = None
        view = self.view_var.get()
        try:
            if self.df is None:
                self.message("Load a dataset folder and click 'Process dataset'")
            elif (self.pca is None and view not in VIEWS_WITHOUT_PCA) or (self.kmeans is None and view == VIEW_KMEANS):
                self.message(self.problem)
            else:
                {VIEW_IMAGES: self.view_images, VIEW_EXAMPLES: self.view_examples, VIEW_PCA: self.view_pca,
                 VIEW_KMEANS: self.view_kmeans, VIEW_VARIANCE: self.view_variance, VIEW_SETS: self.view_sets}[view]()
            if self.problem:
                self.status_var.set(self.problem)
        except Exception as e:
            traceback.print_exc()
            self.status_var.set(f"Error while drawing: {type(e).__name__}: {e} (traceback in the console)")
        self.canvas.draw_idle()

    def message(self, text):
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, text, ha="center", va="center")
        ax.axis("off")

    def category_style(self, category):
        i = self.categories.index(category)
        return CATEGORY_COLORS[i % len(CATEGORY_COLORS)], CATEGORY_MARKERS[i % len(CATEGORY_MARKERS)]

    @staticmethod
    def style_axes(ax):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK)

    def view_images(self):
        axes = self.figure.subplots(2, len(self.images), squeeze=False)
        for col, (name, rgb, mask, n, t) in enumerate(self.images):
            axes[0][col].imshow(rgb)
            axes[0][col].set_title(name, fontsize=9)
            axes[1][col].imshow(mask, cmap="gray")
            axes[1][col].set_title(f"mask: t = {t}, {n} objects with a category", fontsize=9)
        for ax in axes.ravel():
            ax.axis("off")
        self.status_var.set("Images and the masks used to extract the objects")

    def view_examples(self):
        axes = self.figure.subplots(2 * len(self.categories), EXAMPLES_PER_CATEGORY, squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for row, category in enumerate(self.categories):
            examples = [o for o in self.objects if o["category"] == category][:EXAMPLES_PER_CATEGORY]
            for col, obj in enumerate(examples):
                # pixels outside the mask are shown white (neighbours in the margin are not analysed)
                axes[2 * row][col].imshow(np.where(obj["mask"][..., None], obj["image"], 255).astype(np.uint8))
                axes[2 * row][col].set_title(f"#{obj['id']} {category}", fontsize=8)
                axes[2 * row + 1][col].imshow(obj["mask"], cmap="gray")
        self.status_var.set(f"First {EXAMPLES_PER_CATEGORY} objects of every category with their masks")

    def scatter_axes(self, ax, title):
        table, v = self.pca["table"], self.pca["variance"] * 100
        if self.ids_var.get():
            for i, x, y in zip(table["id"], table["PC1"], table["PC2"]):
                ax.annotate(str(i), (x, y), fontsize=6, color=INK, xytext=(5, 3), textcoords="offset points")
        ax.set_xlabel(f"PC1 ({v[0]:.1f}% of the variance)")
        ax.set_ylabel(f"PC2 ({v[1]:.1f}% of the variance)")
        # the same unit on both axes: distances on the plot are the distances used by K-means
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title, fontsize=10)
        self.style_axes(ax)
        note = ax.annotate("", (0, 0), xytext=(10, 10), textcoords="offset points", fontsize=8, zorder=10,
                           bbox={"boxstyle": "round", "fc": "white", "ec": INK}, visible=False)
        note.set_in_layout(False)
        self.hover = (ax, note)

    def on_hover(self, event):
        if self.hover is None:
            return
        ax, note = self.hover
        visible = False
        if event.inaxes is ax:
            table = self.pca["table"]
            pixels = ax.transData.transform(table[["PC1", "PC2"]].to_numpy())
            distance = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
            i = int(distance.argmin())
            if distance[i] < 12:
                row = table.iloc[i]
                text = f"#{row['id']} {row['category']} ({row['file']})\nPC1 = {row['PC1']:.2f}, PC2 = {row['PC2']:.2f}"
                if self.kmeans is not None:
                    text += f"\ncluster {self.kmeans['clusters'][i]}"
                note.xy = (row["PC1"], row["PC2"])
                note.set_text(text)
                visible = True
        if visible or note.get_visible():
            note.set_visible(visible)
            self.canvas.draw_idle()

    def view_pca(self):
        ax = self.figure.add_subplot(111)
        table, v = self.pca["table"], self.pca["variance"] * 100
        for c in self.categories:
            part = table[table["category"] == c]
            color, marker = self.category_style(c)
            ax.scatter(part["PC1"], part["PC2"], color=color, marker=marker, s=55, edgecolor="white",
                       linewidth=1, label=f"{c} ({len(part)})")
        self.scatter_axes(ax, "Objects in the PCA space - real categories\n" + ", ".join(self.pca["features"]))
        ax.legend(fontsize=9)
        self.status_var.set(f"PCA of {len(self.pca['features'])} descriptors: PC1 {v[0]:.1f}% + PC2 {v[1]:.1f}% "
                            f"= {v.sum():.1f}% of the variance")

    def view_kmeans(self):
        table, km = self.pca["table"], self.kmeans
        ax, ax_table = self.figure.subplots(1, 2, width_ratios=[3, 1])
        handles = []
        for i in range(km["k"]):
            for c in self.categories:
                part = table[(km["clusters"] == i) & (table["category"] == c).to_numpy()]
                ax.scatter(part["PC1"], part["PC2"], color=CLUSTER_COLORS[i], marker=self.category_style(c)[1],
                           s=55, edgecolor="white", linewidth=1)
            x, y = km["centroids"][i]
            ax.scatter(x, y, color=CLUSTER_COLORS[i], marker="X", s=280, edgecolor="black", linewidth=1.3, zorder=5)
            ax.annotate(f"C{i}", (x, y), xytext=(12, 8), textcoords="offset points", weight="bold", zorder=6,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
            handles.append(Line2D([], [], marker="o", linestyle="", color=CLUSTER_COLORS[i], label=f"cluster {i}"))
        handles += [Line2D([], [], marker=self.category_style(c)[1], linestyle="", color="white",
                           markeredgecolor="black", label=f"category: {c}") for c in self.categories]
        handles.append(Line2D([], [], marker="X", linestyle="", color="gray", markeredgecolor="black",
                              markersize=11, label="centroid"))
        self.scatter_axes(ax, f"K-means on PC1 and PC2, K = {km['k']}\ncolors = clusters, markers = real categories")
        ax.legend(handles=handles, fontsize=8)

        comparison, n = km["comparison"], len(table)
        ax_table.axis("off")
        grid = ax_table.table(cellText=comparison.to_numpy().astype(str).tolist(),
                              rowLabels=[f"cluster {i}" for i in comparison.index],
                              colLabels=list(comparison.columns), loc="center")
        grid.scale(1, 1.6)
        ax_table.set_title(f"objects: cluster x category\nARI = {km['ari']:.3f}", fontsize=10)
        baseline = int(table["category"].value_counts().max())
        matched = self.agreement(comparison)
        self.status_var.set(f"K = {km['k']}: ARI = {km['ari']:.3f} (0 = random, 1 = perfect); {matched}/{n} "
                            f"({100 * matched / n:.0f}%) objects in a cluster dominated by their category "
                            f"(baseline, one group: {100 * baseline / n:.0f}%)")

    def view_variance(self):
        v, loadings, features = self.pca["variance"] * 100, self.pca["loadings"], self.pca["features"]
        ax, ax_load = self.figure.subplots(1, 2, width_ratios=[1, 2.5])
        bars = ax.bar(["PC1", "PC2", "PC1 + PC2"], [v[0], v[1], v.sum()], width=0.55,
                      color=["#2a78d6", "#eb6834", "#898781"])
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_ylim(0, 110)
        ax.set_ylabel("explained variance [%]")
        ax.set_title("Explained variance", fontsize=10)
        self.style_axes(ax)
        y = np.arange(len(features))
        ax_load.barh(y - 0.19, loadings[:, 0], height=0.34, color="#2a78d6", label="PC1")
        ax_load.barh(y + 0.19, loadings[:, 1], height=0.34, color="#eb6834", label="PC2")
        ax_load.set_yticks(y, features)
        ax_load.invert_yaxis()
        ax_load.axvline(0, color=INK, linewidth=0.8)
        ax_load.set_xlim(-1.05, 1.05)
        ax_load.set_title("Loadings: weight of every descriptor in PC1 and PC2\n"
                          "(far from 0 = important, sign = direction)", fontsize=10)
        self.style_axes(ax_load)
        ax_load.legend(fontsize=9)
        self.status_var.set(f"PC1 {v[0]:.1f}% + PC2 {v[1]:.1f}% = {v.sum():.1f}% of the variance, "
                            f"{100 - v.sum():.1f}% is lost in the 2D representation")

    def view_sets(self):
        try:
            k = self.read_k()
        except ValueError as e:
            self.message(str(e))
            return
        available = list(self.feature_vars)
        sets = [("selected now", self.selected_features())]
        sets += [(name, [f for f in features if f in available]) for name, features in FEATURE_SETS]
        sets.append(("all descriptors", available))
        rows = []
        for name, features in sets:
            try:
                scores, v, _ = perform_pca(prepare_features(self.df, features))
                _, _, comparison, ari = run_kmeans(build_pca_table(self.df, scores), k)
                rows.append([name, str(len(features)), f"{100 * v[0]:.1f}%", f"{100 * v[1]:.1f}%",
                             f"{100 * v.sum():.1f}%", f"{self.agreement(comparison)}/{len(self.df)}", f"{ari:.3f}"])
            except ValueError:
                rows.append([name, str(len(features)), "-", "-", "-", "-", "-"])
        ax = self.figure.add_subplot(111)
        ax.axis("off")
        grid = ax.table(cellText=rows, colLabels=["feature set", "descriptors", "PC1", "PC2", "PC1 + PC2",
                                                  "dominant category", "ARI"],
                        loc="center", cellLoc="center", colWidths=[0.26, 0.11, 0.11, 0.11, 0.12, 0.17, 0.1])
        grid.auto_set_font_size(False)
        grid.set_fontsize(10)
        grid.scale(1, 1.8)
        ax.set_title(f"Feature sets: explained variance and K-means result (K = {k})", fontsize=11)
        baseline = int(self.df["category"].value_counts().max())
        self.status_var.set(f"'dominant category' of {baseline}/{len(self.df)} = one group for everything (baseline); "
                            "high variance does not guarantee agreement with the categories (ARI)")

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    def current_tables(self):
        tables = {self.feature_tree: self.df[["id", "file", "category"] + self.selected_features()],
                  self.pca_tree: None}
        if self.pca is not None:
            table = self.pca["table"].copy()
            if self.kmeans is not None:
                table["cluster"] = self.kmeans["clusters"]
            tables[self.pca_tree] = table
        return tables

    @staticmethod
    def format_value(value):
        if isinstance(value, str):
            return value
        if isinstance(value, (int, np.integer)):
            return str(value)
        return f"{float(value):.3f}"

    def fill_tables(self):
        for tree, table in self.current_tables().items():
            tree.delete(*tree.get_children())
            tree.sort_state = (None, False)
            if table is None:
                tree.configure(columns=())
                continue
            columns = list(table.columns)
            tree.configure(columns=columns)
            for c in columns:
                tree.heading(c, text=c, command=lambda t=tree, col=c: self.sort_table(t, col))
                tree.column(c, width=70, minwidth=45, anchor=tk.CENTER, stretch=True)
            for i, c in enumerate(self.categories):
                tree.tag_configure(c, background=TABLE_TAG_COLORS[i % len(TABLE_TAG_COLORS)])
            # records keep the type of every column (ids and clusters stay integers)
            for row in table.to_dict("records"):
                tree.insert("", tk.END, values=[self.format_value(row[c]) for c in columns], tags=(row["category"],))

    def sort_table(self, tree, column):
        last, descending = tree.sort_state
        descending = not descending if column == last else False
        tree.sort_state = (column, descending)

        def key(item):
            value = tree.set(item, column)
            try:
                return (0, float(value))
            except ValueError:
                return (1, value)

        for index, item in enumerate(sorted(tree.get_children(""), key=key, reverse=descending)):
            tree.move(item, "", index)

    def export_csv(self):
        tab = self.tabs.index("current")
        table = None if self.df is None else list(self.current_tables().values())[tab]
        if table is None:
            self.status_var.set("Nothing to export.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile=["input_features.csv", "pca_results.csv"][tab])
        if path:
            try:
                table.to_csv(path, index=False)
                self.status_var.set(f"Table saved: {path}")
            except OSError as e:
                self.status_var.set(f"Table not saved: {e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = PcaClusteringGUI(root)
    root.mainloop()
