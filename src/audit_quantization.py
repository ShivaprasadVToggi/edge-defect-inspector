"""Generate Pareto plot, 2x2 quantized confusion matrices, and sample-level error audit.

Reads ONLY the unified outputs created by ``src/benchmark_all.py``:
- results/comparison/all_variants_benchmark.csv
- results/comparison/all_variants_predictions.csv

Outputs under results/comparison/:
- pareto_latency_f1.png
- cm_quantized_grid.png
- quantization_error_audit.csv
- quantization_error_audit.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLASS_NAMES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

COMP_DIR = PROJECT_ROOT / "results" / "comparison"
BENCH_CSV = COMP_DIR / "all_variants_benchmark.csv"
PREDS_CSV = COMP_DIR / "all_variants_predictions.csv"

PARETO_OUT = COMP_DIR / "pareto_latency_f1.png"
CM_GRID_OUT = COMP_DIR / "cm_quantized_grid.png"
AUDIT_CSV_OUT = COMP_DIR / "quantization_error_audit.csv"
AUDIT_PNG_OUT = COMP_DIR / "quantization_error_audit.png"


def plot_pareto_frontier(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.set_xscale("log")

    # Carefully tuned (dx, dy, ha, va) label offsets in points so all 9 labels sit cleanly
    label_specs = {
        "mv3_fp32": ("MV3Small FP32\n(3.76 MB)", (22, -26), "left", "top"),
        "mv3_fp16": ("MV3Small FP16\n(1.94 MB)", (22, 6), "left", "center"),
        "mv3_dyn_int8": ("MV3Small Dyn INT8\n(1.13 MB)", (-2, 16), "center", "bottom"),
        "mv3_full_int8": ("MV3Small Full INT8\n(1.24 MB, 55.9%)", (-16, 4), "right", "center"),
        "mv3_min_fp32": ("MV3-Min FP32\n(1.73 MB)", (22, -64), "left", "top"),
        "mv3_min_fp16": ("★ Pareto Winner\nMV3-Min FP16 (0.90 MB)", (-14, -104), "left", "top"),
        "mv3_min_dyn_int8": ("MV3-Min Dyn INT8\n(0.55 MB)", (-16, -24), "right", "top"),
        "mv3_min_full_int8": ("MV3-Min Full INT8\n(0.62 MB, 117× faster)", (14, -2), "left", "center"),
        "mv3_min_int16x8": ("★ Pure-Integer Winner\nMV3-Min INT16×8 (0.70 MB)", (-12, -36), "right", "top"),
    }

    for _, row in df.iterrows():
        key = row["key"]
        is_min = key.startswith("mv3_min")
        color = "#0D9488" if is_min else "#2563EB"
        marker = "D" if is_min else "o"
        size = 110 + float(row["size_mb"]) * 180

        ax.scatter(
            row["p50_ms"],
            row["macro_f1"],
            s=size,
            c=color,
            marker=marker,
            alpha=0.88,
            edgecolors="white",
            linewidths=1.5,
            zorder=4,
        )

        # Highlight rings on winners
        if key in {"mv3_min_fp16", "mv3_min_int16x8"}:
            ring_color = "#D97706" if key == "mv3_min_fp16" else "#7C3AED"
            ax.scatter(
                row["p50_ms"],
                row["macro_f1"],
                s=size + 210,
                facecolors="none",
                edgecolors=ring_color,
                linewidths=2.4,
                linestyle="--",
                zorder=5,
            )

        text, (dx, dy), ha, va = label_specs[key]
        is_winner = key in {"mv3_min_fp16", "mv3_min_int16x8"}
        ax.annotate(
            text,
            xy=(row["p50_ms"], row["macro_f1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.3 if not is_winner else 8.7,
            fontweight="bold" if is_winner else "normal",
            color="#111827" if not is_winner else ("#92400E" if key == "mv3_min_fp16" else "#5B21B6"),
            arrowprops={
                "arrowstyle": "-",
                "color": "#6B7280",
                "lw": 0.8,
                "shrinkA": 2,
                "shrinkB": 5,
            },
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#FEF3C7" if key == "mv3_min_fp16" else ("#EDE9FE" if key == "mv3_min_int16x8" else "white"),
                "edgecolor": "#D97706" if key == "mv3_min_fp16" else ("#7C3AED" if key == "mv3_min_int16x8" else "#D1D5DB"),
                "alpha": 0.92,
                "lw": 0.8,
            },
            zorder=6,
        )

    # Shaded "Ideal Edge Zone" (sub-2ms & F1 >= 0.95)
    ax.axvspan(0.5, 2.0, ymin=(0.95 - 0.40) / (1.075 - 0.40), ymax=1.0, color="#10B981", alpha=0.07, zorder=1)
    ax.text(0.56, 1.048, "Ideal Edge Zone (< 2 ms, F1 ≥ 0.95)", fontsize=8.0, color="#047857", fontweight="bold")

    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.set_xlim(0.52, 165)
    ax.set_ylim(0.40, 1.075)
    ax.grid(True, which="major", linestyle="--", alpha=0.35, zorder=0)
    ax.grid(True, which="minor", linestyle=":", alpha=0.18, zorder=0)

    ax.set_xlabel("CPU p50 Latency (ms) — Log Scale (num_threads=4, batch_size=1)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Macro-F1 (Locked test.csv, n=270)", fontsize=11, fontweight="bold")
    ax.set_title(
        "MobileNetV3Small vs Minimalistic — Accuracy / Latency / Size Trade-Off (9 TFLite Variants)",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Standard MV3Small (Hard-Swish + SE)", markerfacecolor="#2563EB", markersize=9),
        Line2D([0], [0], marker="D", color="w", label="MV3Small-Min (ReLU, no SE)", markerfacecolor="#0D9488", markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Bubble area ∝ Model Size (MB)", markerfacecolor="#9CA3AF", markersize=11),
        Line2D([0], [0], marker="o", color="w", label="Pareto Winner (MV3-Min FP16)", markeredgecolor="#D97706", markerfacecolor="none", markeredgewidth=2, linestyle="--", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="Pure-Integer Winner (MV3-Min INT16×8)", markeredgecolor="#7C3AED", markerfacecolor="none", markeredgewidth=2, linestyle="--", markersize=10),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#D1D5DB")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_quantized_confusion_matrices(df_preds: pd.DataFrame, out_path: Path) -> None:
    panels = [
        ("pred_mv3_full_int8", "MV3Small — Full INT8"),
        ("pred_mv3_min_full_int8", "MV3Small-Min — Full INT8"),
        ("pred_mv3_min_int16x8", "MV3Small-Min — Strict INT16×8"),
        ("pred_mv3_min_fp16", "MV3Small-Min — TFLite FP16"),
    ]
    y_true = df_preds["true_class"].tolist()
    short_names = ["crazing", "inclusion", "patches", "pitted", "rolled-in", "scratches"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.6))
    for ax, (col, title) in zip(axes.ravel(), panels):
        y_pred = df_preds[col].tolist()
        cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_NAMES))
        acc = accuracy_score(y_true, y_pred) * 100.0
        f1 = f1_score(y_true, y_pred, average="macro")

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=45)
        ax.set_title(f"{title}\nAcc: {acc:.2f}% | Macro-F1: {f1:.4f}", fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(np.arange(len(CLASS_NAMES)))
        ax.set_yticks(np.arange(len(CLASS_NAMES)))
        ax.set_xticklabels(short_names, rotation=28, ha="right", fontsize=9)
        ax.set_yticklabels(short_names, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=9.5)
        ax.set_ylabel("True Label", fontsize=9.5)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold" if i == j else "normal",
                    color="white" if val > thresh else ("#9CA3AF" if val == 0 else "#111827"),
                )

    fig.suptitle(
        "Quantized Variant Confusion Matrices — Locked test.csv (n=270, 45/class)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 0.91, 0.96))
    cbar_ax = fig.add_axes([0.925, 0.14, 0.018, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Sample Count")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _short_cls(name: str) -> str:
    return {
        "crazing": "crazing",
        "inclusion": "inclusion",
        "patches": "patches",
        "pitted_surface": "pitted",
        "rolled-in_scale": "rolled-in",
        "scratches": "scratches",
    }.get(name, name)


def _load_image_rgb(row: pd.Series) -> np.ndarray:
    proc = PROJECT_ROOT / str(row["processed_file_path"]).strip()
    raw = PROJECT_ROOT / str(row["file_path"]).strip()
    path = proc if proc.is_file() else raw
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))


def build_error_audit(df_preds: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    compare_cols = [
        ("mv3_full_int8", "pred_mv3_full_int8"),
        ("mv3_min_full_int8", "pred_mv3_min_full_int8"),
        ("mv3_min_int16x8", "pred_mv3_min_int16x8"),
        ("mv3_min_fp16", "pred_mv3_min_fp16"),
    ]
    ref_col = "pred_mv3_fp32"

    audit = df_preds[
        [
            "file_path",
            "processed_file_path",
            "true_class_id",
            "true_class",
            ref_col,
            "pred_mv3_full_int8",
            "pred_mv3_min_full_int8",
            "pred_mv3_min_int16x8",
            "pred_mv3_min_fp16",
        ]
    ].copy()

    flip_sum = np.zeros(len(audit), dtype=int)
    for key, col in compare_cols:
        flag = audit[col] != audit[ref_col]
        audit[f"flip_{key}"] = flag
        flip_sum += flag.to_numpy(dtype=int)

    audit["num_models_disagreeing"] = flip_sum

    def _category(r: pd.Series) -> str:
        t = r["true_class"]
        if r["pred_mv3_fp32"] != t:
            return "fp32_baseline_error"
        if r["pred_mv3_full_int8"] != t and r["pred_mv3_min_full_int8"] == t and r["pred_mv3_min_int16x8"] == t:
            return "recovered_by_mv3_min_full_int8"
        if r["pred_mv3_min_full_int8"] != t and r["pred_mv3_min_int16x8"] == t:
            return "recovered_by_int16x8"
        if r["pred_mv3_min_int16x8"] != t:
            return "residual_int16x8_error"
        return "other_quant_flip"

    audit["audit_category"] = audit.apply(_category, axis=1)
    audit_disagree = audit[audit["num_models_disagreeing"] > 0].copy()
    audit_disagree.sort_values(
        by=["audit_category", "true_class", "processed_file_path"], inplace=True
    )
    audit_disagree.to_csv(AUDIT_CSV_OUT, index=False)

    summary = {
        "total_disagreeing_samples": int(len(audit_disagree)),
        "flips_vs_fp32": {key: int(audit[f"flip_{key}"].sum()) for key, _ in compare_cols},
        "by_true_class": audit_disagree["true_class"].value_counts().sort_index().to_dict(),
        "by_category": audit_disagree["audit_category"].value_counts().to_dict(),
    }
    return audit_disagree, summary


def plot_error_audit_grid(audit_df: pd.DataFrame, df_preds: pd.DataFrame, out_path: Path) -> None:
    """Pick 12 representative failure/recovery samples spanning key classes & transitions."""
    selected_indices: list[int] = []

    def _pick(df_sub: pd.DataFrame, n: int) -> None:
        for idx in df_sub.index:
            if len(selected_indices) >= 12:
                return
            if idx not in selected_indices:
                selected_indices.append(idx)
                n -= 1
                if n <= 0:
                    return

    # 1. Lone FP32 baseline error (inclusion_283.jpg)
    _pick(df_preds[df_preds["pred_mv3_fp32"] != df_preds["true_class"]], 1)
    # 2. Inclusion: collapsed in Full INT8 (both), recovered in INT16x8
    _pick(audit_df[(audit_df["true_class"] == "inclusion") & (audit_df["audit_category"] == "recovered_by_int16x8")], 3)
    # 3. Inclusion: residual INT16x8 error
    _pick(audit_df[(audit_df["true_class"] == "inclusion") & (audit_df["audit_category"] == "residual_int16x8_error")], 2)
    # 4. Rolled-in scale: collapsed in Std Full INT8, recovered in Min Full INT8 & INT16x8
    _pick(audit_df[(audit_df["true_class"] == "rolled-in_scale") & (audit_df["audit_category"] == "recovered_by_mv3_min_full_int8")], 2)
    # 5. Rolled-in scale: recovered only in INT16x8
    _pick(audit_df[(audit_df["true_class"] == "rolled-in_scale") & (audit_df["audit_category"] == "recovered_by_int16x8")], 1)
    # 6. Crazing: failure & recovery
    _pick(audit_df[(audit_df["true_class"] == "crazing") & (audit_df["pred_mv3_min_int16x8"] == "crazing")], 2)
    _pick(audit_df[(audit_df["true_class"] == "crazing") & (audit_df["pred_mv3_min_int16x8"] != "crazing")], 1)
    # Fill remaining if fewer than 12
    _pick(audit_df, 12)

    cols = 4
    rows = 3
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 11.4))

    for slot, ax in enumerate(axes.ravel()):
        if slot >= len(selected_indices):
            ax.axis("off")
            continue

        row = df_preds.loc[selected_indices[slot]]
        img = _load_image_rgb(row)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])

        t = row["true_class"]
        p_fp32 = row["pred_mv3_fp32"]
        p_std8 = row["pred_mv3_full_int8"]
        p_min8 = row["pred_mv3_min_full_int8"]
        p_i16 = row["pred_mv3_min_int16x8"]
        p_m16 = row["pred_mv3_min_fp16"]

        def _mark(p: str) -> str:
            return "OK" if p == t else _short_cls(p)

        stem = Path(row["file_path"]).name
        border_color = "#059669" if p_i16 == t else "#DC2626"
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.4)

        ax.set_title(f"{stem}\nTrue: {_short_cls(t)}", fontsize=8.8, fontweight="bold", pad=4)
        ax.set_xlabel(
            f"FP32: {_mark(p_fp32)} | StdI8: {_mark(p_std8)}\n"
            f"MinI8: {_mark(p_min8)} | I16×8: {_mark(p_i16)} | MinF16: {_mark(p_m16)}",
            fontsize=7.3,
            color="#1F2937",
            labelpad=4,
        )

    fig.suptitle(
        "Sample-Level Quantization Error & Recovery Audit (Green border = INT16×8 correct, Red = INT16×8 error)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    df_bench = pd.read_csv(BENCH_CSV)
    df_preds = pd.read_csv(PREDS_CSV)

    plot_pareto_frontier(df_bench, PARETO_OUT)
    print(f"Saved {PARETO_OUT.relative_to(PROJECT_ROOT).as_posix()}")

    plot_quantized_confusion_matrices(df_preds, CM_GRID_OUT)
    print(f"Saved {CM_GRID_OUT.relative_to(PROJECT_ROOT).as_posix()}")

    audit_df, summary = build_error_audit(df_preds)
    print(f"Saved {AUDIT_CSV_OUT.relative_to(PROJECT_ROOT).as_posix()} ({len(audit_df)} rows)")

    plot_error_audit_grid(audit_df, df_preds, AUDIT_PNG_OUT)
    print(f"Saved {AUDIT_PNG_OUT.relative_to(PROJECT_ROOT).as_posix()}")

    print("\n=== Quantization Flip & Recovery Summary (vs MV3Small TFLite FP32) ===")
    print(f"Total unique test images with >=1 disagreement: {summary['total_disagreeing_samples']} / {len(df_preds)}")
    print(f"Flips per model: {summary['flips_vs_fp32']}")
    print(f"Disagreements by true class: {summary['by_true_class']}")
    print(f"By recovery category: {summary['by_category']}")


if __name__ == "__main__":
    main()
