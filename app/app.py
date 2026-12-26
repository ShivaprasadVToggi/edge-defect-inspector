"""Minimalist Bento Grid two-tab Gradio app for Edge Defect Inspection.

Run from the repository root with either:
    python -m app.app
or:
    python app/app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infer import (
    DEFAULT_LEFT_KEY,
    DEFAULT_RIGHT_KEY,
    compare_models,
    list_available_models,
    predict_single,
)

BENCHMARK_CSV = PROJECT_ROOT / "results" / "comparison" / "all_variants_benchmark.csv"
PARETO_PNG = PROJECT_ROOT / "results" / "comparison" / "pareto_latency_f1.png"
CM_GRID_PNG = PROJECT_ROOT / "results" / "comparison" / "cm_quantized_grid.png"
ERROR_AUDIT_PNG = PROJECT_ROOT / "results" / "comparison" / "quantization_error_audit.png"
GRADCAM_SAMPLES_PNG = PROJECT_ROOT / "results" / "gradcam_fp32_samples.png"

EXAMPLE_REL_PATHS = [
    "data/processed/test/crazing_101_processed.png",
    "data/processed/test/inclusion_101_processed.png",
    "data/processed/test/patches_1_processed.png",
    "data/processed/test/pitted_surface_102_processed.png",
    "data/processed/test/rolled-in_scale_10_processed.png",
    "data/processed/test/scratches_100_processed.png",
    "data/processed/test/inclusion_283_processed.png",
]

CUSTOM_CSS = """
:root {
    --bento-bg: #0f1115;
    --bento-card: #161a22;
    --bento-card-alt: #1b202b;
    --bento-border: #2a3140;
    --bento-text: #f1f5f9;
    --bento-muted: #94a3b8;
    --bento-accent: #14b8a6;
    --bento-ok: #10b981;
    --bento-warn: #f59e0b;
}

.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    background: var(--bento-bg) !important;
    color: var(--bento-text) !important;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif !important;
}

.app-header {
    border: 1px solid var(--bento-border);
    background: linear-gradient(180deg, #171c26 0%, #131720 100%);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 12px;
}

.app-header h1 {
    margin: 0 0 4px 0;
    font-size: 1.38rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--bento-text);
}

.app-header p {
    margin: 0;
    font-size: 0.90rem;
    color: var(--bento-muted);
}

.bento-card {
    border: 1px solid var(--bento-border) !important;
    background: var(--bento-card) !important;
    border-radius: 14px !important;
    padding: 14px !important;
}

.kpi-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 8px 0 4px 0;
}

.kpi-strip-4 {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 4px 0 12px 0;
}

.kpi-tile {
    border: 1px solid var(--bento-border);
    background: var(--bento-card);
    border-radius: 12px;
    padding: 12px 16px;
}

.kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--bento-muted);
    margin-bottom: 4px;
}

.kpi-value {
    font-size: 1.28rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--bento-text);
}

.kpi-sub {
    font-size: 0.76rem;
    color: var(--bento-muted);
    margin-top: 2px;
}

.kpi-ok { color: #34d399; }
.kpi-warn { color: #fbbf24; }
.kpi-accent { color: #2dd4bf; }

.pred-banner {
    border: 1px solid var(--bento-border);
    background: var(--bento-card-alt);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
}

.pred-tag {
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--bento-muted);
}

.pred-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--bento-text);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}

.metric-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-top: 6px;
}

.metric-pill {
    border: 1px solid var(--bento-border);
    background: #12161e;
    border-radius: 8px;
    padding: 7px 10px;
}

.metric-pill-label {
    font-size: 0.68rem;
    color: var(--bento-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.metric-pill-val {
    font-size: 0.88rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: var(--bento-text);
    margin-top: 2px;
}

.cam-note {
    font-size: 0.78rem;
    color: var(--bento-muted);
    margin-top: 4px;
    padding: 6px 10px;
    border: 1px dashed var(--bento-border);
    border-radius: 8px;
    background: #12161e;
}

@media (max-width: 900px) {
    .kpi-strip, .kpi-strip-4, .metric-row {
        grid-template-columns: 1fr;
    }
}
"""


def _load_benchmark_df() -> pd.DataFrame:
    if not BENCHMARK_CSV.is_file():
        return pd.DataFrame({"Status": [f"Missing {BENCHMARK_CSV.name}"]})
    df = pd.read_csv(BENCHMARK_CSV)
    display_cols = [
        ("label", "Model Variant"),
        ("size_mb", "Size (MB)"),
        ("compression_ratio_vs_std_fp32", "Compression (×)"),
        ("avg_ms", "Avg (ms)"),
        ("p50_ms", "p50 (ms)"),
        ("p95_ms", "p95 (ms)"),
        ("fps", "FPS"),
        ("test_accuracy", "Test Acc"),
        ("macro_f1", "Macro-F1"),
        ("worst_class_recall", "Worst Recall"),
        ("worst_recall_class", "Worst Class"),
        ("agreement_vs_std_fp32_pct", "Agree vs FP32 (%)"),
        ("flips_vs_std_fp32", "Flips"),
    ]
    cols = [src for src, _ in display_cols if src in df.columns]
    out = df[cols].copy()
    rename_map = {src: dst for src, dst in display_cols if src in df.columns}
    out.rename(columns=rename_map, inplace=True)
    for pct_col in ("Test Acc", "Worst Recall"):
        if pct_col in out.columns:
            out[pct_col] = out[pct_col].map(lambda v: round(float(v) * 100.0, 2))
    return out


def _kpi_placeholder_html() -> str:
    return """
    <div class="kpi-strip">
      <div class="kpi-tile">
        <div class="kpi-label">Prediction Agreement</div>
        <div class="kpi-value">—</div>
        <div class="kpi-sub">Upload or click a sample image</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Size Compression (Left ÷ Right)</div>
        <div class="kpi-value">—</div>
        <div class="kpi-sub">Awaiting comparison</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">CPU Speedup (Left ÷ Right)</div>
        <div class="kpi-value">—</div>
        <div class="kpi-sub">Pure interpreter.invoke() timing</div>
      </div>
    </div>
    """


def _card_header_html(slot_title: str, model_key: str, res: dict[str, Any] | None = None) -> str:
    if res is None:
        return f"""
        <div class="pred-banner">
          <div class="pred-tag">{html.escape(slot_title)}</div>
          <div class="pred-title">Awaiting Image</div>
          <div class="metric-row">
            <div class="metric-pill"><div class="metric-pill-label">Size</div><div class="metric-pill-val">—</div></div>
            <div class="metric-pill"><div class="metric-pill-label">CPU Latency</div><div class="metric-pill-val">—</div></div>
            <div class="metric-pill"><div class="metric-pill-label">I/O Dtype</div><div class="metric-pill-val">—</div></div>
          </div>
        </div>
        """

    pred_label = html.escape(res["predicted_class"])
    conf_pct = res["confidence"] * 100.0
    io_short = res["io_dtype"].replace("in=", "").replace(", out=", " → ")
    return f"""
    <div class="pred-banner">
      <div class="pred-tag">{html.escape(slot_title)} · {html.escape(model_key)}</div>
      <div class="pred-title">{pred_label} <span style="color:#2dd4bf;">({conf_pct:.2f}%)</span></div>
      <div class="metric-row">
        <div class="metric-pill">
          <div class="metric-pill-label">Model Size</div>
          <div class="metric-pill-val">{res['model_size_mb']:.3f} MB</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-label">CPU Latency</div>
          <div class="metric-pill-val">{res['latency_ms']:.3f} ms</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-label">I/O Dtype</div>
          <div class="metric-pill-val">{html.escape(io_short)}</div>
        </div>
      </div>
    </div>
    """


def _cam_note_html(res: dict[str, Any] | None, include_gradcam: bool) -> str:
    if res is None:
        return '<div class="cam-note">Grad-CAM overlay will appear here after inspection.</div>'
    if not include_gradcam:
        return '<div class="cam-note">Grad-CAM disabled by user toggle for fastest inspection.</div>'
    if res["gradcam_overlay"] is None:
        return (
            '<div class="cam-note">Grad-CAM unavailable: pure quantized/integer checkpoint has no '
            'differentiable Keras graph on disk.</div>'
        )
    if "INT8" in res["model_key"] or "INT16" in res["model_key"]:
        return (
            '<div class="cam-note">Note: Grad-CAM heatmap is computed from the paired FP32 Keras '
            'backbone for the quantized model\'s predicted class (integer TFLite graphs lack backprop gradients).</div>'
        )
    return '<div class="cam-note">Grad-CAM overlay computed from the paired FP32 Keras backbone (224×224).</div>'


def _warmup_defaults(available_models: list[str]) -> None:
    """Silently warm up default models so the first live click has warm CPU latency."""
    sample_path = next(
        (PROJECT_ROOT / p for p in EXAMPLE_REL_PATHS if (PROJECT_ROOT / p).is_file()),
        None,
    )
    if sample_path is None:
        return
    try:
        pil_sample = Image.open(sample_path).convert("RGB")
        for key in (DEFAULT_LEFT_KEY, DEFAULT_RIGHT_KEY):
            if key in available_models:
                predict_single(pil_sample, key, include_gradcam=True)
    except Exception as exc:
        print(f"[warmup] Warning: skipped warmup ({exc})", file=sys.stderr)


def run_inspection(
    image: Image.Image | None,
    left_key: str,
    right_key: str,
    include_gradcam: bool,
):
    if image is None:
        return (
            _kpi_placeholder_html(),
            _card_header_html("Left · Reference", left_key, None),
            {},
            None,
            _cam_note_html(None, include_gradcam),
            _card_header_html("Right · Edge Model", right_key, None),
            {},
            None,
            _cam_note_html(None, include_gradcam),
        )

    result = compare_models(
        image,
        left_key=left_key,
        right_key=right_key,
        include_gradcam=bool(include_gradcam),
    )
    left = result["left"]
    right = result["right"]

    agree = result["agreement"]
    agree_cls = "kpi-ok" if agree else "kpi-warn"
    agree_text = "MATCH" if agree else "MISMATCH"
    agree_sub = (
        f"Both predicted {html.escape(left['predicted_class'])}"
        if agree
        else f"{html.escape(left['predicted_class'])} vs {html.escape(right['predicted_class'])}"
    )

    comp = result["size_reduction_factor"]
    comp_text = f"{comp:.2f}×" if comp is not None else "—"
    comp_sub = f"{left['model_size_mb']:.3f} MB → {right['model_size_mb']:.3f} MB"

    spd = result["speedup_factor"]
    spd_text = f"{spd:.2f}×" if spd is not None else "—"
    spd_sub = f"{left['latency_ms']:.3f} ms → {right['latency_ms']:.3f} ms"

    kpi_html = f"""
    <div class="kpi-strip">
      <div class="kpi-tile">
        <div class="kpi-label">Prediction Agreement</div>
        <div class="kpi-value {agree_cls}">{agree_text}</div>
        <div class="kpi-sub">{agree_sub}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Size Compression (Left ÷ Right)</div>
        <div class="kpi-value kpi-accent">{comp_text}</div>
        <div class="kpi-sub">{comp_sub}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">CPU Speedup (Left ÷ Right)</div>
        <div class="kpi-value kpi-accent">{spd_text}</div>
        <div class="kpi-sub">{spd_sub}</div>
      </div>
    </div>
    """

    left_cam = left["gradcam_overlay"] if isinstance(left["gradcam_overlay"], np.ndarray) else None
    right_cam = right["gradcam_overlay"] if isinstance(right["gradcam_overlay"], np.ndarray) else None

    return (
        kpi_html,
        _card_header_html("Left · Reference", left_key, left),
        left["probabilities"],
        left_cam,
        _cam_note_html(left, bool(include_gradcam)),
        _card_header_html("Right · Edge Model", right_key, right),
        right["probabilities"],
        right_cam,
        _cam_note_html(right, bool(include_gradcam)),
    )


def build_app() -> gr.Blocks:
    available_models = list_available_models()
    if not available_models:
        raise RuntimeError("No .tflite models found under models/. Export or extract models first.")

    left_default = DEFAULT_LEFT_KEY if DEFAULT_LEFT_KEY in available_models else available_models[0]
    right_default = DEFAULT_RIGHT_KEY if DEFAULT_RIGHT_KEY in available_models else available_models[-1]

    example_paths = [
        [str((PROJECT_ROOT / rel).resolve())]
        for rel in EXAMPLE_REL_PATHS
        if (PROJECT_ROOT / rel).is_file()
    ]
    benchmark_df = _load_benchmark_df()

    with gr.Blocks(title="Edge Defect Inspector — MobileNetV3 TFLite") as demo:
        gr.HTML(
            """
            <div class="app-header">
              <h1>Edge-Ready Industrial Surface Defect Inspector</h1>
              <p>NEU-DET 6-Class Steel Surface Inspection · MobileNetV3Small vs Minimalistic · TFLite FP32 / FP16 / INT8 / INT16×8 · Live CPU Benchmarking &amp; Grad-CAM</p>
            </div>
            """
        )

        with gr.Tabs():
            # -----------------------------------------------------------------
            # Tab 1: Live Side-by-Side Defect Inspector
            # -----------------------------------------------------------------
            with gr.Tab("Live Side-by-Side Inspector"):
                with gr.Column(elem_classes=["bento-card"]):
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=2):
                            image_input = gr.Image(
                                type="pil",
                                label="Upload Steel Surface Image (224×224 RGB auto-sanitized)",
                                height=220,
                                sources=["upload", "clipboard"],
                                buttons=["fullscreen"],
                            )
                        with gr.Column(scale=3):
                            with gr.Row():
                                left_dropdown = gr.Dropdown(
                                    choices=available_models,
                                    value=left_default,
                                    label="Left Model (Reference)",
                                    interactive=True,
                                )
                                right_dropdown = gr.Dropdown(
                                    choices=available_models,
                                    value=right_default,
                                    label="Right Model (Edge Candidate)",
                                    interactive=True,
                                )
                            with gr.Row():
                                gradcam_toggle = gr.Checkbox(
                                    value=True,
                                    label="Compute Grad-CAM Heatmap Overlay",
                                )
                            inspect_btn = gr.Button(
                                "Inspect Surface",
                                variant="primary",
                                size="lg",
                            )
                            gr.Markdown(
                                "*Tip: `MV3Small-Min — TFLite FP16` is the Pareto champion "
                                "(0.896 MB, ~0.85 ms, 99.63% acc). Compare with `Strict INT16×8` "
                                "or `Std Full INT8` to observe real quantization flips.*"
                            )

                kpi_strip = gr.HTML(_kpi_placeholder_html())

                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes=["bento-card"]):
                        left_header = gr.HTML(_card_header_html("Left · Reference", left_default, None))
                        left_label = gr.Label(num_top_classes=6, label="Class Probabilities (Left)")
                        left_cam = gr.Image(
                            type="numpy",
                            label="Grad-CAM Overlay (Left)",
                            height=250,
                            interactive=False,
                            buttons=["fullscreen"],
                        )
                        left_note = gr.HTML(_cam_note_html(None, True))

                    with gr.Column(elem_classes=["bento-card"]):
                        right_header = gr.HTML(_card_header_html("Right · Edge Model", right_default, None))
                        right_label = gr.Label(num_top_classes=6, label="Class Probabilities (Right)")
                        right_cam = gr.Image(
                            type="numpy",
                            label="Grad-CAM Overlay (Right)",
                            height=250,
                            interactive=False,
                            buttons=["fullscreen"],
                        )
                        right_note = gr.HTML(_cam_note_html(None, True))

                if example_paths:
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.Examples(
                            examples=example_paths,
                            inputs=[image_input],
                            label="Sample Gallery (test.csv: 6 defect classes + inclusion_283.jpg error case)",
                            examples_per_page=7,
                        )

                inspect_outputs = [
                    kpi_strip,
                    left_header,
                    left_label,
                    left_cam,
                    left_note,
                    right_header,
                    right_label,
                    right_cam,
                    right_note,
                ]
                inspect_btn.click(
                    fn=run_inspection,
                    inputs=[image_input, left_dropdown, right_dropdown, gradcam_toggle],
                    outputs=inspect_outputs,
                )

            # -----------------------------------------------------------------
            # Tab 2: Benchmarks & Quantization Audit
            # -----------------------------------------------------------------
            with gr.Tab("Benchmarks & Quantization Audit"):
                gr.HTML(
                    """
                    <div class="kpi-strip-4">
                      <div class="kpi-tile">
                        <div class="kpi-label">Best Test Accuracy</div>
                        <div class="kpi-value kpi-ok">99.63%</div>
                        <div class="kpi-sub">269 / 270 · Macro-F1 0.9963</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Fastest Edge Latency</div>
                        <div class="kpi-value kpi-accent">0.849 ms</div>
                        <div class="kpi-sub">1,178.2 FPS (MV3-Min FP16, avg)</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Pareto Winner Size</div>
                        <div class="kpi-value kpi-accent">0.896 MB</div>
                        <div class="kpi-sub">4.20× smaller than Std FP32</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">FP16 vs FP32 Agreement</div>
                        <div class="kpi-value kpi-ok">100.0%</div>
                        <div class="kpi-sub">0 prediction flips on test.csv</div>
                      </div>
                    </div>
                    """
                )

                with gr.Column(elem_classes=["bento-card"]):
                    gr.Markdown("### Unified 9-Variant CPU Benchmark (`data/manifests/test.csv`, n = 270, `num_threads=4`)")
                    gr.Dataframe(
                        value=benchmark_df,
                        interactive=False,
                        wrap=True,
                        show_search="filter",
                        buttons=["fullscreen", "copy"],
                        label="All TFLite Variants",
                    )

                with gr.Row():
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.Image(
                            value=str(PARETO_PNG) if PARETO_PNG.is_file() else None,
                            label="Pareto Trade-Off (Log-Scale p50 Latency vs Macro-F1)",
                            interactive=False,
                            buttons=["fullscreen"],
                        )
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.Image(
                            value=str(CM_GRID_PNG) if CM_GRID_PNG.is_file() else None,
                            label="2×2 Quantized Confusion Matrices",
                            interactive=False,
                            buttons=["fullscreen"],
                        )

                with gr.Row():
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.Image(
                            value=str(ERROR_AUDIT_PNG) if ERROR_AUDIT_PNG.is_file() else None,
                            label="Sample-Level Quantization Error & Recovery Audit (118 → 72 → 12 → 0 flips)",
                            interactive=False,
                            buttons=["fullscreen"],
                        )
                    with gr.Column(elem_classes=["bento-card"]):
                        gr.Image(
                            value=str(GRADCAM_SAMPLES_PNG) if GRADCAM_SAMPLES_PNG.is_file() else None,
                            label="FP32 Grad-CAM Audit (12 Test Samples, 2 per Class)",
                            interactive=False,
                            buttons=["fullscreen"],
                        )

    return demo, available_models


def main() -> None:
    demo, available_models = build_app()
    _warmup_defaults(available_models)
    theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=[str(PROJECT_ROOT)],
        show_error=True,
    )


if __name__ == "__main__":
    main()
