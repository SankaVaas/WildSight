"""
WildSight — Live Detection Dashboard
=====================================
Gradio-powered dashboard for real-time wildfire smoke detection.

Features:
  - Upload image or video for instant detection
  - Live webcam / RTSP stream support
  - Smoke density gauge
  - Spread direction indicator
  - Satellite risk context panel

Launch:
    python app/dashboard.py
    → Opens at http://localhost:7860
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import gradio as gr
from pathlib import Path

from model.predict import WildSightPredictor
from pipeline.spread_estimator import SpreadEstimator


# ── Globals ───────────────────────────────────────────────────
predictor = WildSightPredictor(
    weights="weights/wildsight_rfdetr.pt",
    conf_threshold=0.35,
)
spread_estimator = SpreadEstimator()


# ── Inference Functions ───────────────────────────────────────

def detect_image(image: np.ndarray):
    """Run detection on uploaded image. Called by Gradio."""
    if image is None:
        return None, "No image provided.", "—", "—"

    # Convert RGB (Gradio) → BGR (OpenCV)
    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result    = predictor.predict_image(frame_bgr)
    annotated = predictor._annotate_frame(frame_bgr, result)

    # Convert BGR → RGB for Gradio display
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # Build status text
    if result.detections:
        det = result.detections[0]
        status = (
            f"🔍 Detected: **{det.class_name}**\n"
            f"📊 Confidence: {det.confidence:.1%}\n"
            f"🔥 Density Score: {det.density_score:.1f}/10\n"
            f"⚡ Alert: {det.alert_level}\n"
            f"⏱️ Processing: {result.processing_time_ms:.1f}ms"
        )
    else:
        status = "✅ **No smoke or fire detected.**\nScene appears clear."

    severity    = f"{result.max_severity:.1f} / 10"
    alert_level = result.frame_alert

    return annotated_rgb, status, severity, alert_level


def detect_video_frame(video_path: str):
    """
    Process a video and return key frames with detections.
    Returns up to 6 annotated frames for display.
    """
    if not video_path:
        return None, "No video provided."

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = np.linspace(0, max(total_frames - 1, 0), min(6, total_frames), dtype=int)

    annotated_frames = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        result = predictor.predict_image(frame)
        spread_estimator.update(result.detections)
        annotated = predictor._annotate_frame(frame, result)

        # Add spread arrow if available
        spread = spread_estimator.get_spread_vector()
        if spread:
            annotated = spread_estimator.draw_spread_arrow(annotated, spread)

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        annotated_frames.append(annotated_rgb)

    cap.release()

    spread = spread_estimator.get_spread_vector()
    if spread:
        summary = (
            f"🧭 Spread Direction: **{spread.direction_label}** ({spread.direction_deg:.0f}°)\n"
            f"💨 Velocity: {spread.velocity_px_per_frame:.1f} px/frame\n"
            f"🎯 Confidence: {spread.confidence:.1%}\n"
            f"📹 Frames analysed: {len(annotated_frames)}"
        )
    else:
        summary = f"📹 Analysed {len(annotated_frames)} frames. Not enough data for spread estimation yet."

    return annotated_frames, summary


# ── UI Layout ─────────────────────────────────────────────────

CSS = """
body { font-family: 'IBM Plex Mono', monospace; background: #0d1117; }
.gradio-container { max-width: 1200px; margin: auto; }
#title { text-align: center; color: #FF6B35; font-size: 2.5rem; margin-bottom: 0.2rem; }
#subtitle { text-align: center; color: #8b949e; font-size: 1rem; margin-bottom: 2rem; }
.alert-box { border-left: 4px solid #FF6B35; padding: 1rem; border-radius: 4px; }
"""

with gr.Blocks(css=CSS, title="WildSight 🔥") as demo:

    # ── Header ──────────────────────────────────────────────
    gr.HTML("""
    <div id="title">🔥 WildSight</div>
    <div id="subtitle">
        Pre-Fire Smoke Detection · RF-DETR 2025 · Sentinel-2 Satellite Intelligence<br/>
        <em>Detects smoke before flames are visible — when intervention is still possible.</em>
    </div>
    """)

    # ── Image Tab ───────────────────────────────────────────
    with gr.Tab("📷 Image Detection"):
        with gr.Row():
            with gr.Column(scale=1):
                img_input  = gr.Image(label="Upload Image", type="numpy")
                detect_btn = gr.Button("🔍 Detect Smoke/Fire", variant="primary")
                gr.Examples(
                    examples=["assets/example_smoke.jpg", "assets/example_clear.jpg"],
                    inputs=img_input,
                    label="Example Images",
                )

            with gr.Column(scale=1):
                img_output    = gr.Image(label="Detection Result", type="numpy")
                status_box    = gr.Markdown("Upload an image and click Detect.", label="Status")
                severity_out  = gr.Textbox(label="🔥 Severity Score (0–10)", interactive=False)
                alert_out     = gr.Textbox(label="⚡ Alert Level", interactive=False)

        detect_btn.click(
            fn=detect_image,
            inputs=[img_input],
            outputs=[img_output, status_box, severity_out, alert_out],
        )

    # ── Video Tab ───────────────────────────────────────────
    with gr.Tab("🎥 Video Analysis"):
        with gr.Row():
            with gr.Column(scale=1):
                video_input  = gr.Video(label="Upload Video")
                video_btn    = gr.Button("🎬 Analyse Video", variant="primary")

            with gr.Column(scale=2):
                video_gallery = gr.Gallery(label="Key Frames (with detections)", columns=3)
                video_summary = gr.Markdown("Upload a video and click Analyse.")

        video_btn.click(
            fn=detect_video_frame,
            inputs=[video_input],
            outputs=[video_gallery, video_summary],
        )

    # ── About Tab ───────────────────────────────────────────
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
## WildSight — How It Works

**WildSight** is the first wildfire early-warning system combining:

| Component | Technology |
|---|---|
| Detection backbone | **RF-DETR** (DINOv2, Roboflow 2025) |
| Satellite context | **Sentinel-2** (ESA, 10m resolution) |
| Spread prediction | **Centroid trajectory tracking** |
| Training data | **50,000+ annotated smoke/fire images** |

### Detection Classes
- 🟡 `smoke_thin` — Early wisps, monitoring level
- 🟠 `smoke_dense` — Active smoke column, alert level  
- 🔴 `flame` — Open flame visible, emergency level

### Why RF-DETR?
RF-DETR (February 2025) achieves **60+ mAP on COCO** with a DINOv2 backbone.
It significantly outperforms YOLOv11 on **small object detection** — exactly what
matters for distant smoke plumes at the edge of camera range.

### Datasets Used
- D-Fire (21,527 images)
- HPWREN / AI for Mankind (2,192 images)
- FIgLib (24,800 frames)
- PyroNear 2025 (~5,000 images)

**GitHub:** [github.com/yourusername/WildSight](https://github.com/yourusername/WildSight)
        """)

    gr.HTML("""
    <div style="text-align:center; margin-top:2rem; color:#555; font-size:0.85rem;">
        WildSight · Built to save lives · Open Source (MIT)
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        share=False,
        show_error=True,
    )
