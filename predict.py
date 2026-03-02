"""
WildSight — Inference Module
============================
Run RF-DETR wildfire smoke detection on:
  - Single image
  - Video file
  - Live camera stream
  - Sentinel-2 satellite tile

Usage:
    from model.predict import WildSightPredictor

    predictor = WildSightPredictor(weights="weights/wildsight_rfdetr.pt")

    # Image
    result = predictor.predict_image("path/to/image.jpg")

    # Video
    predictor.predict_video("path/to/video.mp4", save_output=True)
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional, Union


# ── Class definitions ─────────────────────────────────────────────
CLASS_NAMES = {
    0: "smoke_thin",
    1: "smoke_dense",
    2: "flame",
}

# Color palette per class (BGR for OpenCV)
CLASS_COLORS = {
    "smoke_thin":  (200, 200, 100),   # pale yellow
    "smoke_dense": (50,  130, 255),   # orange
    "flame":       (0,   50,  255),   # red
}

# Alert levels per class
ALERT_LEVELS = {
    "smoke_thin":  "⚠️  MONITOR",
    "smoke_dense": "🚨 ALERT",
    "flame":       "🔴 EMERGENCY",
}


@dataclass
class Detection:
    """Single smoke/fire detection result."""
    class_name: str
    confidence: float
    bbox: List[int]           # [x1, y1, x2, y2] in pixels
    density_score: float      # 0.0–10.0 severity
    alert_level: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameResult:
    """Full result for one image or video frame."""
    detections: List[Detection]
    max_severity: float           # Highest density_score in frame
    dominant_class: Optional[str] # Class of highest-confidence detection
    frame_alert: str              # Overall frame alert level
    processing_time_ms: float


class WildSightPredictor:
    """
    RF-DETR based wildfire smoke detector.

    Args:
        weights: Path to fine-tuned RF-DETR .pt checkpoint
        conf_threshold: Minimum confidence to keep a detection
        device: 'cuda' or 'cpu'
    """

    def __init__(
        self,
        weights: str = "weights/wildsight_rfdetr.pt",
        conf_threshold: float = 0.35,
        device: str = "auto",
    ):
        self.conf_threshold = conf_threshold
        self.device = self._resolve_device(device)
        self.model = self._load_model(weights)
        self.density_grader = SmokeGrader()
        print(f"✅ WildSightPredictor ready | device={self.device} | conf≥{conf_threshold}")

    # ── Core Prediction ───────────────────────────────────────────

    def predict_image(self, image: Union[str, np.ndarray]) -> FrameResult:
        """
        Detect smoke/fire in a single image.

        Args:
            image: File path (str) or BGR numpy array

        Returns:
            FrameResult with all detections and severity scores
        """
        import time

        if isinstance(image, str):
            frame = cv2.imread(image)
            if frame is None:
                raise FileNotFoundError(f"Cannot load image: {image}")
        else:
            frame = image.copy()

        t0 = time.perf_counter()

        # RF-DETR inference
        raw_detections = self.model.predict(frame, confidence=self.conf_threshold)

        # Parse and enrich detections
        detections = []
        for det in raw_detections:
            class_name    = CLASS_NAMES.get(det.class_id, "unknown")
            density_score = self.density_grader.score(frame, det.bbox, class_name)
            detections.append(Detection(
                class_name    = class_name,
                confidence    = round(float(det.confidence), 3),
                bbox          = [int(x) for x in det.bbox],
                density_score = density_score,
                alert_level   = ALERT_LEVELS.get(class_name, "UNKNOWN"),
            ))

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return self._build_frame_result(detections, elapsed_ms)

    def predict_video(
        self,
        source: Union[str, int] = 0,
        save_output: bool = False,
        output_path: str = "results/output.mp4",
        display: bool = True,
    ) -> None:
        """
        Run detection on a video file or live camera feed.

        Args:
            source: File path or camera index (0 = default webcam)
            save_output: Whether to write annotated video
            output_path: Where to save the output video
            display: Show live preview window
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        writer = None
        if save_output:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(
                output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

        frame_count = 0
        print(f"\n🎥 Processing video: {source}")
        print("   Press Q to quit\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                result = self.predict_image(frame)
                annotated = self._annotate_frame(frame, result)

                if writer:
                    writer.write(annotated)
                if display:
                    cv2.imshow("WildSight 🔥", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"   Frame {frame_count:>5} | Alert: {result.frame_alert} | "
                          f"Severity: {result.max_severity:.1f}/10")
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            print(f"\n✅ Done. Processed {frame_count} frames.")
            if save_output:
                print(f"   Saved to: {output_path}")

    # ── Annotation ────────────────────────────────────────────────

    def _annotate_frame(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw bounding boxes, labels, and severity overlay on frame."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw detections
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS.get(det.class_name, (255, 255, 255))

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"{det.class_name} {det.confidence:.2f} | D:{det.density_score:.1f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Severity overlay (top-right corner)
        overlay_text = [
            f"Alert: {result.frame_alert}",
            f"Severity: {result.max_severity:.1f}/10",
            f"Detections: {len(result.detections)}",
            f"FPS: {1000/max(result.processing_time_ms, 1):.0f}",
        ]
        for i, txt in enumerate(overlay_text):
            cv2.putText(annotated, txt, (w - 280, 30 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return annotated

    # ── Helpers ───────────────────────────────────────────────────

    def _build_frame_result(self, detections: List[Detection], elapsed_ms: float) -> FrameResult:
        if not detections:
            return FrameResult(
                detections=[],
                max_severity=0.0,
                dominant_class=None,
                frame_alert="✅ CLEAR",
                processing_time_ms=round(elapsed_ms, 2),
            )

        max_det = max(detections, key=lambda d: d.confidence)
        max_sev = max(d.density_score for d in detections)

        return FrameResult(
            detections=detections,
            max_severity=round(max_sev, 2),
            dominant_class=max_det.class_name,
            frame_alert=max_det.alert_level,
            processing_time_ms=round(elapsed_ms, 2),
        )

    def _load_model(self, weights: str):
        """Load fine-tuned RF-DETR model from checkpoint."""
        try:
            from rfdetr import RFDETRBase
        except ImportError:
            raise ImportError("Run: pip install rfdetr")

        if not Path(weights).exists():
            print(f"⚠️  Weights not found at {weights}")
            print("    Run: python scripts/download_weights.py")
            print("    Or train from scratch: python model/train.py")
            print("    Loading base RF-DETR (untrained) for demo...\n")
            return RFDETRBase(num_classes=3)

        return RFDETRBase.from_pretrained(weights, num_classes=3)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device


class SmokeGrader:
    """
    Assigns a density severity score (0.0–10.0) to each detected smoke region.

    Scoring factors:
      - Class (flame > dense > thin)
      - Detection confidence
      - Relative bbox area (larger = more critical)
    """

    CLASS_BASE_SCORE = {
        "smoke_thin":  2.0,
        "smoke_dense": 6.0,
        "flame":       9.0,
    }

    def score(self, frame: np.ndarray, bbox: list, class_name: str) -> float:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bbox_area   = (x2 - x1) * (y2 - y1)
        frame_area  = h * w
        area_ratio  = min(bbox_area / max(frame_area, 1), 1.0)

        base  = self.CLASS_BASE_SCORE.get(class_name, 1.0)
        bonus = area_ratio * 3.0   # up to +3 for large smoke regions

        return round(min(base + bonus, 10.0), 2)
