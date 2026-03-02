"""
WildSight — Smoke Spread Estimator
====================================
Tracks smoke plume movement across video frames to estimate:
  - Spread direction (degrees: 0 = North, 90 = East)
  - Spread velocity (pixels/frame → converted to km/h with camera calibration)
  - Predicted spread polygon (where fire will reach in next N minutes)

This is what makes WildSight unique beyond simple detection —
actionable spread prediction for evacuation and resource deployment.

Usage:
    from pipeline.spread_estimator import SpreadEstimator

    estimator = SpreadEstimator()
    estimator.update(frame_result)         # call each frame
    spread = estimator.get_spread_vector() # get direction + velocity
"""

import numpy as np
import cv2
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple
import math


@dataclass
class SpreadVector:
    """Smoke spread prediction for a given moment."""
    direction_deg: float          # 0=North, 90=East, 180=South, 270=West
    direction_label: str          # "NE", "SW", etc.
    velocity_px_per_frame: float  # raw pixel velocity
    velocity_kmh: float           # calibrated if camera specs known
    confidence: float             # 0–1, based on detection consistency
    predicted_polygon: Optional[np.ndarray]  # risk area in image coords


class SpreadEstimator:
    """
    Tracks smoke bounding box centroids across frames to estimate spread.

    Approach:
      1. Maintain a sliding window of smoke centroid positions
      2. Fit a linear trend to centroid trajectory
      3. Extrapolate forward to predict spread area
      4. Compute compass direction from movement vector
    """

    COMPASS_DIRS = [
        (0,   "N"),  (45,  "NE"), (90,  "E"),  (135, "SE"),
        (180, "S"),  (225, "SW"), (270, "W"),  (315, "NW"),
    ]

    def __init__(
        self,
        window_frames: int = 30,         # How many frames to track
        min_detections: int = 5,         # Min frames needed for prediction
        px_per_km: float = None,         # Camera calibration (optional)
        fps: float = 25.0,               # Video FPS for velocity calc
    ):
        self.window       = window_frames
        self.min_det      = min_detections
        self.px_per_km    = px_per_km     # If None, velocity stays in px/frame
        self.fps          = fps

        # History: deque of (frame_idx, centroid_x, centroid_y, area, class)
        self.history: deque = deque(maxlen=window_frames)
        self.frame_idx: int = 0

    # ── Main Interface ────────────────────────────────────────────

    def update(self, detections: list) -> None:
        """
        Feed detections from current frame into the tracker.

        Args:
            detections: List of Detection objects from predict.py
        """
        self.frame_idx += 1

        if not detections:
            return

        # Use the highest-confidence detection as the "primary" smoke
        primary = max(detections, key=lambda d: d.confidence)
        x1, y1, x2, y2 = primary.bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        area = (x2 - x1) * (y2 - y1)

        self.history.append({
            "frame":      self.frame_idx,
            "cx":         cx,
            "cy":         cy,
            "area":       area,
            "class_name": primary.class_name,
            "severity":   primary.density_score,
        })

    def get_spread_vector(self) -> Optional[SpreadVector]:
        """
        Compute spread direction and velocity from centroid history.

        Returns None if not enough data yet.
        """
        if len(self.history) < self.min_det:
            return None

        frames    = np.array([h["frame"] for h in self.history], dtype=float)
        cx_vals   = np.array([h["cx"]    for h in self.history], dtype=float)
        cy_vals   = np.array([h["cy"]    for h in self.history], dtype=float)

        # Linear regression on x and y separately (least squares trend)
        dx = self._linear_trend(frames, cx_vals)  # px/frame in x
        dy = self._linear_trend(frames, cy_vals)  # px/frame in y

        # Velocity magnitude
        velocity_px = math.sqrt(dx**2 + dy**2)

        # Direction: atan2 gives angle from positive-x-axis
        # Convert to compass (0=up=North in image, clockwise)
        angle_rad      = math.atan2(-dy, dx)  # negative dy because y increases downward
        angle_deg_math = math.degrees(angle_rad)
        compass_deg    = (90 - angle_deg_math) % 360  # convert math angle → compass

        direction_label = self._deg_to_compass(compass_deg)

        # Calibrated velocity
        if self.px_per_km and self.fps:
            velocity_kmh = (velocity_px / self.px_per_km) * self.fps * 3600
        else:
            velocity_kmh = 0.0  # unknown without calibration

        # Confidence: based on R² of linear fit + number of frames
        r2 = self._r_squared(frames, cx_vals, dx) * self._r_squared(frames, cy_vals, dy)
        confidence = min(r2 * (len(self.history) / self.window), 1.0)

        # Predicted spread polygon (project centroid N frames forward)
        polygon = self._predict_polygon(cx_vals[-1], cy_vals[-1], dx, dy)

        return SpreadVector(
            direction_deg   = round(compass_deg, 1),
            direction_label = direction_label,
            velocity_px_per_frame = round(velocity_px, 3),
            velocity_kmh    = round(velocity_kmh, 2),
            confidence      = round(confidence, 3),
            predicted_polygon = polygon,
        )

    def draw_spread_arrow(
        self,
        frame: np.ndarray,
        spread: SpreadVector,
        origin: Tuple[int, int] = None,
        arrow_len: int = 120,
    ) -> np.ndarray:
        """
        Draw spread direction arrow on frame.

        Args:
            frame: BGR image
            spread: SpreadVector from get_spread_vector()
            origin: Arrow start point (defaults to frame center)
            arrow_len: Arrow length in pixels

        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        h, w = frame.shape[:2]
        if origin is None:
            origin = (w // 2, h // 2)

        # Convert compass direction to image vector
        compass_rad = math.radians(spread.direction_deg)
        dx = math.sin(compass_rad)    # x increases rightward
        dy = -math.cos(compass_rad)   # y increases downward (flip)

        end_x = int(origin[0] + dx * arrow_len)
        end_y = int(origin[1] + dy * arrow_len)

        # Arrow color: confidence-based (green → yellow → red)
        if spread.confidence > 0.7:
            color = (0, 200, 0)
        elif spread.confidence > 0.4:
            color = (0, 200, 255)
        else:
            color = (50, 50, 255)

        cv2.arrowedLine(annotated, origin, (end_x, end_y), color, 3, tipLength=0.3)

        # Label
        label = f"↑ {spread.direction_label} ({spread.direction_deg:.0f}°)"
        cv2.putText(annotated, label, (origin[0] + 10, origin[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw predicted polygon
        if spread.predicted_polygon is not None:
            cv2.polylines(annotated, [spread.predicted_polygon], True, (0, 50, 255), 2)
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [spread.predicted_polygon], (0, 50, 255))
            cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)

        return annotated

    # ── Math Helpers ──────────────────────────────────────────────

    @staticmethod
    def _linear_trend(x: np.ndarray, y: np.ndarray) -> float:
        """Return slope of least-squares linear fit (dy/dx per unit x)."""
        if len(x) < 2:
            return 0.0
        coeffs = np.polyfit(x, y, 1)
        return float(coeffs[0])

    @staticmethod
    def _r_squared(x: np.ndarray, y: np.ndarray, slope: float) -> float:
        """Compute R² for a linear fit."""
        if len(x) < 2:
            return 0.0
        intercept = y.mean() - slope * x.mean()
        y_pred    = slope * x + intercept
        ss_res    = np.sum((y - y_pred) ** 2)
        ss_tot    = np.sum((y - y.mean()) ** 2)
        if ss_tot == 0:
            return 1.0
        return max(0.0, 1 - ss_res / ss_tot)

    def _predict_polygon(
        self, cx: float, cy: float, dx: float, dy: float,
        horizon_frames: int = 150,   # 6 seconds at 25fps
        width_factor: float = 40.0,  # uncertainty cone width
    ) -> Optional[np.ndarray]:
        """
        Build a triangular spread risk polygon projecting movement forward.
        """
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            return None

        # Future centroid position
        fx = cx + dx * horizon_frames
        fy = cy + dy * horizon_frames

        # Perpendicular vector for cone width
        length = math.sqrt(dx**2 + dy**2) + 1e-6
        perp_x = -dy / length
        perp_y =  dx / length

        # Triangle: current position → two future corners
        half_w = width_factor * (horizon_frames / 50)
        pts = np.array([
            [int(cx), int(cy)],
            [int(fx + perp_x * half_w), int(fy + perp_y * half_w)],
            [int(fx - perp_x * half_w), int(fy - perp_y * half_w)],
        ], dtype=np.int32)

        return pts

    def _deg_to_compass(self, deg: float) -> str:
        """Convert compass degrees to 8-direction label."""
        deg = deg % 360
        closest = min(self.COMPASS_DIRS, key=lambda d: abs(d[0] - deg))
        return closest[1]
