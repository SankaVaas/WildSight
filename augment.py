"""
WildSight — Smoke-Specific Data Augmentation
=============================================
Standard augmentations (flip, rotate, etc.) + domain-specific
transforms that simulate real wildfire imaging conditions:

  1. Haze simulation     — Reduces visibility like smoke-filled air
  2. Sun glare overlay   — PTZ cameras in direct sunlight
  3. Compression noise   — Streaming video artifacts
  4. Night/thermal       — Low-light and thermal camera simulation
  5. Motion blur         — Moving smoke in wind

These augmentations are crucial because most smoke datasets are
biased toward clear daytime conditions.
"""

import cv2
import numpy as np
import random
from typing import Tuple


class WildSightAugmentor:
    """
    Applies smoke-environment-specific augmentations.

    Usage:
        aug = WildSightAugmentor(p=0.5)
        augmented_image = aug(image)
        # or with bbox:
        augmented_image, augmented_bboxes = aug.apply(image, bboxes)
    """

    def __init__(self, p: float = 0.5):
        """
        Args:
            p: Probability of applying each augmentation
        """
        self.p = p

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.apply(image)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply random combination of augmentations."""
        if random.random() < self.p:
            image = self.haze_simulation(image)
        if random.random() < self.p * 0.4:
            image = self.sun_glare(image)
        if random.random() < self.p * 0.5:
            image = self.compression_noise(image)
        if random.random() < self.p * 0.3:
            image = self.low_light(image)
        if random.random() < self.p * 0.4:
            image = self.motion_blur(image)
        if random.random() < self.p * 0.6:
            image = self.color_jitter(image)
        return image

    # ── Domain-Specific Augmentations ────────────────────────────

    def haze_simulation(
        self,
        image: np.ndarray,
        intensity: float = None,
    ) -> np.ndarray:
        """
        Simulate atmospheric haze/smoke reducing visibility.
        Blends image with a warm white fog layer.

        Args:
            image: BGR image
            intensity: Haze strength 0.1–0.7 (random if None)
        """
        if intensity is None:
            intensity = random.uniform(0.1, 0.55)

        h, w = image.shape[:2]

        # Warm white haze (slightly yellowish like smoke)
        haze_color = np.array([220, 220, 200], dtype=np.float32)  # BGR warm white
        haze_layer = np.ones((h, w, 3), dtype=np.float32) * haze_color

        # Non-uniform haze (thicker at edges/top — mimics real smoke behavior)
        gradient = np.ones((h, w), dtype=np.float32)
        # Gradient: heavier haze at top (smoke rises)
        top_weight = np.linspace(1.2, 0.8, h).reshape(-1, 1)
        gradient  *= top_weight
        gradient   = np.clip(gradient, 0, 1)

        haze_layer *= gradient[:, :, np.newaxis]

        # Blend
        result = cv2.addWeighted(
            image.astype(np.float32),
            1 - intensity,
            haze_layer,
            intensity,
            0,
        )
        return np.clip(result, 0, 255).astype(np.uint8)

    def sun_glare(self, image: np.ndarray) -> np.ndarray:
        """
        Simulate sun glare on PTZ camera lens.
        Creates a bright circular bloom in a random corner.
        """
        h, w = image.shape[:2]

        # Random glare center (usually corners or top edge)
        cx = random.choice([0, w]) + random.randint(-w // 4, w // 4)
        cy = random.choice([0, h // 3]) + random.randint(-50, 50)
        radius = random.randint(w // 5, w // 2)

        overlay  = image.copy().astype(np.float32)
        glare    = np.zeros((h, w, 3), dtype=np.float32)

        # Radial gradient
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        mask = np.clip(1 - dist / radius, 0, 1) ** 2

        glare[:, :, 0] = mask * 255 * 0.6   # B
        glare[:, :, 1] = mask * 255 * 0.8   # G
        glare[:, :, 2] = mask * 255 * 1.0   # R

        intensity = random.uniform(0.2, 0.5)
        result    = cv2.addWeighted(overlay, 1 - intensity, glare, intensity, 0)
        return np.clip(result, 0, 255).astype(np.uint8)

    def compression_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Simulate JPEG/stream compression artifacts common in
        low-bandwidth camera feeds and drone video.
        """
        quality = random.randint(40, 75)
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, encoded = cv2.imencode(".jpg", image, encode_params)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    def low_light(self, image: np.ndarray) -> np.ndarray:
        """
        Simulate nighttime or dusk conditions (reduced brightness + noise).
        Important for detecting smoldering fires at night.
        """
        # Reduce brightness
        factor = random.uniform(0.2, 0.6)
        darkened = (image.astype(np.float32) * factor)

        # Add sensor noise
        noise = np.random.normal(0, random.uniform(5, 20), image.shape)
        result = darkened + noise

        return np.clip(result, 0, 255).astype(np.uint8)

    def motion_blur(self, image: np.ndarray, max_kernel: int = 15) -> np.ndarray:
        """
        Simulate motion blur from wind-blown smoke or moving drone camera.
        """
        kernel_size = random.choice([5, 7, 9, 11, 13, 15])
        kernel_size = min(kernel_size, max_kernel)
        angle       = random.uniform(0, 180)

        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[kernel_size // 2, :] = np.ones(kernel_size)
        kernel /= kernel_size

        # Rotate kernel by angle
        center = (kernel_size // 2, kernel_size // 2)
        M      = cv2.getRotationMatrix2D(center, angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        kernel /= (kernel.sum() + 1e-8)

        return cv2.filter2D(image, -1, kernel)

    def color_jitter(self, image: np.ndarray) -> np.ndarray:
        """
        Random brightness, contrast, saturation shifts.
        Smoke color varies significantly across datasets and lighting.
        """
        # Brightness
        beta = random.uniform(-40, 40)
        # Contrast
        alpha = random.uniform(0.7, 1.4)

        result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        # Saturation jitter via HSV
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= random.uniform(0.7, 1.3)
        hsv[:, :, 1]  = np.clip(hsv[:, :, 1], 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return result


if __name__ == "__main__":
    # Quick demo: apply all augmentations to a test image
    import sys

    if len(sys.argv) < 2:
        print("Usage: python data/augment.py <image_path>")
        print("Example: python data/augment.py assets/example_smoke.jpg")
        sys.exit(1)

    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Cannot load {img_path}")
        sys.exit(1)

    aug = WildSightAugmentor(p=1.0)

    results = {
        "original":         img,
        "haze_light":       aug.haze_simulation(img, 0.2),
        "haze_heavy":       aug.haze_simulation(img, 0.6),
        "sun_glare":        aug.sun_glare(img),
        "compression":      aug.compression_noise(img),
        "low_light":        aug.low_light(img),
        "motion_blur":      aug.motion_blur(img),
        "combined":         aug.apply(img),
    }

    for name, result in results.items():
        out_path = f"results/aug_{name}.jpg"
        cv2.imwrite(out_path, result)
        print(f"✅ Saved: {out_path}")
