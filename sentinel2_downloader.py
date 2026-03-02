"""
WildSight — Sentinel-2 Satellite Integration
=============================================
Downloads and processes Sentinel-2 multispectral tiles for a given
geographic region and date range via the ESA Copernicus Data Space API.

Key bands used:
  B02 (Blue),  B03 (Green), B04 (Red)  → True-color RGB
  B08 (NIR)                             → NDVI vegetation index
  B11 (SWIR)                            → Fire detection (hot spots)

NDVI = (NIR - Red) / (NIR + Red)
  → Low NDVI + high SWIR = dry vegetation = high fire risk

Usage:
    python satellite/sentinel2_downloader.py \
        --lat 37.5 --lon -120.2 \
        --date-start 2024-09-01 \
        --date-end 2024-09-10 \
        --output data/satellite/
"""

import argparse
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple
import numpy as np


# ── Sentinel-2 band definitions ───────────────────────────────────
BANDS = {
    "B02": {"name": "Blue",  "res_m": 10,  "role": "rgb"},
    "B03": {"name": "Green", "res_m": 10,  "role": "rgb"},
    "B04": {"name": "Red",   "res_m": 10,  "role": "rgb"},
    "B08": {"name": "NIR",   "res_m": 10,  "role": "ndvi"},
    "B11": {"name": "SWIR",  "res_m": 20,  "role": "fire"},
    "B12": {"name": "SWIR2", "res_m": 20,  "role": "fire"},
}


class Sentinel2Downloader:
    """
    Downloads Sentinel-2 L2A (atmospherically corrected) tiles via
    the Copernicus Data Space Ecosystem API (free, no credit card).

    Authentication:
        Register at: https://dataspace.copernicus.eu/
        Set env vars: COPERNICUS_USER and COPERNICUS_PASSWORD
    """

    API_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1"
    TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"

    def __init__(self, output_dir: str = "data/satellite"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._token: Optional[str] = None

    # ── Authentication ────────────────────────────────────────────

    def authenticate(self) -> str:
        """Get access token from Copernicus Data Space."""
        import requests

        user = os.environ.get("COPERNICUS_USER")
        pwd  = os.environ.get("COPERNICUS_PASSWORD")

        if not user or not pwd:
            raise EnvironmentError(
                "Set COPERNICUS_USER and COPERNICUS_PASSWORD environment variables.\n"
                "Register free at: https://dataspace.copernicus.eu/"
            )

        resp = requests.post(self.TOKEN_URL, data={
            "grant_type":    "password",
            "username":      user,
            "password":      pwd,
            "client_id":     "cdse-public",
        })
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        print("✅ Authenticated with Copernicus Data Space")
        return self._token

    # ── Search ────────────────────────────────────────────────────

    def search(
        self,
        lat: float,
        lon: float,
        date_start: str,
        date_end: str,
        max_cloud_pct: float = 20.0,
        limit: int = 5,
    ) -> list:
        """
        Search for Sentinel-2 L2A products covering a lat/lon point.

        Args:
            lat, lon: Center coordinates
            date_start, date_end: ISO date strings e.g. "2024-09-01"
            max_cloud_pct: Max cloud cover percentage (0–100)
            limit: Max results to return

        Returns:
            List of product metadata dicts
        """
        import requests

        # Build WKT point for spatial filter
        wkt_point = f"POINT ({lon} {lat})"

        filter_str = (
            f"Collection/Name eq 'SENTINEL-2' "
            f"and ContentDate/Start gt {date_start}T00:00:00.000Z "
            f"and ContentDate/Start lt {date_end}T23:59:59.000Z "
            f"and Attributes/OData.CSC.DoubleAttribute/any("
            f"att:att/Name eq 'cloudCover' and att/OData.CSC.DoubleAttribute/Value lt {max_cloud_pct}) "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt_point}')"
        )

        url = f"{self.API_URL}/Products?$filter={filter_str}&$top={limit}&$orderby=ContentDate/Start desc"

        headers = {}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        print(f"\n🔍 Searching Sentinel-2 tiles:")
        print(f"   Location  : {lat}°N, {lon}°E")
        print(f"   Period    : {date_start} → {date_end}")
        print(f"   Max cloud : {max_cloud_pct}%")

        resp = requests.get(url, headers=headers)
        resp.raise_for_status()
        products = resp.json().get("value", [])

        print(f"   Found     : {len(products)} tiles\n")

        for p in products:
            print(f"   📡 {p['Name']}")
            print(f"      Date      : {p['ContentDate']['Start'][:10]}")
            print(f"      Size      : {p.get('ContentLength', 0) / 1e9:.2f} GB")

        return products

    # ── Processing ────────────────────────────────────────────────

    @staticmethod
    def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Compute NDVI (Normalized Difference Vegetation Index).

        NDVI = (NIR - Red) / (NIR + Red)
        Range: -1 to +1
          > 0.4  : Dense healthy vegetation (high fire fuel)
          0.2–0.4: Sparse or stressed vegetation (dry = risk)
          < 0.2  : Bare soil, urban, water
        """
        red = red.astype(np.float32)
        nir = nir.astype(np.float32)
        denominator = nir + red
        denominator[denominator == 0] = 1e-6
        ndvi = (nir - red) / denominator
        return np.clip(ndvi, -1.0, 1.0)

    @staticmethod
    def compute_fire_index(swir: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Compute NBR (Normalized Burn Ratio) — detects active fire/burn scars.

        NBR = (NIR - SWIR) / (NIR + SWIR)
        Low NBR (< -0.1) → active fire or recent burn scar
        """
        swir = swir.astype(np.float32)
        nir  = nir.astype(np.float32)
        denominator = nir + swir
        denominator[denominator == 0] = 1e-6
        nbr = (nir - swir) / denominator
        return np.clip(nbr, -1.0, 1.0)

    @staticmethod
    def flag_high_risk_zones(ndvi: np.ndarray, nbr: np.ndarray) -> np.ndarray:
        """
        Identify pixels with:
          - Dry vegetation (low NDVI but not bare soil) AND
          - Possible thermal anomaly (low NBR)
        → These are pre-fire risk zones for early warning.

        Returns binary mask: 1 = high risk, 0 = normal
        """
        dry_veg   = (ndvi > 0.1) & (ndvi < 0.35)   # stressed/dry vegetation
        hot_spot  = nbr < 0.0                        # possible heat anomaly
        return (dry_veg & hot_spot).astype(np.uint8)

    def process_tile(self, tile_dir: Path) -> dict:
        """
        Process a downloaded Sentinel-2 tile directory.
        Computes NDVI, NBR, and risk mask.

        Returns:
            Dict with processed arrays and statistics
        """
        try:
            import rasterio
        except ImportError:
            raise ImportError("Run: pip install rasterio")

        print(f"\n⚙️  Processing tile: {tile_dir.name}")

        # Find band files (JP2 format in Sentinel-2)
        band_files = {}
        for band in ["B04", "B08", "B11"]:
            matches = list(tile_dir.rglob(f"*{band}*.jp2"))
            if matches:
                band_files[band] = matches[0]

        if len(band_files) < 3:
            print(f"   ⚠️  Missing bands in {tile_dir}. Found: {list(band_files.keys())}")
            return {}

        # Read bands
        arrays = {}
        for band, path in band_files.items():
            with rasterio.open(path) as src:
                arrays[band] = src.read(1).astype(np.float32) / 10000.0  # Scale to 0–1

        # Compute indices
        ndvi = self.compute_ndvi(arrays["B04"], arrays["B08"])
        nbr  = self.compute_fire_index(arrays["B11"], arrays["B08"])
        risk = self.flag_high_risk_zones(ndvi, nbr)

        stats = {
            "ndvi_mean":      float(ndvi.mean()),
            "ndvi_min":       float(ndvi.min()),
            "high_risk_pct":  float(risk.mean() * 100),
            "nbr_mean":       float(nbr.mean()),
        }

        print(f"   NDVI mean     : {stats['ndvi_mean']:.3f}")
        print(f"   NBR mean      : {stats['nbr_mean']:.3f}")
        print(f"   High-risk area: {stats['high_risk_pct']:.1f}%")

        return {
            "ndvi":  ndvi,
            "nbr":   nbr,
            "risk":  risk,
            "stats": stats,
        }


def main():
    parser = argparse.ArgumentParser(description="WildSight Sentinel-2 Downloader")
    parser.add_argument("--lat",         type=float, required=True,  help="Latitude")
    parser.add_argument("--lon",         type=float, required=True,  help="Longitude")
    parser.add_argument("--date-start",  type=str,   required=True,  help="Start date YYYY-MM-DD")
    parser.add_argument("--date-end",    type=str,   required=True,  help="End date YYYY-MM-DD")
    parser.add_argument("--max-cloud",   type=float, default=20.0,   help="Max cloud cover %")
    parser.add_argument("--output",      type=str,   default="data/satellite/")
    parser.add_argument("--search-only", action="store_true",        help="Only search, don't download")
    args = parser.parse_args()

    downloader = Sentinel2Downloader(output_dir=args.output)

    try:
        downloader.authenticate()
    except EnvironmentError as e:
        print(f"\n⚠️  {e}\n")
        print("Running in DEMO mode (search only)...")

    products = downloader.search(
        lat=args.lat,
        lon=args.lon,
        date_start=args.date_start,
        date_end=args.date_end,
        max_cloud_pct=args.max_cloud,
    )

    if not products:
        print("❌ No tiles found. Try a wider date range or higher cloud threshold.")
        return

    if not args.search_only:
        print("\n💡 To download tiles, use the Copernicus Browser or sentinelhub-py:")
        print("   pip install sentinelhub")
        print("   See notebooks/01_EDA.ipynb for a full download walkthrough.")


if __name__ == "__main__":
    main()
