"""Lunar DEM loaders, binary float32 heightfield writer, and crater SFD generator.

Supports loading external elevation models (.npy/.npz, ESRI ASCII .asc/.grd,
16/32-bit GeoTIFF .tif/.tiff, and NASA PDS3 .img/.lbl DTM products), resampling
to the simulation grid, and writing MuJoCo's native binary float32 heightfield
format without 8-bit PNG quantization.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def write_heightfield_bin(path: str | Path, H: np.ndarray) -> dict:
    """Write MuJoCo binary float32 heightfield (nrow, ncol int32 LE + float32 data).

    Row 0 corresponds to the local -Y edge, matching ``H[j, i]`` where
    ``y = j * spacing`` (unlike PNG, binary heightfields are NOT flipped).
    """
    arr = np.asarray(H, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D heightfield array, got shape {arr.shape}")
    nrow, ncol = arr.shape
    hmin = float(np.min(arr))
    hmax = float(np.max(arr))
    relief = hmax - hmin
    if relief > 0.0:
        norm = ((arr - hmin) / relief).astype("<f4")
    else:
        norm = np.zeros((nrow, ncol), dtype="<f4")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<ii", int(nrow), int(ncol)))
        f.write(np.ascontiguousarray(norm, dtype="<f4").tobytes())

    return {
        "path": str(out_path),
        "nrow": int(nrow),
        "ncol": int(ncol),
        "relief_m": relief,
        "hfield_format": "float32",
    }


def _fill_nodata(arr: np.ndarray, nodata: float | None = None) -> tuple[np.ndarray, int]:
    out = np.array(arr, dtype=np.float64, copy=True)
    invalid = ~np.isfinite(out)
    if nodata is not None and math.isfinite(nodata):
        if abs(nodata) > 1e10:
            invalid |= np.isclose(out, nodata, rtol=1e-6, atol=1.0)
        else:
            invalid |= np.isclose(out, nodata, rtol=1e-6, atol=1e-9)
    n_invalid = int(np.count_nonzero(invalid))
    if n_invalid > 0:
        if n_invalid == out.size:
            out.fill(0.0)
        else:
            fill_val = float(np.median(out[~invalid]))
            out[invalid] = fill_val
    return out, n_invalid


def _parse_pds3_header(text: str) -> dict[str, str]:
    params = {}
    end_match = re.search(r"(?:^|\s)END(?:\s|$)", text)
    block = text[: end_match.start()] if end_match else text
    for line in block.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            cleaned = v.strip().strip('"').strip()
            params[k.strip().upper()] = cleaned
    return params


def _extract_numeric_token(val: str | None) -> float | None:
    if val is None:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", val)
    return float(m.group(0)) if m else None


def _load_pds3_dtm(path: Path) -> tuple[np.ndarray, dict]:
    raw = path.read_bytes()
    header_probe = raw[: min(len(raw), 65536)].decode("ascii", errors="replace")
    params = _parse_pds3_header(header_probe)

    if "LINES" not in params or "LINE_SAMPLES" not in params:
        for cand in (path.with_suffix(".lbl"), path.with_suffix(".LBL")):
            if cand.exists():
                params.update(_parse_pds3_header(cand.read_text(errors="replace")))
                data_offset = 0
                break
        else:
            raise ValueError(f"PDS3 file {path} lacks LINES/LINE_SAMPLES metadata")
    else:
        record_bytes = int(
            _extract_numeric_token(params.get("RECORD_BYTES")) or int(params["LINE_SAMPLES"])
        )
        img_ptr = params.get("^IMAGE", "1")
        if "<BYTES>" in img_ptr.upper():
            data_offset = int(_extract_numeric_token(img_ptr) or 1) - 1
        else:
            rec_num = int(_extract_numeric_token(img_ptr) or 1)
            data_offset = max(0, (rec_num - 1) * record_bytes)

    if "^IMAGE" not in params and data_offset != 0:
        data_offset = 0

    lines = int(params["LINES"])
    cols = int(params["LINE_SAMPLES"])
    bits = int(params.get("SAMPLE_BITS", "32"))
    stype = params.get("SAMPLE_TYPE", "PC_REAL").upper()

    if "REAL" in stype or "FLOAT" in stype:
        if bits == 32:
            dt = np.dtype("<f4") if ("PC" in stype or "LSB" in stype) else np.dtype(">f4")
        elif bits == 64:
            dt = np.dtype("<f8") if ("PC" in stype or "LSB" in stype) else np.dtype(">f8")
        else:
            raise ValueError(f"Unsupported PDS3 float SAMPLE_BITS={bits}")
    elif "UNSIGNED" in stype:
        base = "u"
        endian = "<" if ("LSB" in stype or "PC" in stype) else ">"
        dt = np.dtype(f"{endian}{base}{bits // 8}")
    else:
        base = "i"
        endian = "<" if ("LSB" in stype or "PC" in stype) else ">"
        dt = np.dtype(f"{endian}{base}{bits // 8}")

    nbytes = lines * cols * dt.itemsize
    buf = raw[data_offset : data_offset + nbytes]
    if len(buf) < nbytes:
        raise ValueError(
            f"Truncated PDS3 image data in {path}: expected {nbytes} bytes, got {len(buf)}"
        )

    arr = np.frombuffer(buf, dtype=dt).reshape((lines, cols)).astype(np.float64)
    nodata = None
    for key in ("MISSING_CONSTANT", "INVALID_CONSTANT"):
        if key in params:
            nodata = _extract_numeric_token(params[key])
            break
    arr, n_filled = _fill_nodata(arr, nodata=nodata)

    scale = _extract_numeric_token(params.get("SCALING_FACTOR")) or 1.0
    offset = _extract_numeric_token(params.get("OFFSET")) or 0.0
    arr = np.flipud(arr * scale + offset)
    return arr, {"source_format": "pds3", "source_shape": [lines, cols], "nodata_filled": n_filled}


def _load_esri_ascii(path: Path) -> tuple[np.ndarray, dict]:
    lines = path.read_text().splitlines()
    header: dict[str, float] = {}
    body_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) == 2 and parts[0].lower() in {
            "ncols",
            "nrows",
            "xllcorner",
            "xllcenter",
            "yllcorner",
            "yllcenter",
            "cellsize",
            "nodata_value",
        }:
            header[parts[0].lower()] = float(parts[1])
            body_start = idx + 1
        else:
            break
    nrows = int(header["nrows"])
    ncols = int(header["ncols"])
    nodata = header.get("nodata_value")
    raw_vals = np.loadtxt(lines[body_start:], dtype=np.float64).reshape((nrows, ncols))
    # ESRI ASCII row 0 is north (+Y) edge; flip vertically so row 0 is -Y.
    arr = np.flipud(raw_vals)
    arr, n_filled = _fill_nodata(arr, nodata=nodata)
    meta = {
        "source_format": "esri_ascii",
        "source_shape": [nrows, ncols],
        "source_cellsize_m": header.get("cellsize"),
        "nodata_filled": n_filled,
    }
    return arr, meta


def _load_geotiff(path: Path, nodata: float | None = None) -> tuple[np.ndarray, dict]:
    from PIL import Image

    with Image.open(path) as img:
        raw = np.asarray(img)
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        tag_nodata = nodata
        tags = getattr(img, "tag_v2", None)
        if tag_nodata is None and tags is not None and 42113 in tags:
            tag_nodata = _extract_numeric_token(str(tags[42113]))
    # Image row 0 is top (+Y); flip vertically to local -Y at row 0.
    arr = np.flipud(raw.astype(np.float64))
    arr, n_filled = _fill_nodata(arr, nodata=tag_nodata)
    return arr, {
        "source_format": "geotiff",
        "source_shape": list(raw.shape),
        "nodata_filled": n_filled,
    }


def load_dem(
    path: str | Path,
    *,
    target_size: int = 128,
    spacing_m: float = 1.0,
    nodata: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Load an external DEM (.npy, .npz, .asc, .grd, .tif, .tiff, .img),

    fill nodata, resample to ``(target_size, target_size)``, and shift ``min`` to 0.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DEM file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".npy":
        arr = np.asarray(np.load(p), dtype=np.float64)
        arr, n_filled = _fill_nodata(arr, nodata=nodata)
        meta = {"source_format": "npy", "source_shape": list(arr.shape), "nodata_filled": n_filled}
    elif ext == ".npz":
        z = np.load(p)
        key = z.files[0]
        arr = np.asarray(z[key], dtype=np.float64)
        arr, n_filled = _fill_nodata(arr, nodata=nodata)
        meta = {"source_format": "npz", "source_shape": list(arr.shape), "nodata_filled": n_filled}
    elif ext in (".asc", ".grd"):
        arr, meta = _load_esri_ascii(p)
    elif ext in (".tif", ".tiff"):
        arr, meta = _load_geotiff(p, nodata=nodata)
    elif ext == ".img":
        arr, meta = _load_pds3_dtm(p)
    else:
        raise ValueError(f"Unsupported DEM extension {ext!r} for {p}")

    if arr.shape != (target_size, target_size):
        factors = (target_size / arr.shape[0], target_size / arr.shape[1])
        arr = zoom(arr, factors, order=1, mode="nearest")

    H = arr - float(np.min(arr))
    meta.update(
        {
            "dem_path": str(p),
            "target_shape": [int(target_size), int(target_size)],
            "spacing_m": float(spacing_m),
            "relief_m": float(np.max(H) - np.min(H)),
        }
    )
    return H.astype(np.float64), meta


def make_lunar_sfd_dem(
    n: int = 128,
    spacing_m: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthetic lunar terrain following a power-law crater SFD + boulders.

    Generates a realistic regolith surface with:
      - Power-law crater diameters N(>D) ~ D^-2.5 (D in [4, 34] m), d/D ~= 0.15
        parabolic bowls and ejecta rims,
      - Multi-scale correlated roughness,
      - Scattered boulders (D in [0.8, 2.6] m),
      - Gentle regional tilt (~2.5 deg), shifted so min(H) == 0.0.
    """
    rng = np.random.default_rng(seed)
    span = (n - 1) * spacing_m
    xs = np.arange(n, dtype=np.float64) * spacing_m
    ys = np.arange(n, dtype=np.float64) * spacing_m
    xg, yg = np.meshgrid(xs, ys)

    # Multi-scale band-limited noise + gentle 2.5 deg regional slope
    raw_noise = rng.normal(0.0, 1.0, size=(n, n))
    broad = gaussian_filter(raw_noise, sigma=14.0, mode="reflect")
    medium = gaussian_filter(rng.normal(0.0, 1.0, size=(n, n)), sigma=4.0, mode="reflect")
    broad = broad / (np.std(broad) + 1e-12) * 0.85
    medium = medium / (np.std(medium) + 1e-12) * 0.25
    regional = 0.03 * (xg - 0.5 * span) + 0.02 * (yg - 0.5 * span)
    H = regional + broad + medium

    # Power-law craters: inverse-CDF Pareto on [4.0, 34.0] m with tail alpha = 2.5
    d_min, d_max, alpha = 4.0, 34.0, 2.5
    n_craters = 45
    u = rng.uniform(0.0, 1.0, size=n_craters)
    cdf_hi = (d_min / d_max) ** alpha
    diams = d_min * (1.0 - u * (1.0 - cdf_hi)) ** (-1.0 / alpha)
    cxs = rng.uniform(0.05 * span, 0.95 * span, size=n_craters)
    cys = rng.uniform(0.05 * span, 0.95 * span, size=n_craters)

    for cx, cy, diam in zip(cxs, cys, diams, strict=True):
        rad = 0.5 * diam
        depth = 0.14 * diam
        dist = np.hypot(xg - cx, yg - cy)
        rn = dist / rad
        bowl = np.where(rn <= 1.0, depth * (1.0 - rn**2), 0.0)
        rim = 0.20 * depth * np.exp(-(((dist - 1.15 * rad) / (0.28 * rad)) ** 2))
        H = H - bowl + rim

    # Scattered boulders
    n_boulders = 28
    b_diams = rng.uniform(0.8, 2.6, size=n_boulders)
    bxs = rng.uniform(0.05 * span, 0.95 * span, size=n_boulders)
    bys = rng.uniform(0.05 * span, 0.95 * span, size=n_boulders)
    for bx, by, bd in zip(bxs, bys, b_diams, strict=True):
        dist = np.hypot(xg - bx, yg - by)
        H += (0.22 * bd) * np.exp(-((dist / (0.5 * bd)) ** 2))

    H -= float(np.min(H))
    return H
