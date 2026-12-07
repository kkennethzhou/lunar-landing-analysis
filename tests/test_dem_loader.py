"""Tests for lunar DEM loaders, binary float32 heightfields, and SFD terrain."""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image

from lunar_lander.dem_loader import load_dem, make_lunar_sfd_dem, write_heightfield_bin
from lunar_lander.generate_world import make_heightmap, write_world
from lunar_lander.run_monte_carlo import _HFieldSampler, terrain_z_at


def test_load_dem_npy_and_npz(tmp_path):
    arr = np.linspace(10.0, 22.5, 64 * 64).reshape(64, 64)
    npy_p = tmp_path / "dem.npy"
    np.save(npy_p, arr)
    H, meta = load_dem(npy_p, target_size=128)
    assert H.shape == (128, 128)
    assert H.min() == 0.0
    assert abs(H.max() - 12.5) < 1e-6
    assert meta["source_format"] == "npy"

    npz_p = tmp_path / "dem.npz"
    np.savez(npz_p, elev=arr)
    H2, meta2 = load_dem(npz_p, target_size=128)
    assert np.allclose(H, H2)
    assert meta2["source_format"] == "npz"


def test_load_dem_esri_ascii_handles_nodata_and_orientation(tmp_path):
    # Top row in ESRI ASCII is +Y (high elevation = 20); bottom row is -Y (10).
    asc_p = tmp_path / "patch.asc"
    asc_p.write_text(
        "ncols 4\n"
        "nrows 4\n"
        "xllcorner 0.0\n"
        "yllcorner 0.0\n"
        "cellsize 1.0\n"
        "NODATA_value -9999\n"
        "20 20 20 20\n"
        "16 -9999 16 16\n"
        "13 13 13 13\n"
        "10 10 10 10\n"
    )
    H, meta = load_dem(asc_p, target_size=128)
    assert meta["source_format"] == "esri_ascii"
    assert meta["nodata_filled"] == 1
    assert H.min() == 0.0
    assert H[0, :].mean() < H[-1, :].mean()  # row 0 = -Y (10->0), row -1 = +Y (20->10)


def test_load_dem_float32_geotiff(tmp_path):
    tif_p = tmp_path / "lroc_crop.tif"
    arr = np.zeros((128, 128), dtype=np.float32)
    for r in range(128):
        # Top image rows (r near 0 -> +Y) higher than bottom rows (+Y increases northward)
        arr[r, :] = 100.0 + (127 - r) * 0.05
    Image.fromarray(arr, mode="F").save(tif_p)

    H, meta = load_dem(tif_p, target_size=128)
    assert meta["source_format"] == "geotiff"
    assert H.shape == (128, 128)
    assert abs(float(H[0, 64]) - 0.0) < 1e-4
    assert abs(float(H[127, 64]) - 127 * 0.05) < 1e-4


def test_load_dem_pds3_pc_real_with_scaling_and_nodata(tmp_path):
    img_p = tmp_path / "dtm_crop.img"
    record_bytes = 512
    lines, cols = 64, 64
    arr = np.full((lines, cols), 1000.0, dtype="<f4")
    arr[0, 0] = -32768.0
    arr[30:35, 30:35] = 1020.0
    label = (
        "PDS_VERSION_ID = PDS3\r\n"
        f"RECORD_BYTES = {record_bytes}\r\n"
        "^IMAGE = 2\r\n"
        f"LINES = {lines}\r\n"
        f"LINE_SAMPLES = {cols}\r\n"
        "SAMPLE_BITS = 32\r\n"
        "SAMPLE_TYPE = PC_REAL\r\n"
        "SCALING_FACTOR = 0.5\r\n"
        "OFFSET = 100.0\r\n"
        "MISSING_CONSTANT = -32768.0\r\n"
        "END\r\n"
    ).encode("ascii")
    header = label.ljust(record_bytes, b" ")
    img_p.write_bytes(header + arr.tobytes())

    H, meta = load_dem(img_p, target_size=128)
    assert meta["source_format"] == "pds3"
    assert meta["nodata_filled"] == 1
    assert H.min() == 0.0
    # 20.0 raw diff * 0.5 scaling factor = 10.0 m relief on the plateau
    assert 9.5 <= H.max() <= 10.05


def test_write_heightfield_bin_mujoco_exact_raycast(tmp_path):
    stats = write_world("nominal", tmp_path, hfield_format="float32")
    assert stats["hfield_format"] == "float32"
    assert stats["hfield_quantization_m"] == 0.0
    bin_path = tmp_path / "physics_mesh" / "lunar_heightfield.bin"
    assert bin_path.exists()

    model = mujoco.MjModel.from_xml_path(str(tmp_path / "lunar_world.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    H = make_heightmap("nominal")
    hf = _HFieldSampler(model, data)

    max_err_ray = 0.0
    for ix, iy in ((10, 20), (35, 90), (64, 64), (100, 45), (120, 115)):
        z_true = float(H[iy, ix])
        z_ray = terrain_z_at(model, data, float(ix), float(iy))
        z_samp = hf.z_at(float(ix), float(iy))
        max_err_ray = max(max_err_ray, abs(z_true - z_ray))
        assert abs(z_ray - z_samp) < 1e-10
    # Eliminates ~1.74 cm 8-bit PNG quantization down to float32 precision (< 1e-5 m).
    assert max_err_ray < 1e-4

    # Also test direct write_heightfield_bin return metadata
    meta = write_heightfield_bin(tmp_path / "direct.bin", np.ones((8, 8)))
    assert meta["relief_m"] == 0.0


def test_lunar_sfd_dem_properties_and_world(tmp_path):
    H1 = make_lunar_sfd_dem(n=128, seed=42)
    H2 = make_lunar_sfd_dem(n=128, seed=42)
    assert H1.shape == (128, 128)
    assert H1.min() == 0.0
    assert np.array_equal(H1, H2)
    stats = write_world("lunar_sfd", tmp_path, hfield_format="float32")
    assert stats["preset"] == "lunar_sfd"
    assert stats["hfield_format"] == "float32"
    assert stats["relief_m"] > 2.0
