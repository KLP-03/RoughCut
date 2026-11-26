"""Write a 3D LUT (.cube) that turns Sony S-Log3 / S-Gamut3.Cine footage into a clean Rec.709 picture.

Built from Sony's published S-Log3 curve and S-Gamut3.Cine primaries, then a gentle filmic tone curve,
so it needs no downloaded LUT files. Resolve can use the same .cube (SetLUT) as ffmpeg (lut3d), which keeps
the Resolve timeline and the review MP4 looking the same.

    python -m roughcut.series.lut OUT.cube [--exposure 1.0] [--contrast 1.08] [--saturation 1.0]
"""
import argparse
from pathlib import Path

import numpy as np

SG3C_TO_XYZ = np.array([[0.5990839208, 0.2489255161, 0.1024464902],
                        [0.2150758201, 0.8850685017, -0.1001443219],
                        [-0.0320658495, -0.0276583907, 1.1487819910]])
XYZ_TO_709 = np.array([[3.2404542, -1.5371385, -0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [0.0556434, -0.2040259, 1.0572252]])
SG3C_TO_709 = XYZ_TO_709 @ SG3C_TO_XYZ


def slog3_to_linear(x: np.ndarray) -> np.ndarray:
    """Sony S-Log3 code value (0..1) to scene linear reflectance (0.18 = mid grey)."""
    cv = x * 1023.0
    hi = (10.0 ** ((cv - 420.0) / 261.5)) * (0.18 + 0.01) - 0.01
    lo = (cv - 95.0) * 0.01125 / (171.2102946929 - 95.0)
    return np.where(cv >= 171.2102946929, hi, lo)


def tone(lin: np.ndarray, exposure: float, contrast: float) -> np.ndarray:
    """Scene linear to display 0..1: exposure, soft shoulder, 2.4 display gamma, contrast pivot at mid grey."""
    y = np.maximum(lin * exposure, 0.0)
    w = 8.0
    y = y * (1.0 + y / (w * w)) / (1.0 + y)          # extended Reinhard: keeps highlights from clipping hard
    y = y / (0.18 * (1 + 0.18 / (w * w)) / 1.18) * 0.18  # put mid grey back at 0.18 after the shoulder
    d = np.clip(y, 0, None) ** (1 / 2.4)
    pivot = 0.18 ** (1 / 2.4)
    d = pivot + (d - pivot) * contrast
    return np.clip(d, 0.0, 1.0)


def transform(rgb: np.ndarray, exposure=1.0, contrast=1.08, saturation=1.0) -> np.ndarray:
    lin = slog3_to_linear(rgb)
    lin = lin @ SG3C_TO_709.T
    out = tone(lin, exposure, contrast)
    if saturation != 1.0:
        luma = out @ np.array([0.2126, 0.7152, 0.0722])
        out = np.clip(luma[..., None] + (out - luma[..., None]) * saturation, 0, 1)
    return out


def write_cube(path: Path, size=33, **kw) -> Path:
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")    # .cube order: red changes fastest
    rgb = np.stack([r, gg, b], axis=-1).reshape(-1, 3)
    out = transform(rgb, **kw)
    lines = [f'TITLE "roughcut SLog3 SGamut3.Cine to Rec709"', f"LUT_3D_SIZE {size}"]
    lines += [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in out]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--contrast", type=float, default=1.08)
    ap.add_argument("--saturation", type=float, default=1.0)
    a = ap.parse_args(argv)
    print(write_cube(a.out, exposure=a.exposure, contrast=a.contrast, saturation=a.saturation))


if __name__ == "__main__":
    main()
