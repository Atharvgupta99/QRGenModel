"""Forensically compare saved QR ControlNet outputs with the input QR.

CPU-only. Reads existing files under outputs/ and writes analysis artifacts
to outputs/diagnosis/. It does not run diffusion or modify the source images.
"""
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import qrcode
from qrcode.constants import ERROR_CORRECT_H
from qrcode.util import pattern_position

from generate import build_qr


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
DIAG = OUTPUTS / "diagnosis"
URL = "https://qrazy.onrender.com/?qr=900"
SIZE = 768


def qr_matrix(url):
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=16, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    return np.asarray(qr.modules, dtype=bool)


def sample_modules(image, count):
    """Sample the center of each module in the image's QR area, excluding quiet zone."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    # build_qr resizes all 41 cells (33 QR + 4-cell border on each side).
    # Sampling cell centers works with its NEAREST resize, including fractional
    # pixels per module at 768 px.
    coords = np.floor((np.arange(count) + 4.5) * arr.shape[0] / (count + 8)).astype(int)
    coords = np.clip(coords, 0, arr.shape[0] - 1)
    lum = (0.2126 * arr[coords[:, None], coords[None, :], 0]
           + 0.7152 * arr[coords[:, None], coords[None, :], 1]
           + 0.0722 * arr[coords[:, None], coords[None, :], 2])
    # The Monster condition uses #808080 for light modules; treat that as light.
    return lum < 96


def region_masks(n, version):
    finder_tl = np.zeros((n, n), dtype=bool)
    finder_tr = np.zeros_like(finder_tl)
    finder_bl = np.zeros_like(finder_tl)
    # Finder patterns only (7x7); separators are excluded from data below.
    finder_tl[:7, :7] = True
    finder_tr[:7, n - 7:] = True
    finder_bl[n - 7:, :7] = True
    finder = finder_tl | finder_tr | finder_bl
    reserved = np.zeros_like(finder)
    reserved[:8, :8] = True
    reserved[:8, n - 8:] = True
    reserved[n - 8:, :8] = True
    timing = np.zeros_like(finder)
    timing[6, 8:n - 8] = True
    timing[8:n - 8, 6] = True

    reserved |= timing
    # Format information cells around the upper-left finder.
    for i in range(9):
        if i != 6:
            reserved[8, i] = True
            reserved[i, 8] = True
    # The other two copies of format information.
    for i in range(8):
        reserved[8, n - 1 - i] = True
        reserved[n - 1 - i, 8] = True
    # Fixed dark module.
    reserved[n - 8, 8] = True
    # Alignment patterns are structural modules, not payload data.
    for cy in pattern_position(version):
        for cx in pattern_position(version):
            if (cx < 9 and cy < 9) or (cx > n - 9 and cy < 9) or (cx < 9 and cy > n - 9):
                continue
            reserved[cy - 2:cy + 3, cx - 2:cx + 3] = True
    return {
        "finder TL": finder_tl,
        "finder TR": finder_tr,
        "finder BL": finder_bl,
        "timing": timing,
        "data": ~reserved,
    }


def agreement(truth, observed, mask):
    return 100.0 * np.count_nonzero((truth == observed) & mask) / np.count_nonzero(mask)


def qr_visibility(image, count):
    """Return pure-module visibility % and mean HSV saturation %.

    For every QR module, inspect the central 50% square. A module is pure if
    its mean is near black (all channels <= 40) or near white (all channels
    >= 215, channel range <= 25), with luminance SD <= 18. Everything else is
    considered visually blended. Near-black saturation is ignored because HSV
    saturation is unstable for almost-black pixels.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    hsv_sat = np.asarray(image.convert("HSV"), dtype=np.float32)[:, :, 1] / 255.0
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    pure = 0
    saturation_sum = 0.0
    pixel_count = 0
    cell_w, cell_h = width / (count + 8), height / (count + 8)
    for row in range(count):
        y0 = (row + 4) * cell_h
        y1 = (row + 5) * cell_h
        top = max(0, int(np.floor(y0 + cell_h * 0.25)))
        bottom = min(height, max(top + 1, int(np.ceil(y1 - cell_h * 0.25))))
        for col in range(count):
            x0 = (col + 4) * cell_w
            x1 = (col + 5) * cell_w
            left = max(0, int(np.floor(x0 + cell_w * 0.25)))
            right = min(width, max(left + 1, int(np.ceil(x1 - cell_w * 0.25))))
            patch = rgb[top:bottom, left:right]
            if patch.size == 0:
                continue
            mean_rgb = patch.mean(axis=(0, 1))
            patch_lum = lum[top:bottom, left:right]
            flat = float(patch_lum.std()) <= (18 / 255.0)
            sat = float(hsv_sat[top:bottom, left:right].mean())
            black = float(mean_rgb.max()) <= (40 / 255.0)
            white = (float(mean_rgb.min()) >= (215 / 255.0)
                     and float(mean_rgb.max() - mean_rgb.min()) <= (25 / 255.0)
                     and sat <= 0.12)
            pure += int(flat and (black or white))
            saturation_sum += float(hsv_sat[top:bottom, left:right].sum())
            pixel_count += hsv_sat[top:bottom, left:right].size
    visibility = 100.0 * pure / (count * count)
    mean_saturation = 100.0 * saturation_sum / max(pixel_count, 1)
    return visibility, mean_saturation


def variants(image):
    result = {"full": image}
    result["512"] = image.resize((512, 512), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=90)
    buf.seek(0)
    result["JPEG90"] = Image.open(buf).convert("RGB")
    return result


def decode(image):
    arr = np.asarray(image.convert("RGB"))
    zx, cv = "unavailable", "unavailable"
    try:
        import zxingcpp
        values = [r.text for r in zxingcpp.read_barcodes(arr) if r.text]
        zx = values[0] if values else "FAIL"
    except Exception as exc:
        zx = f"error: {type(exc).__name__}"
    try:
        import cv2
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(arr)
        cv = text if text else "FAIL"
    except Exception as exc:
        cv = f"error: {type(exc).__name__}"
    return zx, cv


def fmt_decode(value):
    if value == URL:
        return "PASS"
    if value == "FAIL" or value == "unavailable":
        return value
    if value.startswith("error:"):
        return value
    return "OTHER: " + value.replace("|", "\\|")


def visual_diff(path, truth_image, attempt_image, truth, observed):
    module_size = 18
    panel_px = truth.shape[0] * module_size
    qr_true = truth_image.resize((panel_px, panel_px), Image.Resampling.NEAREST)
    qr_obs = attempt_image.resize((panel_px, panel_px), Image.Resampling.LANCZOS)
    heat = np.zeros((truth.shape[0], truth.shape[1], 3), dtype=np.uint8)
    heat[:] = (40, 150, 60)
    heat[truth != observed] = (230, 35, 35)
    panels = [qr_true, qr_obs,
              Image.fromarray(heat, "RGB").resize((panel_px, panel_px), Image.Resampling.NEAREST)]
    label_h = 34
    canvas = Image.new("RGB", (panels[0].width * 3, panels[0].height + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, panel) in enumerate(zip(("True QR", path.name, "Mismatch red / match green"), panels)):
        x = i * panel.width
        draw.text((x + 6, 8), title, fill="black")
        canvas.paste(panel, (x, label_h))
    canvas.save(path)


def parse_attempt(path):
    match = re.search(r"attempt_\d+_seed(-?\d+)_scale([0-9.]+)", path.stem)
    return (match.group(2), match.group(1)) if match else ("?", "?")


def main():
    DIAG.mkdir(parents=True, exist_ok=True)
    matrix = qr_matrix(URL)
    version = 1 + (matrix.shape[0] - 21) // 4
    masks = region_masks(matrix.shape[0], version)
    truth = matrix
    # Sanity check the same center sampler against build_qr's saved-style image.
    true_image = build_qr(URL, size=SIZE, gray_bg=True)
    sampled_control = sample_modules(true_image, matrix.shape[0])
    control_score = agreement(truth, sampled_control, np.ones_like(truth, bool))
    if control_score < 99.9:
        raise RuntimeError(f"QR sampler sanity check failed ({control_score:.2f}%); refusing to report.")

    files = [OUTPUTS / "control_qr.png"] + [
        p for p in sorted(OUTPUTS.glob("attempt_*.png")) if not p.stem.endswith("_repaired")]
    files = [p for p in files if p.is_file()]
    if not files or not (OUTPUTS / "control_qr.png").is_file():
        raise FileNotFoundError("Expected outputs/control_qr.png and saved attempt_*.png files")

    rows = []
    for path in files:
        image = Image.open(path).convert("RGB")
        observed = sample_modules(image, matrix.shape[0])
        total = agreement(truth, observed, np.ones_like(truth, bool))
        visibility, saturation = qr_visibility(image, matrix.shape[0])
        region_scores = {name: agreement(truth, observed, mask) for name, mask in masks.items()}
        finders = [region_scores[key] for key in ("finder TL", "finder TR", "finder BL")]
        finder_status = ", ".join(f"{label} {score:.1f}%" for label, score in zip(("TL", "TR", "BL"), finders))
        decodes = {name: decode(im) for name, im in variants(image).items()}
        scale, seed = ("—", "—") if path.name == "control_qr.png" else parse_attempt(path)
        rows.append({"path": path, "scale": scale, "seed": seed, "agreement": total,
                     "visibility": visibility, "saturation": saturation,
                     "regions": region_scores, "finders": finders, "finder_status": finder_status,
                     "decodes": decodes})
        if path.name != "control_qr.png":
            out = DIAG / f"{path.stem}_diagnosis.png"
            visual_diff(out, true_image, image, truth, observed)

    lines = ["# QR failure diagnosis", "", f"Expected URL: `{URL}`", "",
             f"QR structure: version {version}, {matrix.shape[0]}×{matrix.shape[1]} modules, error correction H.",
             f"Sampler sanity check: control QR = **{control_score:.2f}%** module agreement.",
             "Agreement classifies sampled luminance below 96 as dark; Monster's #808080 light modules classify as light.",
             "The data region excludes finder/separator, timing, format, fixed dark, and alignment modules.", "",
             "Decode cells show exact URL as PASS; other decoded text is shown as OTHER.", "",
             "QR visibility counts flat, near-black/near-white module centers; lower is less QR-like. ",
             "Mean saturation is a color/art proxy (HSV saturation, percent).", "",
             "| File | Scale | Seed | Agreement | QR visibility | Mean sat. | Finder TL / TR / BL | Timing | Data | Full ZXing / CV | 512 ZXing / CV | JPEG90 ZXing / CV |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|"]
    for row in rows:
        d = row["decodes"]
        decode_cell = lambda key, idx: fmt_decode(d[key][idx])
        lines.append(f"| `{row['path'].name}` | {row['scale']} | {row['seed']} | {row['agreement']:.1f}% | {row['visibility']:.1f}% | {row['saturation']:.1f}% | {row['finder_status']} | {row['regions']['timing']:.1f}% | {row['regions']['data']:.1f}% | {decode_cell('full', 0)} / {decode_cell('full', 1)} | {decode_cell('512', 0)} / {decode_cell('512', 1)} | {decode_cell('JPEG90', 0)} / {decode_cell('JPEG90', 1)} |")

    attempts = [r for r in rows if r["path"].name != "control_qr.png"]
    if attempts:
        old_names = {"attempt_01_seed42_scale1.1.png", "attempt_02_seed43_scale1.3.png",
                     "attempt_03_seed44_scale1.5.png", "attempt_04_seed7_scale1.0.png",
                     "attempt_05_seed123_scale1.3.png", "attempt_06_seed2026_scale1.5.png"}
        old_six = [row for row in attempts if row["path"].name in old_names]
        mean = lambda key: float(np.mean([r["regions"][key] for r in attempts]))
        finder_mean = float(np.mean([score for r in attempts for score in r["finders"]]))
        data_mean, timing_mean = mean("data"), mean("timing")
        if finder_mean < min(data_mean, timing_mean) - 5:
            dominant = (f"Finder patterns are the dominant failure: their mean module agreement is {finder_mean:.1f}% "
                        f"across the three finders, versus {timing_mean:.1f}% for timing and {data_mean:.1f}% for data. "
                        "This indicates the locator patterns needed by QR decoders are being altered most.")
        elif timing_mean < min(finder_mean, data_mean) - 5:
            dominant = (f"Timing patterns are the dominant failure: mean agreement is {timing_mean:.1f}%, versus "
                        f"{finder_mean:.1f}% for finders and {data_mean:.1f}% for data. This points to broken row/column "
                        "module rhythm despite comparatively preserved finder shapes.")
        elif data_mean < min(finder_mean, timing_mean) - 5:
            dominant = (f"Data-area corruption is the dominant failure: mean agreement is {data_mean:.1f}%, versus "
                        f"{finder_mean:.1f}% for finders and {timing_mean:.1f}% for timing. The structural landmarks "
                        "are relatively preserved, while payload modules are changed.")
        else:
            dominant = (f"The dominant failure is widespread module corruption rather than one isolated QR region: mean "
                        f"agreement is {np.mean([r['agreement'] for r in attempts]):.1f}% overall, with finder/timing/data "
                        f"means of {finder_mean:.1f}%/{timing_mean:.1f}%/{data_mean:.1f}%. No region is at least 5 points "
                        "worse than both others, consistent with broadly distributed module flips.")
        lines.extend(["", "## Conclusion", "", dominant])
        if old_six:
            baseline_best = min(old_six, key=lambda row: row["visibility"])
            lines.extend([f"Across the {len(old_six)} original attempts, QR visibility ranged from "
                          f"{min(r['visibility'] for r in old_six):.1f}% to "
                          f"{max(r['visibility'] for r in old_six):.1f}%; the least QR-visible baseline was "
                          f"`{baseline_best['path'].name}` at {baseline_best['visibility']:.1f}%. Lower is better."])
        failed_attempts = sum(not all(row["decodes"][name][0] == URL
                                      for name in ("full", "512", "JPEG90"))
                              for row in attempts)
        lines.extend([
                      f"{failed_attempts} of {len(attempts)} saved attempts failed at least one exact decode check; see the decode columns for the per-size results.",
                      "", "## Visual diffs", ""])
        for row in attempts:
            name = f"{row['path'].stem}_diagnosis.png"
            lines.append(f"- [{name}]({name})")
    (DIAG / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {DIAG / 'REPORT.md'} and {len(attempts)} visual diff image(s).")
    print(f"Control QR module agreement: {control_score:.2f}%")


if __name__ == "__main__":
    main()
