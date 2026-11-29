"""Add prompt detail to a known scannable QR image; keep only strict passes."""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from diagnose import qr_visibility
from generate import (
    NEGATIVE, PRESETS, art_first_prompt, build_qr, check_url,
    load_pipeline, verify_image,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "SCAN_OK_sweep_scale1.8_strength0.65_guidance7.5_seed42.png")
    parser.add_argument("--url", default="https://qrazy.onrender.com/?qr=900")
    parser.add_argument("--url-timeout", type=float, default=30)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.45, 0.4, 0.35, 0.3])
    parser.add_argument("--scale", type=float, default=1.4)
    parser.add_argument("--skip-url-check", action="store_true")
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error(f"known-good source image not found: {args.source}")
    if not args.skip_url_check and not check_url(args.url, timeout=args.url_timeout):
        parser.error("QR URL could not be resolved")

    source_result = verify_image(args.source, args.url)
    if source_result["classification"] != "SCAN_OK":
        parser.error("source must pass the strict full-size, 512 px, and JPEG 90 ZXing checks")

    source = Image.open(args.source).convert("RGB")
    size = source.width
    control = build_qr(args.url, size=size, gray_bg=True)
    pipe = load_pipeline("monster", low_vram=True)
    prompt = art_first_prompt(PRESETS["shinchan"])
    output_dir = OUT / "beautify_trials"
    output_dir.mkdir(parents=True, exist_ok=True)
    modules = 33
    rows = []

    for index, strength in enumerate(args.strengths):
        t0 = time.monotonic()
        image = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            image=source,
            control_image=control,
            width=size,
            height=size,
            guidance_scale=7.5,
            controlnet_conditioning_scale=args.scale,
            strength=strength,
            num_inference_steps=30,
            generator=torch.manual_seed(4200 + index),
        ).images[0]
        candidate = output_dir / f"beautify_scale{args.scale}_strength{strength}_seed{4200 + index}.png"
        image.save(candidate)
        result = verify_image(candidate, args.url)
        checks = result["checks"]
        visibility, saturation = qr_visibility(image, modules)
        scan_class = result["classification"]
        saved = "not retained"
        if scan_class == "SCAN_OK":
            approved = OUT / f"SCAN_OK_beautified_strength{strength}_seed{4200 + index}.png"
            image.save(approved)
            saved = str(approved)
        rows.append((strength, scan_class, visibility, saturation, checks, candidate, saved,
                     time.monotonic() - t0))
        print(f"strength={strength}: {scan_class}; visibility={visibility:.1f}%; "
              f"saturation={saturation:.1f}%; saved={saved}")

    report = ["# Scannable-image beautify trial", "",
              f"Source: `{args.source}` (strict SCAN_OK verified before generation).",
              f"Prompt: `{prompt}`", f"Negative prompt: `{NEGATIVE}`",
              f"Control scale: {args.scale}; strengths: {args.strengths}; guidance: 7.5; steps: 30.",
              "Strict rule: exact ZXing URL match at full size, 512 px, and JPEG 90.", "",
              "| Strength | Classification | Visibility | Saturation | Full | 512 | JPEG90 | Candidate | Retained SCAN_OK |",
              "|---:|---|---:|---:|---|---|---|---|---|"]
    accepted = []
    for strength, classification, visibility, saturation, checks, candidate, saved, seconds in rows:
        full = "PASS" if checks.get("full", (None, False, None))[1] else "FAIL"
        small = "PASS" if checks.get("512px", (None, False, None))[1] else "FAIL"
        jpeg = "PASS" if checks.get("jpeg90", (None, False, None))[1] else "FAIL"
        report.append(f"| {strength} | **{classification}** | {visibility:.1f}% | {saturation:.1f}% | {full} | {small} | {jpeg} | `{candidate}` | `{saved}` |")
        if classification == "SCAN_OK":
            accepted.append((saved, visibility, saturation, strength))

    report.extend(["", f"Strict SCAN_OK candidates retained: {len(accepted)}.",
                   "The original source was not modified. A low QR-visibility score does not imply scannability."])
    (OUT / "beautify_results.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    if accepted:
        accepted.sort(key=lambda row: row[1])
        thumb, label_h = 300, 36
        sheet = Image.new("RGB", (thumb * 2, (thumb + label_h) * ((len(accepted) + 1) // 2)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (filename, visibility, saturation, strength) in enumerate(accepted):
            x, y = (i % 2) * thumb, (i // 2) * (thumb + label_h)
            im = Image.open(filename).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            draw.text((x + 4, y + thumb + 3),
                      f"SCAN_OK | strength {strength} | QR {visibility:.1f}%", fill="black")
        sheet.save(OUT / "beautify_gallery.png")
    print(f"Report: {OUT / 'beautify_results.md'}")
    if accepted:
        print(f"Gallery: {OUT / 'beautify_gallery.png'}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
