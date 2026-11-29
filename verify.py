"""Verify an artistic QR image actually decodes to the expected URL.

Checks, in order of importance:
  1. ZXing (zxing-cpp) — the decoder family most phone cameras use.
     If it passes here, it almost always passes on a phone.
  2. OpenCV QRCodeDetector — stricter; many artistic QRs fail this while
     still scanning fine on phones (the girl/balloons reference QR does
     exactly that). Reported, but not required for a PASS.
  3. The same decode at 512 px and after JPEG quality 90 — a code that only
     scans at full PNG size will fail when printed or shared.

Usage:
  python verify.py outputs/SCAN_OK_attempt_01_seed42_scale1.1.png
  python verify.py outputs/*.png --expected https://qrazy.onrender.com/?qr=900
"""
import argparse
import io
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageEnhance


def decode_zxing(img: Image.Image):
    try:
        import zxingcpp
        import numpy as np
    except Exception:
        return None
    arr = np.asarray(img.convert("RGB"))
    return [r.text for r in zxingcpp.read_barcodes(arr) if r.text]


def decode_opencv(img: Image.Image):
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    det = cv2.QRCodeDetector()
    try:
        text, _, _ = det.detectAndDecode(np.asarray(img.convert("RGB")))
    except cv2.error:
        return ""
    return text or ""


def image_variants(img: Image.Image):
    variants = {"full": img, "512px": img.resize((512, 512), Image.LANCZOS)}
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    variants["jpeg90"] = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return variants


def _url_match_key(value: str) -> str:
    """Normalize only URL scheme/hostname, which RFC semantics treat case-insensitively."""
    try:
        parts = urlsplit(value)
        if not parts.scheme or not parts.hostname:
            return value
        hostname = parts.hostname.lower()
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        if parts.port is not None:
            hostname = f"{hostname}:{parts.port}"
        if parts.username is not None:
            auth = parts.username
            if parts.password is not None:
                auth += f":{parts.password}"
            hostname = f"{auth}@{hostname}"
        return parts._replace(scheme=parts.scheme.lower(), netloc=hostname).geturl()
    except (ValueError, UnicodeError):
        return value


def run_checks(img: Image.Image, expected: str):
    checks = {}
    for name, variant in image_variants(img).items():
        z = decode_zxing(variant)
        o = decode_opencv(variant)
        expected_key = _url_match_key(expected)
        z_ok = any(_url_match_key(decoded) == expected_key for decoded in (z or []))
        opencv_ok = _url_match_key(o) == expected_key if o is not None and o else False
        checks[name] = {"zxing": z, "opencv": o, "zxing_ok": z_ok,
                        "opencv_ok": opencv_ok if o is not None else None,
                        "ok": z_ok if z is not None else opencv_ok}
    return checks


def classification(checks):
    full_ok = checks.get("full", {}).get("ok", False)
    strict_ok = all(checks.get(name, {}).get("ok", False)
                    for name in ("full", "512px", "jpeg90"))
    return "SCAN_OK" if strict_ok else "NEAR_MISS" if full_ok else "FAIL"


def print_checks(checks):
    for name in ("full", "512px", "jpeg90"):
        check = checks[name]
        z = check["zxing"]
        z_text = ("unavailable" if z is None else "PASS" if check["zxing_ok"]
                  else f"FAIL ({z})" if z else "FAIL (no decode)")
        o = check["opencv"]
        o_text = ("unavailable" if o is None else "PASS" if check["opencv_ok"]
                  else f"FAIL ({o})" if o else "FAIL (no decode)")
        print(f"  {name:7s} ZXing: {z_text} | OpenCV: {o_text}")


def enhance_threshold(img: Image.Image) -> Image.Image:
    import cv2

    contrasted = ImageEnhance.Contrast(img.convert("RGB")).enhance(1.8)
    gray = np.asarray(contrasted.convert("L"))
    block = min(31, min(gray.shape) if min(gray.shape) % 2 else min(gray.shape) - 1)
    block = max(3, block if block % 2 else block - 1)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, 5)
    return Image.fromarray(binary, mode="L").convert("RGB")


def repair_image(path: Path, original: Image.Image, expected: str):
    upscale = original.resize((1024, 1024), Image.LANCZOS)
    threshold = enhance_threshold(original)
    both = enhance_threshold(upscale)
    candidates = [("a: Lanczos upscale to 1024", upscale),
                  ("b: contrast + adaptive threshold", threshold),
                  ("c: upscale + contrast + adaptive threshold", both)]
    evaluated = []
    print("  Repair attempts:")
    for label, image in candidates:
        checks = run_checks(image, expected)
        status = classification(checks)
        evaluated.append((label, image, checks, status,
                          sum(bool(checks[name]["ok"]) for name in ("full", "512px", "jpeg90"))))
        print(f"    {label}: {status}")
        print_checks(checks)

    # Preserve the most useful candidate (most passing checks, first method on
    # ties) without replacing the source. A repaired filename is not a claim
    # that the strict rule passed; the sidecar records the outcome.
    best = max(evaluated, key=lambda item: item[4])
    repaired_path = path.with_name(f"{path.stem}_repaired.png")
    best[1].save(repaired_path)
    sidecar = [f"Source: {path.name}", f"Expected URL: {expected}",
               f"Saved candidate: {best[0]}", f"Candidate classification: {best[3]}", ""]
    for label, _, checks, status, _ in evaluated:
        sidecar.append(f"{label}: {status}")
        for name in ("full", "512px", "jpeg90"):
            check = checks[name]
            z = check["zxing"]
            z_result = "unavailable" if z is None else "PASS" if expected in z else f"FAIL ({z})"
            sidecar.append(f"  {name} ZXing: {z_result}")
    repaired_path.with_suffix(".txt").write_text("\n".join(sidecar) + "\n", encoding="utf-8")
    print(f"  Saved best repair candidate: {repaired_path} ({best[3]})")
    return any(item[3] == "SCAN_OK" for item in evaluated)


def check(path: Path, expected: str, repair=False) -> dict:
    img = Image.open(path).convert("RGB")
    checks = run_checks(img, expected)
    status = classification(checks)
    print(f"\n{path}  (expecting {expected})")
    print_checks(checks)
    print(f"  => {status}")
    repaired_ok = repair_image(path, img, expected) if repair and status != "SCAN_OK" else False
    return {"classification": status, "passed": status == "SCAN_OK" or repaired_ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="Image file(s) to verify")
    ap.add_argument("--expected", default="https://qrazy.onrender.com/?qr=900")
    ap.add_argument("--repair", action="store_true",
                    help="Try upscale and adaptive-threshold repairs; save a separate repaired copy")
    args = ap.parse_args()
    results = [check(Path(p), args.expected, repair=args.repair) for p in args.images]
    counts = {name: sum(result["classification"] == name for result in results)
              for name in ("SCAN_OK", "NEAR_MISS", "FAIL")}
    print(f"\nClassification counts: SCAN_OK={counts['SCAN_OK']}, "
          f"NEAR_MISS={counts['NEAR_MISS']}, FAIL={counts['FAIL']}")
    repaired_or_original_passed = all(result["passed"] for result in results)
    return 0 if repaired_or_original_passed else 1


if __name__ == "__main__":
    sys.exit(main())
