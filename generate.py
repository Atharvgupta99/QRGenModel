"""Generate and verify artistic QR codes with Stable Diffusion and QR ControlNet."""
import argparse
from datetime import datetime
import gc
import inspect
import os
import socket
import sys
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from pathlib import Path

import qrcode
from qrcode.constants import ERROR_CORRECT_H
from PIL import Image

ROOT = Path(__file__).resolve().parent


def _display_path(path) -> str:
    """Format report paths relative to the project, hiding external machine paths."""
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return candidate.name

# ---------------------------------------------------------------- QR building

def build_qr(url: str, size: int = 768, gray_bg: bool = False) -> Image.Image:
    """Real QR, error correction H, 4-module quiet zone, resized to `size`."""
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=16, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img = img.resize((size, size), Image.NEAREST)  # NEAREST: never blur modules
    if gray_bg:
        # Monster v2: light modules / quiet zone become mid-grey #808080 so
        # the diffusion model treats them as neutral instead of "white paper".
        px = img.load()
        for y in range(size):
            for x in range(size):
                if px[x, y] == (255, 255, 255):
                    px[x, y] = (128, 128, 128)
    return img


def qr_version(url: str) -> tuple[int, int]:
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=16, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    return qr.version, len(qr.modules)


# ---------------------------------------------------------------- verification

def decode_with_zxing(img: Image.Image, expected: str):
    """Returns (ok, text). ok=True only if it decodes to exactly `expected`."""
    try:
        import zxingcpp
        import numpy as np
    except Exception:
        return None, None  # ZXing not installed
    arr = __import__("numpy").asarray(img.convert("RGB"))
    for res in zxingcpp.read_barcodes(arr):
        if res.text == expected:
            return True, res.text
        if res.text:
            return False, res.text
    return False, None


def decode_with_opencv(img: Image.Image, expected: str):
    try:
        import cv2
        import numpy as np
    except Exception:
        return None, None
    arr = np.asarray(img.convert("RGB"))
    det = cv2.QRCodeDetector()
    try:
        text, _, _ = det.detectAndDecode(arr)
    except cv2.error:
        return False, None
    if text:
        return (text == expected), text
    return False, None


def verify_image(path: Path, expected: str) -> dict:
    """Decode at full size, 512 px, and after JPEG 90 — phone-realistic."""
    import io
    img = Image.open(path).convert("RGB")
    checks = {}
    variants = {
        "full": img,
        "512px": img.resize((512, 512), Image.LANCZOS),
    }
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    variants["jpeg90"] = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    for name, variant in variants.items():
        z_ok, z_text = decode_with_zxing(variant, expected)
        if z_ok is None:  # no ZXing installed, fall back to OpenCV
            o_ok, o_text = decode_with_opencv(variant, expected)
            checks[name] = ("opencv", o_ok, o_text)
        else:
            checks[name] = ("zxing", z_ok, z_text)
            if not z_ok:  # ZXing failed: still report what OpenCV sees
                o_ok, o_text = decode_with_opencv(variant, expected)
                checks[name + "_opencv"] = ("opencv", o_ok, o_text)
    full_ok = checks.get("full", (None, False, None))[1] is True
    all_ok = all(checks.get(name, (None, False, None))[1] is True
                 for name in ("full", "512px", "jpeg90"))
    classification = "SCAN_OK" if all_ok else "NEAR_MISS" if full_ok else "FAIL"
    return {"passed": all_ok, "classification": classification, "checks": checks}


# ---------------------------------------------------------------- generation

PRESETS = {
    "shinchan": (
        "Shinchan, a cute cartoon boy with big eyes and a red shirt lying on "
        "bright green grass, colourful flowers, three large colourful balloons "
        "in the corners, blue sky with soft clouds, water splashes, vibrant "
        "playful highly detailed illustration, anime style, cheerful"
    ),
    "shinchan-grass": (
        "Shinchan lying on bright green grass in a sunny park, colourful "
        "flowers and butterflies around him, blue sky, vibrant anime "
        "illustration, highly detailed, cheerful"
    ),
}
NEGATIVE = "ugly, disfigured, low quality, blurry, nsfw, text, watermark, deformed, extra limbs"
QR_LOOK_NEGATIVE = "black and white squares, grid, matrix, barcode, plain QR code, harsh geometric pattern"
ART_FIRST_SUFFIX = (
    "dark grass tufts and sunlit patches forming a natural mosaic"
)


def art_first_prompt(prompt: str) -> str:
    """Add scene semantics for varied light/dark areas without naming a QR."""
    if prompt == PRESETS.get("shinchan"):
        return ("Crayon Shin-chan, mischievous anime boy with a black bowl haircut, thick eyebrows, "
                "round face, red shirt and yellow shorts, lying on vivid green grass, three bright "
                "balloons in a blue sky, colorful flowers, 2D Japanese cartoon, dark grass tufts "
                "and sunlit patches forming a natural mosaic")
    return f"{prompt}, {ART_FIRST_SUFFIX}"


def load_art_pipeline(low_vram: bool, enable_safety_checker: bool = False):
    """Load plain SD 1.5 text-to-image for art-first Stage A (no ControlNet)."""
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    safety_options = {} if enable_safety_checker else {"safety_checker": None}
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
        **safety_options)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    if low_vram:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass
    return pipe


def _control_schedule(pipe):
    try:
        params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        params = {}
    if "control_guidance_start" in params and "control_guidance_end" in params:
        return {"control_guidance_start": 0.0, "control_guidance_end": 0.8}, True
    return {}, False


def art_first_control_pass(pipe, prompt, negative_prompt, init_image, control,
                           size, guidance, scale, strength, steps, seed):
    """ControlNet img2img from art; release control after 80% when supported."""
    import torch

    schedule, supported = _control_schedule(pipe)
    image = pipe(
        prompt=prompt, negative_prompt=negative_prompt,
        image=init_image, control_image=control,
        width=size, height=size, guidance_scale=guidance,
        controlnet_conditioning_scale=scale, strength=strength,
        num_inference_steps=steps, generator=torch.manual_seed(seed),
        **schedule,
    ).images[0]
    if not supported:
        # Diffusers without guidance windows: approximate a late release with
        # a second low-strength, low-control beautify pass.
        image = pipe(
            prompt=prompt, negative_prompt=negative_prompt,
            image=image, control_image=control,
            width=size, height=size, guidance_scale=guidance,
            controlnet_conditioning_scale=min(scale, 0.5), strength=0.35,
            num_inference_steps=steps, generator=torch.manual_seed(seed + 1),
        ).images[0]
    return image, supported


def beautify_image(pipe, image, control, prompt, negative_prompt,
                   size, guidance, steps, seed, art_first=False):
    """Make a conservative beautify candidate; caller must apply strict checks."""
    import torch

    schedule = _control_schedule(pipe)[0] if art_first else {}
    return pipe(
        prompt=prompt, negative_prompt=negative_prompt,
        image=image, control_image=control,
        width=size, height=size, guidance_scale=guidance,
        controlnet_conditioning_scale=1.4, strength=0.4,
        num_inference_steps=steps, generator=torch.manual_seed(seed + 10000),
        **schedule,
    ).images[0]


def _report_check(checks: dict, name: str) -> str:
    decoder, ok, _ = checks.get(name, ("unavailable", False, None))
    result = "PASS" if ok else "FAIL"
    if decoder != "zxing":
        result += f" ({decoder} fallback)"
    return result


def _next_step(attempts: list[dict], best: dict | None) -> str:
    if not attempts:
        return "No image attempt completed; resolve the setup or URL-check error and rerun."
    if any(row["classification"] == "SCAN_OK" for row in attempts):
        return "Use the SCAN_OK image; it passed all three strict decoder checks. Scan it with a phone before printing."
    near = next((row for row in attempts if row["classification"] == "NEAR_MISS"), None)
    if near:
        return (f"Full size passed but 512 px and/or JPEG 90 failed for {near['file']}; "
                f"try P4 repair with: python verify.py \"{near['file']}\" --repair")
    return ("All attempts failed the exact full-size decode; try a different seed or "
            "inspect the module-level diagnosis before changing the prompt.")


def write_run_report(args, attempts: list[dict], counts: dict, total_seconds: float,
                     report_dir: Path, scales: list[float], seeds: list[int]) -> tuple[Path, Path, str]:
    """Write the reproducible Markdown report and return identical summary text."""
    now = datetime.now().astimezone()
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "run_report.md"
    dated = report_dir / f"run_report_{stamp}.md"
    best = max(attempts, key=lambda row: (
        row["classification"] == "SCAN_OK",
        row["classification"] == "NEAR_MISS",
        sum(bool(value[1]) for key, value in row["checks"].items()
            if key in ("full", "512px", "jpeg90"))), default=None)
    if best is None:
        best_text = "Best attempt: none (no generation attempt completed)."
    elif best["classification"] == "SCAN_OK":
        best_text = f"Best attempt: {_display_path(best['file'])} — SCAN_OK (strict rule passed)."
    else:
        matched = sum(bool(best["checks"].get(key, (None, False, None))[1])
                      for key in ("full", "512px", "jpeg90"))
        best_text = (f"Best attempt: {_display_path(best['file'])} — {best['classification']}, "
                     f"{matched}/3 exact checks passed; it did not meet the strict rule.")
    next_text = "What to try next: " + _next_step(attempts, best)
    summary = (f"Run summary: SCAN_OK={counts['SCAN_OK']}, NEAR_MISS={counts['NEAR_MISS']}, "
               f"FAIL={counts['FAIL']} of {len(attempts)} attempts ({total_seconds:.1f}s).")
    reports_text = f"Reports: {_display_path(report)} and {_display_path(dated)}"
    initial_image = getattr(args, "report_init_image", args.init_image or
                            ("generated Stage A art" if args.art_first else "the QR control image"))
    if Path(str(initial_image)).is_absolute():
        initial_image = _display_path(initial_image)

    model = ("monster-labs/control_v1p_sd15_qrcode_monster (subfolder v2)"
             if args.controlnet == "monster" else "DionTimmer/controlnet_qrcode-control_v1p_sd15")
    prompt = getattr(args, "report_prompt", args.prompt or PRESETS[args.preset])
    negative_prompt = getattr(args, "report_negative_prompt", NEGATIVE)
    lines = ["# QR generation run report", "", f"Run timestamp: {now.isoformat(timespec='seconds')}", "",
             "## Settings", "", f"- URL: `{args.url}`", f"- Base model: `runwayml/stable-diffusion-v1-5` (fp16)",
             f"- ControlNet: `{model}`", f"- Preset: `{args.preset}`", f"- Prompt: {prompt}",
             f"- Mode: `{'art-first' if args.art_first else 'QR-as-init'}`",
             f"- Initial image: `{initial_image}`",
             f"- Negative prompt: {negative_prompt}",
             f"- Control schedule: `{getattr(args, 'control_schedule', 'full-step ControlNet' if not args.art_first else '0.0–0.7 (first 70% of steps)')}`",
             f"- Beautify enabled: `{args.beautify}`",
             f"- Safety checker enabled: `{args.enable_safety_checker}`",
             f"- Size: {args.size} × {args.size}", f"- Steps: {args.steps}",
             f"- Guidance: {args.guidance}", f"- Img2img strength: {getattr(args, 'report_strength', args.strength)}",
             f"- Control scale ladder: `{scales}`", f"- Seed ladder: `{seeds}`",
             f"- Requested tries: {args.tries}; maximum effective tries: {min(args.tries, len(scales))}",
             f"- Stop after first strict pass: `{args.stop_on_first_ok}`",
             f"- CPU offload: `{args.low_vram}`", f"- Output directory: `{_display_path(report_dir)}`",
             f"- URL check skipped: `{args.skip_url_check}`; per-attempt timeout: {args.url_timeout}s", "",
             "## Attempts", "",
             "| File | Scale | Seed | Seconds | QR visibility | Mean sat. | ZXing full | ZXing 512 px | ZXing JPEG 90 | Classification |",
             "|---|---:|---:|---:|---:|---:|---|---|---|---|"]
    if attempts:
        for row in attempts:
            c = row["checks"]
            lines.append(f"| `{_display_path(row['file'])}` | {row['scale']} | {row['seed']} | {row['seconds']:.1f} | "
                         f"{row.get('visibility', float('nan')):.1f}% | {row.get('saturation', float('nan')):.1f}% | "
                         f"{_report_check(c, 'full')} | {_report_check(c, '512px')} | "
                         f"{_report_check(c, 'jpeg90')} | **{row['classification']}** |")
    else:
        lines.append("| — | — | — | — | — | — | — | No attempts completed |")
    lines.extend(["", "## Summary", "", summary, best_text, next_text, reports_text, ""])
    body = "\n".join(lines)
    report.write_text(body, encoding="utf-8")
    dated.write_text(body, encoding="utf-8")
    return report, dated, "\n".join((summary, best_text, next_text, reports_text))


def load_pipeline(controlnet_name: str, low_vram: bool,
                  enable_safety_checker: bool = False):
    import torch
    from diffusers import (
        ControlNetModel,
        DPMSolverMultistepScheduler,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    if controlnet_name == "monster":
        try:
            controlnet = ControlNetModel.from_pretrained(
                "monster-labs/control_v1p_sd15_qrcode_monster",
                subfolder="v2", torch_dtype=torch.float16)
            print("ControlNet: Monster v2 (subfolder v2)")
        except Exception as e:
            print(f"Monster v2 subfolder failed ({e}); trying repo root (v1)...")
            controlnet = ControlNetModel.from_pretrained(
                "monster-labs/control_v1p_sd15_qrcode_monster",
                torch_dtype=torch.float16)
    else:  # diontimmer
        controlnet = ControlNetModel.from_pretrained(
            "DionTimmer/controlnet_qrcode-control_v1p_sd15",
            torch_dtype=torch.float16)
        print("ControlNet: DionTimmer controlnet_qrcode-control_v1p_sd15")

    safety_options = {} if enable_safety_checker else {"safety_checker": None}
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        **safety_options,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xFormers attention: on")
    except Exception:
        print("xFormers not available, using default attention")
    if low_vram:
        pipe.enable_model_cpu_offload()   # fits 4 GB VRAM, slower
        print("VRAM mode: CPU offload (4 GB friendly)")
    else:
        pipe.to("cuda")
        print("VRAM mode: full GPU")
    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass
    return pipe


def _permanent_dns_failure(exc: Exception) -> bool:
    """True only for a definitive missing-name DNS result, not EAI_AGAIN."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    while isinstance(reason, urllib.error.URLError):
        reason = reason.reason
    if not isinstance(reason, socket.gaierror):
        return False
    permanent_codes = {getattr(socket, "EAI_NONAME", object()),
                       getattr(socket, "EAI_NODATA", object())}
    return reason.errno in permanent_codes


def check_url(url: str, timeout: float = 30.0) -> bool:
    """Check with a small GET; only a definitive DNS name failure blocks generation."""
    last_error = None
    last_status = None
    last_url = url
    for attempt in range(1, 4):
        # Resolve the destination host separately because an HTTP proxy can
        # otherwise hide DNS failures for the actual URL's hostname.
        try:
            parsed = urlsplit(url)
            if parsed.hostname:
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        except Exception as exc:
            last_error = exc
            if _permanent_dns_failure(exc):
                print(f"URL check: DNS could not resolve {url} ({exc}).")
                return False
            print(f"URL hostname lookup attempt {attempt}/3 failed ({exc}).")

        req = urllib.request.Request(url, headers={"Range": "bytes=0-1023"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                last_status = response.status
                last_url = response.geturl()
                response.read(1024)
                print(f"URL check: {url} -> {last_url} (HTTP {last_status})")
                return True
        except urllib.error.HTTPError as exc:
            # HTTP errors still prove DNS and connection succeeded. Retry
            # server-side failures, but never block generation on an HTTP code.
            last_status = exc.code
            last_url = exc.geturl()
            try:
                exc.read(1024)
            finally:
                exc.close()
            last_error = exc
            if exc.code < 500 and exc.code != 429:
                print(f"URL check: {url} -> {last_url} (HTTP {last_status}); continuing.")
                return True
        except Exception as exc:
            last_error = exc

        if attempt < 3:
            delay = 2 ** (attempt - 1)
            print(f"URL check attempt {attempt}/3 failed; retrying in {delay}s ({last_error}).")
            time.sleep(delay)

    if last_error and _permanent_dns_failure(last_error):
        print(f"URL check: DNS could not resolve {url} after 3 attempts ({last_error}).")
        return False

    detail = f"HTTP {last_status}" if last_status is not None else str(last_error)
    print(f"WARNING: URL could not be verified from this network: {url} ({detail}).")
    print("  Qrazy's onrender URL is known-good from another network; generation will continue.")
    if last_url != url:
        print(f"  Last URL reached: {last_url}")
    return True


def main() -> int:
    run_started = time.monotonic()
    ap = argparse.ArgumentParser(description="Local QR ControlNet generator")
    ap.add_argument("--url", default="https://qrazy.onrender.com/?qr=900",
                    help="Content encoded in the QR (default: verified Qrazy link)")
    ap.add_argument("--url-timeout", type=float, default=30,
                    help="Seconds to wait for each URL check attempt (default: 30)")
    ap.add_argument("--preset", default="shinchan", choices=list(PRESETS),
                    help="Art prompt preset")
    ap.add_argument("--prompt", default=None, help="Custom prompt (overrides --preset)")
    ap.add_argument("--art-first", action="store_true",
                    help="Generate text-only art first, then weave the QR with ControlNet")
    ap.add_argument("--art-first-scale", type=float, default=1.8,
                    help="Control scale used by art-first mode")
    ap.add_argument("--art-first-strength", type=float, default=None,
                    help="Art-first img2img strength (defaults to --strength)")
    ap.add_argument("--init-image", default=None,
                    help="Optional art image to use as the art-first Stage A image")
    ap.add_argument("--qr-look-negative", action="store_true",
                    help="Add QR-like geometry terms to the base negative prompt")
    ap.add_argument("--beautify", action="store_true",
                    help="Run a low-strength beautify pass on strict SCAN_OK results")
    ap.add_argument("--controlnet", default="monster", choices=["monster", "diontimmer"])
    ap.add_argument("--enable-safety-checker", action="store_true",
                    help="Enable the Stable Diffusion safety checker (disabled by default)")
    ap.add_argument("--size", type=int, default=768, help="Output px (multiple of 64)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5,
                    help="Prompt guidance (verified scan setting: 7.5)")
    ap.add_argument("--strength", type=float, default=0.65,
                    help="Img2Img denoising strength (verified scan setting: 0.65)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tries", type=int, default=6,
                    help="Max generations in the auto-verify ladder")
    ap.add_argument("--stop-on-first-ok", action="store_true", default=True)
    ap.add_argument("--no-stop-on-first-ok", dest="stop_on_first_ok", action="store_false")
    ap.add_argument("--low-vram", action="store_true", default=True)
    ap.add_argument("--no-offload", dest="low_vram", action="store_false",
                    help="Keep everything on GPU (only if 6 GB+ VRAM)")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--skip-url-check", action="store_true")
    args = ap.parse_args()
    if args.init_image and not args.art_first:
        ap.error("--init-image requires --art-first")

    import torch
    if not torch.cuda.is_available():
        print("ERROR: PyTorch cannot see a CUDA GPU.")
        print(f"  PyTorch version: {torch.__version__} "
              f"(CUDA build: {torch.version.cuda})")
        if torch.version.cuda is None or "+cu" not in torch.__version__:
            print("  This is a CPU-only PyTorch build — it cannot see any GPU,")
            print("  even a working one. Reinstall the CUDA build:")
            print("    pip uninstall -y torch torchvision xformers")
            print("    pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 "
                  "--index-url https://download.pytorch.org/whl/cu121")
            print("  Then run: python check_gpu.py")
        else:
            print("  PyTorch has CUDA, but no GPU is visible.")
            print("  Run nvidia-smi — if it is not found or shows no devices,")
            print("  install the NVIDIA driver and restart.")
        return 2

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt or PRESETS[args.preset]
    if args.art_first:
        prompt = art_first_prompt(prompt)
    negative_prompt = NEGATIVE + (", " + QR_LOOK_NEGATIVE if args.qr_look_negative else "")
    args.report_prompt = prompt
    args.report_negative_prompt = negative_prompt
    run_strength = args.art_first_strength if args.art_first_strength is not None else args.strength
    args.report_strength = run_strength
    gray_bg = args.controlnet == "monster"

    version, modules = qr_version(args.url)
    print(f"URL: {args.url} ({len(args.url)} chars) -> QR version {version}, "
          f"{modules}x{modules} modules, error correction H (30%)")
    if not args.skip_url_check and not check_url(args.url, timeout=args.url_timeout):
        print("ERROR: refusing to generate a QR because DNS could not resolve the URL's host.")
        return 2

    control = build_qr(args.url, size=args.size, gray_bg=gray_bg)
    control_path = outdir / "control_qr.png"
    control.save(control_path)
    print(f"Control QR saved: {control_path}")

    art_init = None
    if args.art_first:
        art_dir = outdir / "art_first"
        art_dir.mkdir(parents=True, exist_ok=True)
        if args.init_image:
            init_path = Path(args.init_image)
            if not init_path.is_file():
                ap.error(f"--init-image does not exist: {init_path}")
            art_init = Image.open(init_path).convert("RGB").resize(
                (args.size, args.size), Image.Resampling.LANCZOS)
            args.report_init_image = str(init_path)
        else:
            art_pipe = load_art_pipeline(args.low_vram, args.enable_safety_checker)
            art_init = art_pipe(
                prompt=prompt, negative_prompt=NEGATIVE,
                width=args.size, height=args.size,
                guidance_scale=args.guidance, num_inference_steps=args.steps,
                generator=torch.manual_seed(args.seed),
            ).images[0]
            stage_a_path = art_dir / f"stage_a_seed{args.seed}.png"
            art_init.save(stage_a_path)
            args.report_init_image = str(stage_a_path)
            del art_pipe
            gc.collect()
            torch.cuda.empty_cache()
        print(f"Art-first Stage A image ready: {args.report_init_image}")
    else:
        args.report_init_image = "the QR control image"

    pipe = load_pipeline(args.controlnet, args.low_vram, args.enable_safety_checker)
    args.control_schedule = ("0.0–0.8 (first 80% of steps)"
                             if args.art_first and _control_schedule(pipe)[1]
                             else "two-pass fallback" if args.art_first
                             else "full-step ControlNet")

    # Sweep winner: Monster v2 at 1.8 / strength 0.65 / guidance 7.5 / seed 42.
    # Keep the winning scale for retries; only the seed changes.
    first_scale = args.art_first_scale if args.art_first else 1.8
    scales = [first_scale] * 6
    seeds = [args.seed, args.seed + 1, args.seed + 2, 7, 123, 2026]
    ok_files = []
    counts = {"SCAN_OK": 0, "NEAR_MISS": 0, "FAIL": 0}
    attempts = []

    for i in range(min(args.tries, len(scales))):
        scale, seed = scales[i], seeds[i]
        print(f"\n--- attempt {i+1}/{args.tries}: control scale {scale}, seed {seed} ---")
        t0 = time.time()
        if args.art_first:
            image, schedule_supported = art_first_control_pass(
                pipe, prompt, negative_prompt, art_init, control, args.size,
                args.guidance, scale, run_strength, args.steps, seed)
            if not schedule_supported:
                print("  guidance windows unavailable; used high-control then low-strength fallback")
        else:
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=control,            # default img2img init = the QR itself
                control_image=control,    # ControlNet condition = the QR
                width=args.size, height=args.size,
                guidance_scale=args.guidance,
                controlnet_conditioning_scale=scale,
                strength=run_strength,
                num_inference_steps=args.steps,
                generator=torch.manual_seed(seed),
            ).images[0]
        fname = f"attempt_{i+1:02d}_seed{seed}_scale{scale}.png"
        fpath = outdir / fname
        image.save(fpath)
        elapsed = time.time() - t0
        print(f"saved {fpath} in {elapsed:.0f}s")

        result = verify_image(fpath, args.url)
        from diagnose import qr_visibility
        visibility, mean_saturation = qr_visibility(image, modules)
        classification = result["classification"]
        counts[classification] += 1
        artifact_path = fpath
        stop_after_attempt = False
        for name, (decoder, ok, text) in result["checks"].items():
            print(f"  verify {name} [{decoder}]: "
                  f"{'PASS' if ok else 'FAIL'}"
                  + (f" (decoded: {text})" if text and not ok else ""))
        print(f"  classification: {classification}")
        print(f"  QR visibility: {visibility:.1f}% pure modules; mean saturation {mean_saturation:.1f}%")
        if result["passed"]:
            best = outdir / f"SCAN_OK_{fname}"
            image.save(best)
            ok_files.append(best)
            artifact_path = best
            print(f"  *** SCANNABLE — saved as {best} ***")
            if args.beautify:
                beauty = beautify_image(pipe, image, control, prompt, negative_prompt,
                                        args.size, args.guidance, args.steps, seed,
                                        art_first=args.art_first)
                beauty_tmp = outdir / f".beautify_check_{fname}"
                beauty.save(beauty_tmp)
                beauty_result = verify_image(beauty_tmp, args.url)
                beauty_tmp.unlink(missing_ok=True)
                if beauty_result["passed"]:
                    beauty_path = outdir / f"SCAN_OK_beautified_{fname}"
                    beauty.save(beauty_path)
                    ok_files.append(beauty_path)
                    artifact_path = beauty_path
                    print(f"  beautify pass also met the strict rule: {beauty_path}")
                else:
                    print("  beautify pass failed strict checks; retaining the original SCAN_OK image")
            stop_after_attempt = args.stop_on_first_ok
        elif classification == "NEAR_MISS":
            near_dir = outdir / "near_miss"
            near_dir.mkdir(parents=True, exist_ok=True)
            near_path = near_dir / fname
            image.save(near_path)
            artifact_path = near_path
            details = [f"Classification: {classification}", f"Expected URL: {args.url}"]
            for name, (decoder, ok, text) in result["checks"].items():
                details.append(f"{name}: {decoder} {'PASS' if ok else 'FAIL'}"
                               + (f" (decoded: {text})" if text else ""))
            near_path.with_suffix(".txt").write_text("\n".join(details) + "\n", encoding="utf-8")
            print(f"  near-miss saved: {near_path}")
        else:
            print("  FAIL — full-size exact decode failed; continuing to next attempt")

        attempts.append({"file": str(artifact_path), "scale": scale, "seed": seed,
                         "seconds": elapsed, "checks": result["checks"],
                         "classification": classification, "visibility": visibility,
                         "saturation": mean_saturation})
        if stop_after_attempt:
            break

    total_seconds = time.monotonic() - run_started
    report, dated_report, terminal_summary = write_run_report(
        args, attempts, counts, total_seconds, outdir, scales, seeds)
    print("\n" + terminal_summary)
    if ok_files:
        print("Scan the SCAN_OK file with your phone camera before printing it.")
        print("ZXing passing is a strong signal, but the phone test is the real one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
