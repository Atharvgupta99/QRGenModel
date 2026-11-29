"""Generate a prompt-led QR illustration using QR-conditioned Stable Diffusion."""
import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit, urlunsplit

import qrcode
from qrcode.constants import ERROR_CORRECT_H
from PIL import Image, ImageFilter

from generate import NEGATIVE, check_url, load_art_pipeline, qr_version
from verify import classification, print_checks, run_checks


ROOT = Path(__file__).resolve().parent
DEFAULT_URL = "https://qrazy.onrender.com/?qr=900"
DEFAULT_CONFIG = ROOT / "artistic_config.json"
PROMPT_TEMPLATE = (
    "{subject}, flat gouache painting, bold thick shapes, naive folk-art mascot, "
    "limited palette of deep navy, cream white, tomato red and sunflower yellow, "
    "large high contrast dark and light patches, hand-painted brush texture, "
    "clean cream background, no text"
)
ART_NEGATIVE = (
    "dots, halftone, pixel grid, mesh, noise, photo, realistic, 3d render, gradient, blurry, "
    "text, watermark, qr code, barcode, checkerboard, abstract pattern, maze, "
    "empty background, plain squares"
)
DEFAULTS = {
    "prompt_template": PROMPT_TEMPLATE,
    "negative_prompt": ART_NEGATIVE,
    "generation_resolution": 768,
    "output_resolution": 1152,
    "control_resolution": 1152,
    "control_blur_radius": 1.5,
    "stage1_scale": 1.2,
    "stage1_guidance_start": 0.0,
    "stage1_guidance_end": 0.9,
    "stage1_steps": 30,
    "stage1_guidance": 9.0,
    "subject_strength": 1.3,
    "stage2_strength": 0.3,
    "stage2_guidance_end": 0.8,
    "stage2_steps": 30,
    "stage2_guidance": 7.5,
    "seed": 42,
    "tries": 1,
    "low_vram": True,
}


def prompt_module_style(_prompt: str) -> str:
    """Compatibility helper retained for the legacy-weave smoke tests."""
    return "cluster"


def _compact_payload(url: str) -> str:
    """Uppercase only the URL's case-insensitive scheme and hostname."""
    parts = urlsplit(url)
    hostname = (parts.hostname or "").upper()
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    if parts.port is not None:
        hostname = f"{hostname}:{parts.port}"
    if parts.username is not None:
        credentials = parts.username
        if parts.password is not None:
            credentials += f":{parts.password}"
        hostname = f"{credentials}@{hostname}"
    return urlunsplit((parts.scheme.upper(), hostname or parts.netloc,
                       parts.path, parts.query, parts.fragment))


def make_control_image(url: str, size: int = 1152,
                       blur_radius: float = 1.5) -> Image.Image:
    """Build a compact H-level QR; preserve case-sensitive URL path content."""
    payload = _compact_payload(url)
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=1, border=4)
    # Small optimization threshold enables mixed alphanumeric/byte segments.
    qr.add_data(payload, optimize=1)
    qr.make(fit=True)
    control = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    control = control.resize((size, size), Image.Resampling.NEAREST)
    if blur_radius:
        control = control.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return control


def _control_qr_version(url: str) -> tuple[int, int, str]:
    payload = _compact_payload(url)
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=1, border=4)
    qr.add_data(payload, optimize=1)
    qr.make(fit=True)
    return qr.version, len(qr.modules), payload


def _build_exact_control_qr(url: str, size: int = 1152,
                            blur_radius: float = 1.5) -> tuple[Image.Image, int, int]:
    """Build a sweep QR from the exact supplied payload with optimized segments."""
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=1, border=4)
    qr.add_data(url, optimize=1)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    image = image.resize((size, size), Image.Resampling.NEAREST)
    if blur_radius:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return image, qr.version, len(qr.modules)


def _exact_control_qr_info(url: str) -> tuple[int, int]:
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=1, border=4)
    qr.add_data(url, optimize=1)
    qr.make(fit=True)
    return qr.version, len(qr.modules)


def _parse_sweep_options(args, parser: argparse.ArgumentParser) -> tuple[list[int], list[float], list[float]]:
    """Resolve and validate sweep seed/scale selections."""
    def positive_integer(value: str, option: str) -> int:
        if not value or not value.isdecimal() or int(value) <= 0:
            parser.error(f"{option} must be a positive integer")
        return int(value)

    start_seed = positive_integer(str(args.start_seed), "--start-seed")
    count = None
    if args.count is not None:
        count = positive_integer(str(args.count), "--count")

    if args.seeds is not None:
        seed_spec = args.seeds.strip()
        range_match = re.fullmatch(r"(\d+)-(\d+)", seed_spec)
        if range_match:
            first = positive_integer(range_match.group(1), "--seeds")
            last = positive_integer(range_match.group(2), "--seeds")
            if last < first:
                parser.error("--seeds range end must be greater than or equal to its start")
            seeds = list(range(first, last + 1))
        elif re.fullmatch(r"\d+(,\d+)*", seed_spec):
            seeds = [positive_integer(item, "--seeds") for item in seed_spec.split(",")]
            if len(set(seeds)) != len(seeds):
                parser.error("--seeds list cannot contain duplicates")
        else:
            parser.error('--seeds must be a range like "1-5" or list like "1,4,7"')
    else:
        seed_count = count if count is not None else 5
        seeds = list(range(start_seed, start_seed + seed_count))

    if args.scales is not None and args.scale_alias is not None:
        parser.error("use either --scales or --scale, not both")
    scale_spec = args.scales if args.scales is not None else args.scale_alias
    if scale_spec is None:
        scales = [1.8]
    else:
        entries = scale_spec.split(",")
        if not entries or any(not item.strip() for item in entries):
            parser.error('--scales must be comma-separated values, for example "1.5,1.8"')
        if args.scale_alias is not None and len(entries) != 1:
            parser.error("--scale accepts exactly one ControlNet scale")
        try:
            scales = [float(item.strip()) for item in entries]
        except ValueError:
            parser.error("ControlNet scales must be numbers between 0.5 and 2.5")
        if any(not math.isfinite(value) or not 0.5 <= value <= 2.5 for value in scales):
            parser.error("ControlNet scales must be between 0.5 and 2.5")
        if len(set(scales)) != len(scales):
            parser.error("ControlNet scales cannot contain duplicates")
    if args.guidance_ends is None:
        guidance_ends = [args.stage1_guidance_end]
    else:
        entries = args.guidance_ends.split(",")
        if not entries or any(not item.strip() for item in entries):
            parser.error('--guidance-ends must be comma-separated values, for example "0.8,0.9"')
        try:
            guidance_ends = [float(item.strip()) for item in entries]
        except ValueError:
            parser.error("guidance ends must be numbers between 0 and 1")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in guidance_ends):
            parser.error("guidance ends must be between 0 and 1")
        if len(set(guidance_ends)) != len(guidance_ends):
            parser.error("guidance ends cannot contain duplicates")
    return seeds, scales, guidance_ends


def _checks_pass_both(checks: dict) -> bool:
    """Exact semantic URL match from both decoders at all standard variants."""
    return all(checks[name]["zxing_ok"] and checks[name]["opencv_ok"]
               for name in ("full", "512px", "jpeg90"))


def _stage1_conditioning(pipe, weighted_prompt: str, plain_prompt: str,
                         negative: str, subject_strength: float) -> dict:
    """Use Compel to weight the subject when available; otherwise use plain text."""
    try:
        from compel import Compel
    except ImportError:
        print("WARNING: compel is not installed; skipping subject weighting for Stage 1.")
        return {"prompt": plain_prompt, "negative_prompt": negative}
    try:
        compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)
        prompt_embeds = compel(weighted_prompt)
        negative_embeds = compel(negative)
        prompt_embeds, negative_embeds = compel.pad_conditioning_tensors_to_same_length(
            [prompt_embeds, negative_embeds])
        print(f"Compel subject weighting enabled: {subject_strength:g}")
        return {"prompt_embeds": prompt_embeds,
                "negative_prompt_embeds": negative_embeds}
    except Exception as exc:
        print(f"WARNING: Compel subject weighting failed ({exc}); using the plain prompt.")
        return {"prompt": plain_prompt, "negative_prompt": negative}


def _stage1(pipe, prompt, negative, control, size, guidance, scale,
            guidance_end, steps, seed, torch, guidance_start=0.0,
            conditioning: dict | None = None):
    prompt_args = conditioning or {"prompt": prompt, "negative_prompt": negative}
    return pipe(
        **prompt_args,
        image=control.resize((size, size), Image.Resampling.LANCZOS),
        width=size, height=size, guidance_scale=guidance,
        controlnet_conditioning_scale=scale,
        control_guidance_start=guidance_start, control_guidance_end=guidance_end,
        num_inference_steps=steps,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]


def _art_score(image: Image.Image) -> float:
    """Fraction of pixels whose luminance is not near black or near white."""
    import numpy as np

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    return float(np.mean((luminance > 24) & (luminance < 231)))


def _make_contact_sheet(entries: list[tuple[int, float, float, Image.Image, bool, float]],
                        path: Path) -> None:
    from PIL import ImageDraw

    thumb, cell_w, cell_h, cols = 192, 300, 228, 4
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "#f4f0e8")
    draw = ImageDraw.Draw(sheet)
    for index, (seed, scale, guidance_end, image, decodes, score) in enumerate(entries):
        x, y = (index % cols) * cell_w, (index // cols) * cell_h
        thumb_img = image.resize((thumb, thumb), Image.Resampling.LANCZOS)
        sheet.paste(thumb_img, (x + 9, y + 8))
        draw.text((x + 9, y + 202),
                  f"seed {seed} | sc {scale:g} | ge {guidance_end:g} | "
                  f"both {'Y' if decodes else 'N'} | art {score:.2f}"
                  f"{' QR-like' if score < 0.35 else ''}",
                  fill="#102c2b")
    sheet.save(path)


def _load_config(path: Path) -> dict:
    values = DEFAULTS.copy()
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("config must contain a JSON object")
        unknown = set(loaded) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
        values.update(loaded)
    return values


def _parser(config: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--url", default=DEFAULT_URL, help="Exact URL encoded and verified")
    p.add_argument("--subject", "--prompt", dest="subject", required=True,
                   help="Artwork subject only; the fixed gouache template is applied")
    p.add_argument("--seed", type=int, default=config["seed"])
    p.add_argument("--tries", type=int, default=config["tries"])
    p.add_argument("--generation-resolution", type=int, default=config["generation_resolution"])
    p.add_argument("--output-resolution", type=int, default=config["output_resolution"])
    p.add_argument("--control-resolution", type=int, default=config["control_resolution"])
    p.add_argument("--control-blur-radius", type=float, default=config["control_blur_radius"])
    p.add_argument("--stage1-scale", type=float, default=config["stage1_scale"])
    p.add_argument("--stage1-guidance-start", type=float, default=config["stage1_guidance_start"])
    p.add_argument("--guidance-end", "--stage1-guidance-end", dest="stage1_guidance_end",
                   type=float, default=config["stage1_guidance_end"],
                   help="Stage 1 ControlNet guidance end (default 0.9)")
    p.add_argument("--guidance-ends", help="Comma-separated guidance-end values for --sweep")
    p.add_argument("--stage1-steps", type=int, default=config["stage1_steps"])
    p.add_argument("--cfg", "--stage1-guidance", dest="stage1_guidance",
                   type=float, default=config["stage1_guidance"],
                   help="Stage 1 classifier-free guidance scale (default 9.0)")
    p.add_argument("--subject-strength", type=float, default=config["subject_strength"],
                   help="Compel weighting for the subject portion of the prompt (default 1.3)")
    p.add_argument("--stage2-strength", type=float, default=config["stage2_strength"])
    p.add_argument("--stage2-guidance-end", type=float, default=config["stage2_guidance_end"])
    p.add_argument("--stage2-steps", type=int, default=config["stage2_steps"])
    p.add_argument("--stage2-guidance", type=float, default=config["stage2_guidance"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "artistic_controlnet")
    p.add_argument("--debug", action="store_true", help="Save control and both diffusion stages")
    p.add_argument("--sweep", action="store_true",
                   help="Run a configurable Stage 1-only ControlNet sweep")
    p.add_argument("--seeds", help='Sweep seeds as a range ("1-5") or list ("1,4,7"); overrides --count')
    p.add_argument("--count", help="Number of sweep seeds, starting at --start-seed (default 5)")
    p.add_argument("--start-seed", default="1", help="First seed used by --count (default 1)")
    p.add_argument("--scales", help='Comma-separated sweep scales (default 1.8)')
    p.add_argument("--scale", dest="scale_alias", help="Alias for a single --scales value")
    p.add_argument("--legacy-weave", action="store_true",
                   help="Use the former plain-scene plus QR-compositor workflow")
    p.add_argument("--skip-url-check", action="store_true")
    p.add_argument("--enable-safety-checker", action="store_true",
                   help="Enable the Stable Diffusion safety checker (disabled by default)")
    p.add_argument("--no-offload", action="store_true", default=not config["low_vram"],
                   help="Keep model on GPU instead of CPU offload")
    return p


def _load_control_txt2img(low_vram: bool, enable_safety_checker: bool = False):
    import torch
    from diffusers import (ControlNetModel, DPMSolverMultistepScheduler,
                           StableDiffusionControlNetPipeline)

    controlnet = ControlNetModel.from_pretrained(
        "monster-labs/control_v1p_sd15_qrcode_monster",
        subfolder="v2", torch_dtype=torch.float16)
    safety_options = {} if enable_safety_checker else {"safety_checker": None}
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", controlnet=controlnet,
        torch_dtype=torch.float16, **safety_options)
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


def _legacy(args, prompt: str, negative: str, run_dir: Path, torch) -> tuple[Image.Image, Path]:
    """Keep the original plain txt2img plus full QR weave available by opt-in."""
    from weave_art_qr import weave

    pipe = load_art_pipeline(low_vram=not args.no_offload,
                             enable_safety_checker=args.enable_safety_checker)
    scene = pipe(prompt=prompt, negative_prompt=negative,
                 width=args.generation_resolution, height=args.generation_resolution,
                 guidance_scale=args.stage1_guidance,
                 num_inference_steps=args.stage1_steps,
                 generator=torch.Generator(device="cuda").manual_seed(args.seed)).images[0]
    scene_path = run_dir / "stage1_legacy_scene.png"
    scene.save(scene_path)
    result = weave(scene.resize((args.output_resolution, args.output_resolution),
                                Image.Resampling.LANCZOS), args.url, 100, 170,
                   "cluster", 0.82, "target", 0.32, "target")
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result, scene_path


def main() -> int:
    # Config values are loaded before argparse so explicit CLI options override them.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    known, _ = pre.parse_known_args()
    try:
        config = _load_config(known.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR loading config {known.config}: {exc}")
        return 2
    parser = _parser(config)
    args = parser.parse_args()
    for key in ("stage1_guidance_start", "stage1_guidance_end", "stage2_guidance_end"):
        if not 0 <= getattr(args, key) <= 1:
            parser.error(f"--{key.replace('_', '-')} must be between 0 and 1")
    if not 0 < args.stage2_strength <= 1 or args.stage1_scale <= 0:
        parser.error("stage strength and Stage 1 scale must be positive; strength cannot exceed 1")
    if args.stage1_guidance <= 0 or not math.isfinite(args.stage1_guidance):
        parser.error("--cfg must be a positive finite number")
    if args.subject_strength <= 0 or not math.isfinite(args.subject_strength):
        parser.error("--subject-strength must be a positive finite number")
    if args.tries < 1 or args.stage1_steps < 1 or args.stage2_steps < 1:
        parser.error("tries and inference steps must be positive")
    if args.generation_resolution < 512 or args.generation_resolution % 64:
        parser.error("--generation-resolution must be >=512 and divisible by 64")
    if args.output_resolution < args.generation_resolution or args.control_resolution < 512:
        parser.error("output resolution must be >= generation resolution; control resolution >=512")
    if args.control_blur_radius < 0:
        parser.error("--control-blur-radius cannot be negative")

    subject = args.subject.strip()
    prompt_template = config["prompt_template"]
    prompt = prompt_template.format(subject=subject)
    weighted_prompt = prompt_template.format(subject=f"({subject}){args.subject_strength:g}")
    negative = config["negative_prompt"]
    sweep_seeds = sweep_scales = None
    if args.sweep:
        sweep_seeds, sweep_scales, sweep_guidance_ends = _parse_sweep_options(args, parser)
        version, modules = _exact_control_qr_info(args.url)
        before_version, before_modules = version, modules
        encoded_payload = args.url
        print(f"Sweep control QR: version {version}, {modules}x{modules} modules, error correction H")
        print(f"Exact control payload: {args.url}")
        print(f"Total Stage 1 images to generate: {len(sweep_seeds)} seeds x "
              f"{len(sweep_scales)} scales x {len(sweep_guidance_ends)} guidance ends = "
              f"{len(sweep_seeds) * len(sweep_scales) * len(sweep_guidance_ends)}")
    else:
        before_version, before_modules = qr_version(args.url)
        version, modules, encoded_payload = _control_qr_version(args.url)
        print(f"URL before alphanumeric optimization -> QR version {before_version}, {before_modules}x{before_modules}")
        print(f"Control payload after safe scheme/host optimization -> QR version {version}, {modules}x{modules}, H")
        print(f"Control payload: {encoded_payload}")
    print(f"Prompt: {prompt}")
    if not args.skip_url_check and not check_url(args.url):
        print("ERROR: URL hostname could not be resolved; use --skip-url-check to bypass.")
        return 2

    import torch
    if not torch.cuda.is_available():
        print(f"ERROR: CUDA GPU unavailable (torch {torch.__version__}, CUDA {torch.version.cuda}).")
        return 2

    run_dir = args.out / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        control, actual_version, actual_modules = _build_exact_control_qr(
            args.url, args.control_resolution, args.control_blur_radius)
        if (actual_version, actual_modules) != (version, modules):
            raise RuntimeError("sweep QR metadata changed between reporting and rendering")
    else:
        control = make_control_image(args.url, args.control_resolution, args.control_blur_radius)
    control_path = run_dir / "control_qr.png"
    control.save(control_path)
    print(f"Control image saved: {control_path}")
    started = time.monotonic()
    all_checks = []

    if args.sweep:
        print(f"Stage 1 only; seeds={sweep_seeds}; scales={sweep_scales}; "
              f"guidance_ends={sweep_guidance_ends}; CFG={args.stage1_guidance}")
        pipe = _load_control_txt2img(low_vram=not args.no_offload,
                                     enable_safety_checker=args.enable_safety_checker)
        stage1_conditioning = _stage1_conditioning(
            pipe, weighted_prompt, prompt, negative, args.subject_strength)
        sweep_entries = []
        sweep_results = []
        for sweep_seed in sweep_seeds:
            for scale in sweep_scales:
                scale_label = f"{scale:g}"
                for guidance_end in sweep_guidance_ends:
                    end_label = f"{guidance_end:g}"
                    print(f"\nSweep seed={sweep_seed}, scale={scale_label}, guidance_end={end_label}")
                    generated = _stage1(pipe, prompt, negative, control,
                                        args.generation_resolution,
                                        args.stage1_guidance, scale, guidance_end,
                                        args.stage1_steps, sweep_seed, torch,
                                        args.stage1_guidance_start,
                                        conditioning=stage1_conditioning)
                    output = generated.resize((args.output_resolution,
                                               args.output_resolution),
                                              Image.Resampling.LANCZOS)
                    image_path = run_dir / (f"sweep_seed{sweep_seed}_scale{scale_label}"
                                             f"_end{end_label}.png")
                    output.save(image_path)
                    checks = run_checks(output, args.url)
                    all_checks.append((image_path, checks))
                    z_ok = checks["full"]["zxing_ok"]
                    o_ok = checks["full"]["opencv_ok"]
                    both = bool(z_ok and o_ok)
                    score = _art_score(output)
                    art_flag = "too QR-like" if score < 0.35 else "ok"
                    print(f"  full-size decodes: ZXing={'Y' if z_ok else 'N'}, "
                          f"OpenCV={'Y' if o_ok else 'N'}; art score={score:.3f} ({art_flag})")
                    sweep_entries.append((sweep_seed, scale, guidance_end,
                                          output.copy(), both, score))
                    sweep_results.append((sweep_seed, scale, guidance_end,
                                          z_ok, o_ok, both, score, image_path))
                    del generated, output
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sheet_path = run_dir / "sweep_contact_sheet.png"
        _make_contact_sheet(sweep_entries, sheet_path)
        print("\nSweep results (full resolution; Y requires both decoders):")
        print("seed | scale | guidance_end | ZXing | OpenCV | both | art score")
        table_rows = ["| Seed | Scale | Guidance end | ZXing | OpenCV | Both | Art score | Image |",
                      "|---:|---:|---:|:---:|:---:|:---:|---:|---|"]
        for sweep_seed, scale, guidance_end, z_ok, o_ok, both, score, image_path in sweep_results:
            art_flag = "too QR-like" if score < 0.35 else "ok"
            print(f"{sweep_seed:>4} | {scale:g} | {guidance_end:g} | "
                  f"{'Y' if z_ok else 'N':>5} | {'Y' if o_ok else 'N':>6} | "
                  f"{'Y' if both else 'N':>4} | {score:.3f} ({art_flag})")
            table_rows.append(f"| {sweep_seed} | {scale:g} | {guidance_end:g} | "
                              f"{'Y' if z_ok else 'N'} | {'Y' if o_ok else 'N'} | "
                              f"{'Y' if both else 'N'} | {score:.3f} ({art_flag}) | `{image_path.name}` |")
        print(f"Contact sheet: {sheet_path}")
        successful_paths = [path.resolve() for _, _, _, _, _, both, _, path in sweep_results if both]
        if successful_paths:
            print("Images decoded by both ZXing and OpenCV at full size:")
            for path in successful_paths:
                print(f"  {path}")
        else:
            print("No images decoded with both decoders at full size. Try raising --scales (for example, --scales 1.8,2.0).")
        ranked = sorted(sweep_results, key=lambda row: (row[5], row[6]), reverse=True)
        print("Final sweep ranking (both-decoder full-size passes first, then art score):")
        for rank, (seed, scale, end, z_ok, o_ok, both, score, path) in enumerate(ranked, 1):
            flag = "too QR-like" if score < 0.35 else "ok"
            print(f"  {rank:02d}. both={'Y' if both else 'N'} art={score:.3f} ({flag}) "
                  f"seed={seed} scale={scale:g} guidance_end={end:g} {path.resolve()}")
        sweep_report_path = run_dir / "sweep_results.md"
        sweep_report_path.write_text(
            "# Stage 1 QR control sweep\n\n"
            "Full-size results; ‘Both’ means ZXing and OpenCV both matched the URL. Art score is the fraction of pixels with luminance between 24 and 231; values below 0.35 are marked too QR-like.\n\n"
            + "\n".join(table_rows) + "\n\n"
            + "## Ranking\n\nRanked with both-decoder full-size passes first, then by art score:\n"
            + "\n".join(
                f"{rank}. {'Both decoders' if row[5] else 'Not both'}; art {row[6]:.3f}; seed {row[0]}, scale {row[1]:g}, guidance end {row[2]:g} — `{row[7].name}`"
                for rank, row in enumerate(ranked, 1)
            ) + "\n\n"
            + ("Both-decoder full-size images:\n" + "\n".join(
                   f"- `{path.relative_to(ROOT).as_posix()}`" for path in successful_paths)
               if successful_paths else "No images decoded with both decoders at full size. Try raising --scales.\n"),
            encoding="utf-8")
        print(f"Sweep table: {sweep_report_path}")
    elif args.legacy_weave:
        print("Using legacy plain-scene + QR weave path.")
        for idx in range(args.tries):
            args.seed += int(idx > 0)
            image, scene_path = _legacy(args, prompt, negative, run_dir, torch)
            image_path = run_dir / f"legacy_seed{args.seed}.png"
            image.save(image_path)
            checks = run_checks(image, args.url)
            all_checks.append((image_path, checks))
            print(f"Legacy candidate: {image_path} ({classification(checks)})")
            print_checks(checks)
            if classification(checks) == "SCAN_OK":
                break
    else:
        print("Loading Monster QR v2 ControlNet txt2img pipeline...")
        pipe = _load_control_txt2img(low_vram=not args.no_offload,
                                     enable_safety_checker=args.enable_safety_checker)
        stage1_conditioning = _stage1_conditioning(
            pipe, weighted_prompt, prompt, negative, args.subject_strength)
        stage2_pipe = None
        for idx in range(args.tries):
            seed = args.seed + idx
            print(f"\nCandidate {idx + 1}/{args.tries}, seed {seed}: Stage 1 verify-and-retry")
            retry_configs = []
            for scale, end in ((args.stage1_scale, args.stage1_guidance_end),
                               (args.stage1_scale, 1.0), (1.5, 1.0), (1.8, 1.0)):
                if (scale, end) not in retry_configs:
                    retry_configs.append((scale, end))
            stage1 = None
            used_scale = args.stage1_scale
            stage1_passed = False
            for attempt, (scale, guidance_end) in enumerate(retry_configs, start=1):
                print(f"  Stage 1 attempt {attempt}/{len(retry_configs)}: scale {scale}, guidance end {guidance_end}")
                stage1 = _stage1(pipe, prompt, negative, control,
                                 args.generation_resolution, args.stage1_guidance,
                                 scale, guidance_end, args.stage1_steps, seed, torch,
                                 args.stage1_guidance_start,
                                 conditioning=stage1_conditioning)
                used_scale = scale
                stage1_out = stage1.resize((args.output_resolution, args.output_resolution),
                                           Image.Resampling.LANCZOS)
                stage1_path = run_dir / f"stage1_seed{seed}_scale{scale:.1f}_end{guidance_end:.1f}.png"
                stage1_out.save(stage1_path)
                checks = run_checks(stage1_out, args.url)
                all_checks.append((stage1_path, checks))
                status = classification(checks)
                readable_full = (checks["full"]["zxing_ok"] or
                                 checks["full"]["opencv_ok"])
                print(f"    Stage 1: {status}; full-size decoder hit: {'Y' if readable_full else 'N'}")
                print_checks(checks)
                if args.debug:
                    stage1.save(run_dir / f"debug_stage1_seed{seed}_scale{scale:.1f}_end{guidance_end:.1f}.png")
                if readable_full:
                    accepted = run_dir / (f"SCAN_OK_stage1_seed{seed}.png" if status == "SCAN_OK"
                                          else f"stage1_full_decode_seed{seed}.png")
                    stage1_out.save(accepted)
                    print(f"Stage 1 decodes; skipping Stage 2: {accepted}")
                    stage1_passed = True
                    break
                del stage1_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if stage1_passed:
                del stage1
                break

            if stage2_pipe is None:
                from diffusers import StableDiffusionControlNetImg2ImgPipeline
                stage2_pipe = StableDiffusionControlNetImg2ImgPipeline.from_pipe(pipe)
                del pipe
                pipe = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"Stage 2 refinement: strength {args.stage2_strength}, scale {used_scale}")
            refined = stage2_pipe(
                prompt=prompt, negative_prompt=negative,
                image=stage1,
                control_image=control.resize((args.generation_resolution, args.generation_resolution),
                                             Image.Resampling.LANCZOS),
                width=args.generation_resolution, height=args.generation_resolution,
                guidance_scale=args.stage2_guidance,
                controlnet_conditioning_scale=used_scale,
                control_guidance_start=0.0,
                control_guidance_end=args.stage2_guidance_end,
                strength=args.stage2_strength,
                num_inference_steps=args.stage2_steps,
                generator=torch.Generator(device="cuda").manual_seed(seed + 1),
            ).images[0]
            if args.debug:
                refined.save(run_dir / f"stage2_seed{seed}.png")
            final = refined.resize((args.output_resolution, args.output_resolution),
                                   Image.Resampling.LANCZOS)
            image_path = run_dir / f"candidate_seed{seed}.png"
            final.save(image_path)
            checks = run_checks(final, args.url)
            all_checks.append((image_path, checks))
            status = classification(checks)
            print(f"Candidate: {image_path} ({status})")
            print_checks(checks)
            if status == "SCAN_OK":
                success_path = run_dir / f"SCAN_OK_seed{seed}.png"
                final.save(success_path)
                print(f"Verified candidate saved: {success_path}")
                break
            del stage1, refined, final
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del stage2_pipe
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.monotonic() - started
    qr_version_line = (
        f"- Exact control payload QR version: {version} ({modules} modules), H; payload `{args.url}`"
        if args.sweep else
        f"- Original payload QR version: {before_version} ({before_modules} modules); optimized control payload version: {version} ({modules} modules)"
    )
    report = [
        "# ControlNet artistic QR run", "", f"- URL: `{args.url}`",
        f"- Subject: {args.subject}", f"- Prompt: {prompt}",
        f"- Negative prompt: {negative}",
        "- Model: `runwayml/stable-diffusion-v1-5` + Monster QR ControlNet v2",
        f"- Control QR: `{control_path.relative_to(ROOT).as_posix()}` (version {version}, H, 4-module quiet zone, {args.control_resolution}px, blur {args.control_blur_radius})",
        qr_version_line,
        f"- Stage 1: {args.generation_resolution}px, scale {args.stage1_scale}, guidance window {args.stage1_guidance_start}-{args.stage1_guidance_end}, {args.stage1_steps} steps, CFG {args.stage1_guidance}",
        f"- Subject weighting: {args.subject_strength:g} (Compel used only when installed; otherwise plain subject prompt)",
        f"- Safety checker enabled: {args.enable_safety_checker}",
        f"- Stage 2: strength {args.stage2_strength}, ControlNet scale follows final Stage 1 retry scale, guidance end {args.stage2_guidance_end}, {args.stage2_steps} steps, guidance {args.stage2_guidance}",
        f"- Output: {args.output_resolution}px; seed {args.seed}; elapsed {elapsed:.1f}s",
        f"- Legacy weave: {args.legacy_weave}; debug: {args.debug}", "", "## Decoder results", "",
    ]
    for path, checks in all_checks:
        status = classification(checks)
        report.append(f"- `{path.name}`: **{status}**")
        for name in ("full", "512px", "jpeg90"):
            report.append(f"  - {name}: ZXing={'PASS' if checks[name]['zxing_ok'] else 'FAIL'}; OpenCV={checks[name]['opencv'] or 'no decode'}")
    report_path = run_dir / "run_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Run report: {report_path}")
    return 0 if any(classification(checks) == "SCAN_OK" for _, checks in all_checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
