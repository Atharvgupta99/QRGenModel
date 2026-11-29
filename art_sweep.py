"""Art-first QR sweep, A/B negative prompt, strict scan gate, and six-image gallery."""
import argparse
import gc
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from diagnose import qr_visibility
from generate import (
    ART_FIRST_SUFFIX, NEGATIVE, PRESETS, QR_LOOK_NEGATIVE,
    art_first_control_pass, art_first_prompt, beautify_image, build_qr,
    check_url, load_art_pipeline, load_pipeline, qr_version, verify_image,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
WORK = OUT / "art_first"
SWEEP_DIR = WORK / "sweep"
GALLERY_DIR = WORK / "gallery_candidates"
URL_DEFAULT = "https://qrazy.onrender.com/?qr=900"


def _display_path(path) -> str:
    """Render report paths relative to the repository, without local user paths."""
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return candidate.name
OLD_SIX = (
    "attempt_01_seed42_scale1.1.png", "attempt_02_seed43_scale1.3.png",
    "attempt_03_seed44_scale1.5.png", "attempt_04_seed7_scale1.0.png",
    "attempt_05_seed123_scale1.3.png", "attempt_06_seed2026_scale1.5.png",
)
SCALE_ORDER = (1.8, 1.5, 1.2)
STRENGTH_ORDER = (0.6, 0.75, 0.9)
GRID_SEEDS = (42, 43)
GUIDANCE = 7.5
STEPS = 30
SIZE = 768


def make_stage_a(pipe, prompt, seed, size, out_path):
    image = pipe(prompt=prompt, negative_prompt=NEGATIVE,
                 width=size, height=size, guidance_scale=GUIDANCE,
                 num_inference_steps=STEPS,
                 generator=torch.manual_seed(seed)).images[0]
    image.save(out_path)
    return image


def strict_checks(image_path):
    result = verify_image(image_path, URL_DEFAULT)
    checks = result["checks"]
    return result, tuple(checks.get(k, ("?", False, None))[1] is True
                         for k in ("full", "512px", "jpeg90"))


def write_reports(rows, gallery, baseline, winner, beautify_row, total_s, state):
    now = datetime.now().astimezone()
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")
    report = OUT / "run_report.md"
    dated = OUT / f"run_report_{stamp}.md"
    art_report = OUT / "art_first_results.md"
    lines = ["# Art-first generation run report", "", f"Run timestamp: {now.isoformat(timespec='seconds')}", "",
             "## Reproduction settings", "",
             f"- URL: `{URL_DEFAULT}`", "- Base: `runwayml/stable-diffusion-v1-5` (fp16)",
             "- ControlNet: Monster v2 (`monster-labs/control_v1p_sd15_qrcode_monster`, subfolder `v2`)",
             f"- Positive prompt: {art_first_prompt(PRESETS['shinchan'])}",
             f"- Base negative: {NEGATIVE}", f"- A/B negative addition: {QR_LOOK_NEGATIVE}",
             f"- Steps/guidance/size: {STEPS} / {GUIDANCE} / {SIZE}",
             "- Control guidance window: start 0.0, end 0.8 (installed Diffusers supports both parameters)",
             f"- Sweep grid: scale {list(SCALE_ORDER)} × strength {list(STRENGTH_ORDER)} × seeds {list(GRID_SEEDS)}; each negative variant stops on its first strict pass.",
             f"- Stage A init source: `{baseline.get('init_source', 'plain SD 1.5 text-to-image')}`.",
             "", "## Baseline: original six", "",
             f"Best (lowest) old-six QR visibility: **{baseline['best']:.1f}%** in `{Path(baseline['file']).name}`.",
             "Lower QR visibility is better; pure-module thresholds and saturation method are defined in `outputs/diagnosis/REPORT.md`.",
             "", "## Art-first sweep", "",
             "| Negative variant | Scale | Strength | Seed | Stage A | Seconds | QR visibility | Mean saturation | Full | 512 | JPEG90 | Classification | File |",
             "|---|---:|---:|---:|---|---:|---:|---:|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['variant']} | {row['scale']} | {row['strength']} | {row['seed']} | `{row['stage_a']}` | {row['seconds']:.1f} | {row['visibility']:.1f}% | {row['saturation']:.1f}% | {row['checks'][0]} | {row['checks'][1]} | {row['checks'][2]} | **{row['classification']}** | `{Path(row['file']).name}` |")
    if winner and winner["classification"] == "SCAN_OK":
        lines.extend(["", "## Selected recipe", "",
                      f"Art-first ON; negative variant **{winner['variant']}**; scale {winner['scale']}; strength {winner['strength']}; guidance {GUIDANCE}; seed {winner['seed']}; 768 px; 30 steps.",
                      f"Selected scan result: `{Path(winner['file']).name}`; QR visibility {winner['visibility']:.1f}% versus old-six best {baseline['best']:.1f}% ({baseline['best'] - winner['visibility']:+.1f} points; lower is better)."])
        if winner["visibility"] < baseline["best"]:
            lines.append("This is a measured QR-visibility improvement over the least QR-visible original attempt.")
        else:
            lines.append("Although it scans, it did not beat the old-six QR-visibility baseline; retain the legacy QR-as-init default.")
    elif winner:
        lines.extend(["", "## Selected recipe", "",
                      f"No art-first candidate passed the strict scan rule. Lowest tested QR visibility was {winner['visibility']:.1f}% at variant {winner['variant']}, scale {winner['scale']}, strength {winner['strength']}, seed {winner['seed']}; retain the legacy QR-as-init default."])
    else:
        lines.extend(["", "## Selected recipe", "", "No art-first candidate passed the strict scan rule; retain the legacy QR-as-init default."])
    if beautify_row:
        lines.extend(["", "## Beautify pass", "",
                      f"Tried scale 1.4, strength 0.4 on `{beautify_row['source']}`. Result: **{beautify_row['classification']}**; QR visibility {beautify_row['visibility']:.1f}%.",
                      f"Saved candidate: `{Path(beautify_row['file']).name}`. Original strict pass was retained if this failed."])
    lines.extend(["", "## Gallery", "",
                  "| Rank | File | Classification | QR visibility | Mean saturation |",
                  "|---:|---|---|---:|---:|"])
    if gallery:
        ranked = sorted(gallery, key=lambda r: (r["classification"] != "SCAN_OK", r["visibility"]))
        for i, row in enumerate(ranked, 1):
            lines.append(f"| {i} | `{Path(row['file']).name}` | {row['classification']} | {row['visibility']:.1f}% | {row['saturation']:.1f}% |")
        lines.extend(["", f"Contact sheet: [`outputs/gallery.png`](gallery.png). {sum(r['classification'] == 'SCAN_OK' for r in gallery)} strict passes were kept."])
    else:
        lines.append("No gallery candidates were generated.")
    summary = (f"Run summary: art-first candidates={len(rows)}, grid SCAN_OK="
               f"{sum(r['classification'] == 'SCAN_OK' for r in rows)}, gallery SCAN_OK="
               f"{sum(r['classification'] == 'SCAN_OK' for r in gallery)}, "
               f"baseline best={baseline['best']:.1f}%, {state} ({total_s:.1f}s).")
    scan_gallery = [r for r in gallery if r["classification"] == "SCAN_OK"]
    next_step = ("What to try next: inspect `outputs/gallery.png` at normal viewing size and phone-test the ranked SCAN_OK images."
                 if scan_gallery else
                 "What to try next: inspect `outputs/gallery.png` at normal viewing size; no candidate passed the strict scan rule, so retain the QR-as-init recipe.")
    lines.extend(["", "## Summary", "", summary, next_step,
                  f"Reports: {_display_path(report)} and {_display_path(dated)}", ""])
    body = "\n".join(lines)
    for path in (report, dated, art_report):
        path.write_text(body, encoding="utf-8")
    return report, dated, summary + "\n" + next_step + f"\nReports: {_display_path(report)} and {_display_path(dated)}"


def save_contact_sheet(rows, path):
    if not rows:
        return
    ordered = sorted(rows, key=lambda row: (row["classification"] != "SCAN_OK", row["visibility"]))
    columns, thumb, label_h = 3, 300, 44
    cell_h = thumb + label_h
    height = ((len(ordered) + columns - 1) // columns) * cell_h
    sheet = Image.new("RGB", (columns * thumb, height), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(ordered):
        x, y = (i % columns) * thumb, (i // columns) * cell_h
        image = Image.open(row["image_path"]).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        sheet.paste(image, (x, y))
        draw.text((x + 4, y + thumb + 3),
                  f"{row['classification']} | seed {row['seed']} | QR {row['visibility']:.1f}%",
                  fill="black")
        draw.text((x + 4, y + thumb + 20), f"scale {row['scale']} strength {row['strength']}", fill="black")
    sheet.save(path)


def main():
    global URL_DEFAULT, GUIDANCE, STEPS, SIZE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL_DEFAULT)
    parser.add_argument("--url-timeout", type=float, default=30)
    parser.add_argument("--init-image", default=None)
    parser.add_argument("--skip-url-check", action="store_true")
    args = parser.parse_args()
    URL_DEFAULT = args.url
    WORK.mkdir(parents=True, exist_ok=True)
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if not args.skip_url_check and not check_url(URL_DEFAULT, timeout=args.url_timeout):
        print("DNS resolution failed; stopping before model loading.")
        return 2

    # Baseline is the lowest visibility score of the original P1 six only.
    old_rows = []
    for name in OLD_SIX:
        path = OUT / name
        if path.exists():
            vis, sat = qr_visibility(Image.open(path).convert("RGB"), qr_version(URL_DEFAULT)[1])
            old_rows.append((vis, sat, name))
    if not old_rows:
        raise FileNotFoundError("None of the six original P1 attempts are present for the baseline")
    baseline_row = min(old_rows, key=lambda row: row[0])
    baseline = {"best": baseline_row[0], "file": baseline_row[2], "rows": old_rows}

    prompt = art_first_prompt(PRESETS["shinchan"])
    stage_a = {}
    init_image = None
    default_art_fixture = ROOT.parent / "shinchan-balloon-art-only.png"
    init_source = args.init_image or (str(default_art_fixture) if default_art_fixture.is_file() else None)
    baseline["init_source"] = init_source or "plain SD 1.5 text-to-image"
    if init_source:
        init_path = Path(init_source)
        if not init_path.is_file():
            parser.error(f"--init-image does not exist: {init_path}")
        init_image = Image.open(init_path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        for seed in GRID_SEEDS:
            stage_a[seed] = init_image
    else:
        text_pipe = load_art_pipeline(low_vram=True)
        for seed in GRID_SEEDS:
            stage_path = WORK / f"stage_a_seed{seed}.png"
            stage_a[seed] = make_stage_a(text_pipe, prompt, seed, SIZE, stage_path)
        del text_pipe
        gc.collect()
        torch.cuda.empty_cache()

    print("Stage A text-to-image art created; loading Monster v2 ControlNet for Stage B.")
    pipe = load_pipeline("monster", low_vram=True)
    control = build_qr(URL_DEFAULT, size=SIZE, gray_bg=True)
    version, module_count = qr_version(URL_DEFAULT)
    print(f"QR version {version}, {module_count} modules; control guidance schedule 0.0–0.8 when supported.")

    rows = []
    variants = [("base", NEGATIVE), ("qr-look-negative", NEGATIVE + ", " + QR_LOOK_NEGATIVE)]
    for variant, negative in variants:
        found = False
        for scale in SCALE_ORDER:
            for strength in STRENGTH_ORDER:
                for seed in GRID_SEEDS:
                    label = f"sweep_{variant}_scale{scale}_strength{strength}_seed{seed}.png"
                    path = SWEEP_DIR / label
                    t0 = time.monotonic()
                    image, schedule_supported = art_first_control_pass(
                        pipe, prompt, negative, stage_a[seed], control, SIZE,
                        GUIDANCE, scale, strength, STEPS, seed)
                    image.save(path)
                    result, checks = strict_checks(path)
                    vis, sat = qr_visibility(image, module_count)
                    classification = result["classification"]
                    root_file = path
                    if classification == "SCAN_OK":
                        root_file = OUT / f"SCAN_OK_artfirst_{variant}_scale{scale}_strength{strength}_seed{seed}.png"
                        shutil.copy2(path, root_file)
                    row = {"variant": variant, "scale": scale, "strength": strength,
                           "seed": seed, "stage_a": str(WORK / f"stage_a_seed{seed}.png") if not init_source else str(init_source),
                           "seconds": time.monotonic() - t0, "visibility": vis,
                           "saturation": sat, "checks": tuple("PASS" if passed else "FAIL" for passed in checks),
                           "classification": classification, "file": str(root_file),
                           "image_path": str(path), "schedule_supported": schedule_supported,
                           "negative": negative}
                    rows.append(row)
                    print(f"{variant}: scale {scale}, strength {strength}, seed {seed}: {classification}; "
                          f"QR visibility {vis:.1f}%, saturation {sat:.1f}%")
                    if classification == "SCAN_OK":
                        found = True
                        break
                if found:
                    break
            if found:
                break

    passing = [row for row in rows if row["classification"] == "SCAN_OK"]
    winner = min(passing, key=lambda row: row["visibility"]) if passing else None
    if not winner:
        # No scan pass: still choose the most art-like tested setting for the
        # six-image visual gallery, while clearly retaining the old default.
        winner = min(rows, key=lambda row: row["visibility"])
    beautify_row = None
    if passing:
        source = Image.open(winner["image_path"]).convert("RGB")
        beauty = beautify_image(pipe, source, control, prompt, winner["negative"],
                                SIZE, GUIDANCE, STEPS, winner["seed"], art_first=True)
        beauty_temp = WORK / "beautify_candidate_temp.png"
        beauty.save(beauty_temp)
        beauty_result, _ = strict_checks(beauty_temp)
        beauty_vis, beauty_sat = qr_visibility(beauty, module_count)
        beauty_class = beauty_result["classification"]
        if beauty_class == "SCAN_OK":
            beauty_file = OUT / f"SCAN_OK_artfirst_beautified_scale{winner['scale']}_strength{winner['strength']}_seed{winner['seed']}.png"
            shutil.copy2(beauty_temp, beauty_file)
        else:
            beauty_file = "discarded (strict rule failed)"
        beauty_temp.unlink(missing_ok=True)
        beautify_row = {"source": winner["file"], "file": str(beauty_file),
                        "classification": beauty_class, "visibility": beauty_vis,
                        "saturation": beauty_sat}
        print(f"Beautify pass: {beauty_class}, QR visibility {beauty_vis:.1f}%.")

    gallery = []
    gallery_seeds = [winner["seed"] + i for i in range(6)]
    cached_winner = winner if winner["seed"] in gallery_seeds else None
    extra_stage_seeds = [seed for seed in gallery_seeds if seed not in stage_a]
    if extra_stage_seeds and not init_source:
        text_pipe = load_art_pipeline(low_vram=True)
        for seed in extra_stage_seeds:
            stage_path = WORK / f"stage_a_seed{seed}.png"
            stage_a[seed] = make_stage_a(text_pipe, prompt, seed, SIZE, stage_path)
        del text_pipe
        gc.collect()
        torch.cuda.empty_cache()
    elif init_source:
        for seed in gallery_seeds:
            stage_a.setdefault(seed, init_image)

    for seed in gallery_seeds:
        if cached_winner and seed == winner["seed"]:
            path = Path(winner["image_path"])
            image = Image.open(path).convert("RGB")
            result, checks = strict_checks(path)
            stage_seconds = 0.0
        else:
            path = GALLERY_DIR / f"gallery_scale{winner['scale']}_strength{winner['strength']}_seed{seed}.png"
            t0 = time.monotonic()
            image, _ = art_first_control_pass(
                pipe, prompt, winner["negative"], stage_a[seed], control, SIZE,
                GUIDANCE, winner["scale"], winner["strength"], STEPS, seed)
            image.save(path)
            result, checks = strict_checks(path)
            stage_seconds = time.monotonic() - t0
        vis, sat = qr_visibility(image, module_count)
        classification = result["classification"]
        final_path = path
        if classification == "SCAN_OK":
            final_path = OUT / f"SCAN_OK_gallery_scale{winner['scale']}_strength{winner['strength']}_seed{seed}.png"
            shutil.copy2(path, final_path)
        gallery.append({"seed": seed, "scale": winner["scale"], "strength": winner["strength"],
                        "file": str(final_path), "image_path": str(path),
                        "classification": classification, "visibility": vis,
                        "saturation": sat, "checks": checks, "seconds": stage_seconds})
        print(f"Gallery seed {seed}: {classification}; QR visibility {vis:.1f}%.")

    save_contact_sheet(gallery, OUT / "gallery.png")
    state = ("art-first beats baseline" if passing and winner["visibility"] < baseline["best"]
             else "art-first did not beat baseline" if passing
             else "no strict art-first pass; legacy defaults retained")
    elapsed = time.monotonic() - started
    report, dated, summary = write_reports(rows, gallery, baseline, winner,
                                           beautify_row, elapsed, state)
    print("\n" + summary)
    print(f"Gallery contact sheet: {OUT / 'gallery.png'}")
    return 0 if passing else 1


if __name__ == "__main__":
    raise SystemExit(main())
