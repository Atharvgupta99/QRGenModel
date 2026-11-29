"""Parameter sweep for QR ControlNet, with strict decode verification.

Run with the project's activated venv and a CUDA GPU. This script only writes
candidate images and results under outputs/; it never changes verification.
"""
import argparse
import shutil
import time
from pathlib import Path

import torch

from generate import PRESETS, NEGATIVE, build_qr, check_url, load_pipeline, qr_version, verify_image


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
CANDIDATES = OUT / "sweep_candidates"
REPORT = OUT / "sweep_results.md"
URL = "https://qrazy.onrender.com/?qr=900"
SEEDS = (42, 2026)
SCALES = (1.8, 1.5, 1.3)
STRENGTHS = (0.65, 0.75, 0.85)
GUIDANCES = (7.5, 5.0)


def write_report(rows, state, error=None):
    lines = ["# QR generation sweep", "", f"Target: `{URL}`", "",
             "Strict SCAN_OK rule: ZXing must decode the exact URL at full size, 512 px, and JPEG 90.",
             "", f"Status: **{state}**", "",
             "| Stage | Model | Size | Preset | Scale | Strength | Guidance | Seed | Full | 512 | JPEG90 | Result |",
             "|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|"]
    for row in rows:
        lines.append("| {stage} | {model} | {size} | {preset} | {scale} | {strength} | {guidance} | {seed} | {full} | {p512} | {jpeg} | {result} |".format(**row))
    if error:
        lines.extend(["", "## Error", "", f"```text\n{error}\n```"])
    winner = next((r for r in rows if r["result"] == "SCAN_OK"), None)
    if winner:
        lines.extend(["", "## Winning settings", "",
                      f"{winner['model']}, {winner['size']} px, {winner['preset']} preset, control scale {winner['scale']}, img2img strength {winner['strength']}, guidance {winner['guidance']}, seed {winner['seed']}.",
                      "The passing image is saved in `outputs/` with a `SCAN_OK_` prefix."])
    else:
        lines.extend(["", "## Outcome", "", "No candidate in the recorded runs passed all three exact ZXing checks. No winning defaults can be claimed from these results."])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_result(rows, stage, model, size, preset, scale, strength, guidance, seed,
               image, label):
    name = f"{label}_scale{scale}_strength{strength}_guidance{guidance}_seed{seed}.png"
    path = CANDIDATES / name
    image.save(path)
    check = verify_image(path, URL)
    checks = check["checks"]
    full = checks.get("full", ("?", False, None))[1] is True
    small = checks.get("512px", ("?", False, None))[1] is True
    jpeg = checks.get("jpeg90", ("?", False, None))[1] is True
    result = "SCAN_OK" if check["passed"] else "FAIL"
    row = {"stage": stage, "model": model, "size": size, "preset": preset,
           "scale": scale, "strength": strength, "guidance": guidance,
           "seed": seed, "full": "PASS" if full else "FAIL",
           "p512": "PASS" if small else "FAIL", "jpeg": "PASS" if jpeg else "FAIL",
           "result": result}
    rows.append(row)
    if check["passed"]:
        winner = OUT / f"SCAN_OK_{name}"
        shutil.copy2(path, winner)
        return winner
    return None


def run_one(pipe, rows, stage, model, size, preset, scale, strength, guidance, seed, control):
    result = pipe(
        prompt=PRESETS[preset], negative_prompt=NEGATIVE,
        image=control, control_image=control,
        width=size, height=size, guidance_scale=guidance,
        controlnet_conditioning_scale=scale, strength=strength,
        num_inference_steps=30, generator=torch.manual_seed(seed),
    ).images[0]
    return add_result(rows, stage, model, size, preset, scale, strength,
                      guidance, seed, result, stage.lower().replace(" ", "_"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-url-check", action="store_true",
                        help="Skip reachability check only if you verified the destination yourself")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    CANDIDATES.mkdir(exist_ok=True)
    rows = []
    if not args.skip_url_check and not check_url(URL):
        write_report(rows, "BLOCKED: URL reachability check failed")
        print(f"URL check failed; no images generated. See {REPORT}")
        return 2

    version, modules = qr_version(URL)
    print(f"URL QR version {version}, {modules}x{modules}; loading Monster pipeline.")
    try:
        pipe = load_pipeline("monster", low_vram=True)
    except Exception as exc:
        write_report(rows, "BLOCKED: pipeline could not load", repr(exc))
        print(f"Pipeline load failed: {exc}\nSee {REPORT}")
        return 2

    def stage_grid(pipe, stage, model, size, preset, tuples, control):
        for scale, strength, guidance, seed in tuples:
            started = time.time()
            print(f"{stage}: model={model} size={size} scale={scale} strength={strength} guidance={guidance} seed={seed}")
            try:
                winner = run_one(pipe, rows, stage, model, size, preset,
                                 scale, strength, guidance, seed, control)
                write_report(rows, "SCAN_OK found" if winner else "running")
            except Exception as exc:
                rows.append({"stage": stage, "model": model, "size": size,
                             "preset": preset, "scale": scale, "strength": strength,
                             "guidance": guidance, "seed": seed, "full": "—",
                             "p512": "—", "jpeg": "—", "result": f"ERROR: {type(exc).__name__}"})
                write_report(rows, "generation error", repr(exc))
                print(f"Generation failed: {exc}\nSee {REPORT}")
                raise
            print(f"Result: {'SCAN_OK' if winner else 'FAIL'} ({time.time()-started:.0f}s)")
            if winner:
                return winner
        return None

    try:
        control = build_qr(URL, size=768, gray_bg=True)
        # Strongest control, least denoising first; use both guidance values and
        # both fixed seeds for each point, with no duplicate parameter points.
        grid = [(scale, strength, guidance, seed)
                for scale in SCALES for strength in STRENGTHS
                for guidance in GUIDANCES for seed in SEEDS]
        first = (1.8, 0.65, 7.5, 42)
        recovered = CANDIDATES / "sweep_scale1.8_strength0.65_guidance7.5_seed42.png"
        if recovered.exists():
            print("Found saved first candidate from interrupted run; scoring it without regenerating.")
            image = __import__("PIL.Image", fromlist=["Image"]).open(recovered).convert("RGB")
            winner = add_result(rows, "Sweep", "Monster v2", 768, "shinchan",
                                *first[:3], first[3], image, "sweep")
            grid.remove(first)
            write_report(rows, "SCAN_OK found" if winner else "running")
        else:
            winner = None
        if not winner:
            winner = stage_grid(pipe, "Sweep", "Monster v2", 768, "shinchan", grid, control)

        if not winner:
            # Rank the tested parameter points by number of passing image
            # transformations, then module agreement is intentionally not used
            # to call a winner: alternatives use the first best grid setting.
            best = max(rows, key=lambda r: (sum(r[k] == "PASS" for k in ("full", "512", "jpeg")),
                                            float(r["scale"]), -float(r["strength"]),
                                            float(r["guidance"])))
            setting = (float(best["scale"]), float(best["strength"]),
                       float(best["guidance"]))
            alt_seeds = SEEDS
            print(f"Grid failed; best observed point by strict checks: {setting}; testing structural alternatives.")
            for model in ("diontimmer",):
                pipe_alt = load_pipeline(model, low_vram=True)
                control_alt = build_qr(URL, size=768, gray_bg=False)
                winner = stage_grid(pipe_alt, "DionTimmer", model, 768, "shinchan",
                                    [(setting[0], setting[1], setting[2], s) for s in alt_seeds], control_alt)
                del pipe_alt
                if winner:
                    break
            if not winner:
                control = build_qr(URL, size=640, gray_bg=True)
                winner = stage_grid(pipe, "Size 640", 640, "shinchan",
                                    [(setting[0], setting[1], setting[2], s) for s in alt_seeds], control)
            if not winner:
                winner = stage_grid(pipe, "Grass preset", "Monster v2", 768, "shinchan-grass",
                                    [(setting[0], setting[1], setting[2], s) for s in alt_seeds],
                                    build_qr(URL, size=768, gray_bg=True))
        write_report(rows, "SCAN_OK found" if winner else "complete: no SCAN_OK image")
    except Exception as exc:
        write_report(rows, "aborted after generation error", repr(exc))
        return 2
    print(f"Sweep complete: {len(rows)} image(s), {'winner: ' + str(winner) if winner else 'no strict pass'}")
    print(f"Results: {REPORT}")
    return 0 if winner else 1


if __name__ == "__main__":
    raise SystemExit(main())
