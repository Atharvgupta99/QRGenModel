# Current verified QR settings

## 4. Models and parameters

- Base model: `runwayml/stable-diffusion-v1-5`, fp16.
- Default ControlNet: Monster v2, `monster-labs/control_v1p_sd15_qrcode_monster`, subfolder `v2`.
- Generator baseline winner (QR-dominant): 768 px, `shinchan` preset, control scale `1.8`, img2img strength `0.65`, guidance `7.5`, seed `42`.
- The P2 recipe (Monster v2, 768 px, scale 1.8, strength 0.65, guidance 7.5, seed 42) passed ZXing exact-URL checks at full size, 512 px, and JPEG quality 90. Its QR-dominant generated image was cleared during P7 output cleanup.
- Visual caveat: this first passing image is QR-dominant with small character details; the sweep optimized for a strict scan pass and did not establish the final art/scan balance.
- Generator retries use scale `1.8` and vary the seed. A pass is not guaranteed for other seeds; keep the strict verification gate.
- Sweep results: `outputs/sweep_results.md`. The sweep stopped after this first passing candidate, so DionTimmer, 640 px, and `shinchan-grass` were not tested.
- P7 art-first diffusion alone did not pass strict ZXing. The current balanced result is produced by `python weave_art_qr.py` from `outputs/art_scene.png`; it preserves the quiet zone, timing, and alignment patterns, and textures finder/payload modules from the art while retaining exact QR module bits. `outputs/SCAN_OK_balanced_art.png` passed ZXing exact-URL checks at full size, 512 px, and JPEG 90. Measured QR visibility is 5.4% versus 39.1% for the old-six best; mean saturation is 63.0%. See `outputs/woven_results.md` for the tested checks.

## 5. URL reachability check

- `generate.py` checks with a ranged GET, reads at most 1024 response bytes, follows redirects, uses a 30-second per-attempt timeout by default, and retries up to three times with backoff. Override with `--url-timeout`.
- A definitive DNS name-not-found result stops generation. Connection refused, timeout, HTTP/server errors, and other transient failures warn that the URL could not be verified from this network and allow generation to continue. The onrender URL has returned HTTP 200 from another network.
- `--skip-url-check` continues to bypass the check.

## 8. Smoke test

- Run `python -m py_compile generate.py verify.py check_gpu.py diagnose.py test_smoke.py` and `python test_smoke.py` after changes to the core QR or verification behavior.
- The smoke test uses only `unittest`; it requires no GPU or model downloads. The onrender reachability case skips if this network cannot return an HTTP response, and the parent art-only fixture case skips if that fixture is absent.
