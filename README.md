# Qrazy Artistic QR Generator

Create a URL QR code, turn it into an illustration with Stable Diffusion 1.5
and a QR ControlNet, then verify the generated image with ZXing and OpenCV.
Generation and QR decoding run locally; the first model load downloads model
weights from Hugging Face. A successful software decode is not a promise that
every camera can scan the image.

LIVE LINK : https://qrazy.onrender.com/

## Examples

An artistic QR example based on the crocodile design, followed by the contact
sheet comparing generated sweep candidates at different seeds and ControlNet
scales. The images are optimized copies and each is under 500 KB.

<p align="center">
  <img src="assets/example-qr-monster.png.png" alt="Colorful hand-painted crocodile QR illustration" width="540">
</p>

<p align="center">
  <img src="assets/qr915.jpeg" alt="Contact sheet of crocodile QR sweep results across seeds and scales" width="900">
</p>

## Requirements

- Windows 10/11 or Linux, Python 3.10–3.12 (Python 3.11 is used in CI).
- NVIDIA GPU with a CUDA-capable driver. 6–8 GB VRAM is a practical target;
  4 GB may work with CPU offload and smaller generation settings, but is slower.
- Allow roughly 15 GB free disk space for Python packages, model downloads,
  and generated images. Model weights are several gigabytes and are downloaded
  on the first run; they are not included here.

## Install

From the project directory, create and activate an environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On Linux, activate with `source .venv/bin/activate`.

Install the CUDA 12.1 PyTorch wheel from the PyTorch index (not the default
package index):

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Then install matching torchvision and the project dependencies:

```bash
pip install torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Optional prompt weighting is listed separately. Compel 2.5.1 requires
`transformers>=5`, which conflicts with the tested `transformers==4.46.3` pin.
The generator warns and falls back to an ordinary prompt if Compel is missing
or incompatible. Do not install this optional file into the pinned environment
unless you also intend to change and retest the Transformers stack.

## Models and first run

The first generation downloads these weights:

- Base model: `runwayml/stable-diffusion-v1-5`
- Default QR ControlNet: `monster-labs/control_v1p_sd15_qrcode_monster`, `v2`
  subfolder
- Alternative ControlNet: `DionTimmer/controlnet_qrcode-control_v1p_sd15`

Example normal run:

```bash
python artistic_generate.py --url "https://qrazy.app/q/SUN-042" --subject "a smiling crocodile mascot" --seed 42
```

Example Stage 1 sweep:

```bash
python artistic_generate.py --url "https://qrazy.app/q/SUN-042" --subject "a smiling crocodile mascot" --sweep --count 5 --scales 1.5,1.8 --guidance-ends 0.8,0.9 --cfg 9.0
python artistic_generate.py --url "https://qrazy.app/q/SUN-042" --subject "a smiling crocodile mascot" --sweep --seeds 2,3,8 --scales 1.5,1.8
```

The sweep accepts seed ranges (`--seeds 1-5`) or lists (`--seeds 2,3,8`);
`--seeds` takes precedence over `--count`. `--count N` starts at
`--start-seed` (default 1). Use comma-separated `--scales` and
`--guidance-ends` to compare settings. Without sweep options it uses five
seeds, scale 1.8, and the configured Stage 1 guidance end.

Verify an image later:

```bash
python verify.py path/to/image.png --expected "https://qrazy.app/q/SUN-042"
```

## Options and defaults

- `--subject`: the artwork subject; the configured gouache style is added.
- `--seed`: reproducible seed for a generation attempt.
- Stage 1 defaults: 768px, 30 steps, ControlNet scale from
  `artistic_config.json`, guidance end 0.9, CFG 9.0, subject strength 1.3.
  Override guidance end with `--guidance-end`, CFG with `--cfg`, or subject
  weight with `--subject-strength`.
- `--sweep`: Stage 1 only. Set one or more scales with `--scales` and one or
  more guidance windows with `--guidance-ends`. Results are ranked with images
  decoded by both libraries first, then by the color fraction art score.
- `--debug`: save the control QR and intermediate outputs.
- `--legacy-weave`: use the older plain-scene plus QR weaving workflow.
- `--enable-safety-checker`: opt in to the Stable Diffusion safety checker.
  It is disabled by default in the current pipeline.
- `--no-offload`: keep model weights on the GPU; use only when VRAM allows.

The art score is the fraction of pixels whose luminance is neither near-black
nor near-white. Scores below 0.35 are flagged as “too QR-like”; it is a rough
visual measure, not a scannability score.

## How scanning is verified

Generated candidates are checked against the exact expected URL with ZXing
and OpenCV at full size and, where the workflow supports it, reduced/compressed
variants. The URL must match; merely detecting a QR-shaped pattern is not a
pass. Passing ZXing and OpenCV does not guarantee every phone will scan it.
Test the saved image with real devices at the intended display and print size
before publishing or printing.

## Troubleshooting

- **SSL certificate warning during URL check:** check the system clock and
  certificate store, update Python/certificates, or use `--skip-url-check` if
  the address is already known to be correct.
- **Torch/Transformers version mismatch:** activate the project environment,
  install CUDA PyTorch from the command above first, then install
  `requirements.txt`. Keep Compel out of this environment unless upgrading
  Transformers deliberately.
- **CUDA out of memory:** use CPU offload (the default), lower generation
  resolution to 640 or 512, or close other GPU applications.
- **Generation is very slow:** other applications may be using the GPU; check
  GPU utilization and close unnecessary workloads. CPU offload also trades
  speed for lower VRAM use.
- **No decode:** try another seed or a sweep with a higher ControlNet scale or
  guidance end; verify the result on a phone before relying on it.

## Third-party models and licenses

The model cards report these licenses; review their terms before use:

- Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`): CreativeML Open
  RAIL-M. [Model card](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- Monster Labs QR ControlNet (`monster-labs/control_v1p_sd15_qrcode_monster`,
  v2): OpenRAIL++. [Model card](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster)
- DionTimmer QR ControlNet (`DionTimmer/controlnet_qrcode-control_v1p_sd15`):
  OpenRAIL++. [Model card](https://huggingface.co/DionTimmer/controlnet_qrcode-control_v1p_sd15)

The code also uses PyTorch, Diffusers, Transformers, Accelerate, Hugging Face
Hub, Safetensors, Pillow, NumPy, python-qrcode, OpenCV, and ZXing-C++. Follow
the applicable licenses and notices for each dependency. **Model weights are
not included in this repository**; the user downloads them from Hugging Face
and must follow each model's license and use restrictions. The SD pipelines
disable their safety checker unless `--enable-safety-checker` is passed.

## Project structure

```text
artistic_generate.py       prompt-driven ControlNet QR generation
generate.py                QR generation and shared pipeline utilities
verify.py                  QR decoders and image verification
diagnose.py                image and module diagnostics
weave_art_qr.py            legacy artwork/QR weaving
sweep.py, art_sweep.py     parameter exploration tools
artistic_config.json       artistic prompt and generation defaults
requirements*.txt          CUDA runtime, core, optional, and CI dependencies
assets/                    small README example images
outputs/                   local generated files; ignored by Git
.github/workflows/ci.yml   CPU-only lint/verification workflow
```
