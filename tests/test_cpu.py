"""CPU-only tests for QR payload selection, CLI sweep parsing, and decoding."""

import qrcode
from qrcode.constants import ERROR_CORRECT_H
from PIL import Image

import artistic_generate
import verify


def test_exact_payload_qr_version_selection():
    payload = "https://bit.ly/qrrz"
    expected = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=1, border=4)
    expected.add_data(payload, optimize=1)
    expected.make(fit=True)
    assert artistic_generate._exact_control_qr_info(payload) == (
        expected.version, len(expected.modules)
    )
    assert artistic_generate._build_exact_control_qr(payload, 512, 0)[1:] == (
        expected.version, len(expected.modules)
    )


def test_sweep_cli_seeds_count_scales_and_guidance_ends():
    parser = artistic_generate._parser(artistic_generate.DEFAULTS)
    args = parser.parse_args([
        "--subject", "sample mascot", "--sweep", "--seeds", "2,3,8",
        "--count", "5", "--scales", "1.5,1.8", "--guidance-ends", "0.8,0.9",
    ])
    seeds, scales, ends = artistic_generate._parse_sweep_options(args, parser)
    assert seeds == [2, 3, 8]
    assert scales == [1.5, 1.8]
    assert ends == [0.8, 0.9]

    args = parser.parse_args(["--subject", "sample mascot", "--sweep", "--count", "3"])
    seeds, scales, ends = artistic_generate._parse_sweep_options(args, parser)
    assert seeds == [1, 2, 3]
    assert scales == [1.8]
    assert ends == [0.9]


def test_plain_qr_decodes_with_both_cpu_decoders():
    payload = "https://bit.ly/qrrz"
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=12, border=4)
    qr.add_data(payload)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    image = image.resize((512, 512), Image.Resampling.NEAREST)
    assert payload in verify.decode_zxing(image)
    assert verify.decode_opencv(image) == payload
