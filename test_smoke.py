"""GPU-free smoke tests for QR construction, verification, and defaults."""
import ast
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageChops
import cv2
import qrcode
from qrcode.constants import ERROR_CORRECT_H

import generate
import verify
from weave_art_qr import weave
from artistic_generate import prompt_module_style


ROOT = Path(__file__).resolve().parent
DEFAULT_URL = "https://qrazy.onrender.com/?qr=900"


def cli_default(script: Path, option: str):
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        if not isinstance(node.args[0], ast.Constant) or node.args[0].value != option:
            continue
        for keyword in node.keywords:
            if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value
    raise AssertionError(f"{script.name} does not declare a literal default for {option}")


class SmokeTests(unittest.TestCase):
    def test_build_qr_is_version_4_33_modules_error_correction_h(self):
        qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=16, border=4)
        qr.add_data(DEFAULT_URL)
        qr.make(fit=True)
        self.assertEqual(qr.version, 4, "default URL must encode as QR version 4")
        self.assertEqual(len(qr.modules), 33, "version 4 must contain 33 QR modules per side")

        expected = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        expected = expected.resize((768, 768), Image.Resampling.NEAREST)
        actual = generate.build_qr(DEFAULT_URL, size=768, gray_bg=False)
        self.assertIsNone(ImageChops.difference(actual, expected).getbbox(),
                          "build_qr must use error correction H and preserve the reference QR modules")

    def test_verify_image_accepts_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "control_qr.png"
            generate.build_qr(DEFAULT_URL, size=768, gray_bg=False).save(control)
            result = generate.verify_image(control, DEFAULT_URL)
        self.assertEqual(result["classification"], "SCAN_OK",
                         "the real control QR must pass all three strict checks")
        self.assertTrue(result["passed"], "the real control QR must be accepted")

    def test_verify_image_rejects_art_only_fixture_when_present(self):
        art_only = ROOT.parent / "shinchan-balloon-art-only.png"
        if not art_only.is_file():
            self.skipTest("parent fixture shinchan-balloon-art-only.png is not present")
        art_result = generate.verify_image(art_only, DEFAULT_URL)
        self.assertFalse(art_result["passed"], "art-only painting must not pass as the expected QR")
        self.assertEqual(art_result["classification"], "FAIL",
                         "art-only painting must fail the full-size exact URL check")

    def test_both_cli_url_defaults_are_onrender(self):
        self.assertEqual(cli_default(ROOT / "generate.py", "--url"), DEFAULT_URL,
                         "generate.py --url default must be the onrender URL")
        self.assertEqual(cli_default(ROOT / "verify.py", "--expected"), DEFAULT_URL,
                         "verify.py --expected default must be the onrender URL")

    def test_check_url_returns_false_for_unresolvable_domain(self):
        try:
            result = generate.check_url(
                "https://nonexistent-domain-12345.example/?q=1", timeout=1)
        except Exception as exc:  # the check must turn DNS errors into a bool
            self.fail(f"check_url must return False, not raise, for an unresolvable host: {exc}")
        self.assertFalse(result, "a definitive DNS name-not-found error must stop generation")

    def test_check_url_returns_true_when_onrender_is_reachable(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = generate.check_url(DEFAULT_URL, timeout=3)
        if "(HTTP " not in output.getvalue():
            self.skipTest("onrender did not return an HTTP response from this network")
        self.assertTrue(result, "a reachable onrender URL must allow generation")

    def test_full_size_only_pass_is_near_miss_not_scan_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.png"
            Image.new("RGB", (768, 768), "white").save(image_path)
            with mock.patch("generate.decode_with_zxing", side_effect=[
                    (True, DEFAULT_URL), (False, None), (False, None)]), \
                 mock.patch("generate.decode_with_opencv", return_value=(False, None)):
                result = generate.verify_image(image_path, DEFAULT_URL)
        self.assertFalse(result["passed"], "full-size-only success must fail the strict three-check rule")
        self.assertEqual(result["classification"], "NEAR_MISS",
                         "full-size-only success must be classified as NEAR_MISS")

    def test_weave_rejects_contrast_profiles_that_can_invert_qr_bits(self):
        scene = Image.new("RGB", (768, 768), "green")
        for dark_max, light_min in ((152, 120), (49, 152), (120, 211)):
            with self.subTest(dark_max=dark_max, light_min=light_min):
                with self.assertRaises(ValueError):
                    weave(scene, DEFAULT_URL, dark_max, light_min)

    def test_target_finder_style_scans_at_reference_resolution(self):
        scene_path = ROOT / "outputs" / "art_scene.png"
        if not scene_path.is_file():
            self.skipTest("outputs/art_scene.png fixture is not present")
        scene = Image.open(scene_path).resize((896, 896), Image.Resampling.LANCZOS)
        image = weave(scene, DEFAULT_URL, 100, 170, "cluster", 0.82,
                      "target", 0.32, "target")
        checks = verify.run_checks(image, DEFAULT_URL)
        self.assertEqual(verify.classification(checks), "SCAN_OK",
                         "target finders must pass exact full/512/JPEG checks at 896 px")

    def test_prompt_selects_matching_module_motif(self):
        for prompt in ("field of flowers at dusk", "mossy forest with leaves",
                       "starry galaxy", "quiet mountain village"):
            with self.subTest(prompt=prompt):
                self.assertEqual(prompt_module_style(prompt), "cluster")

    def test_opencv_decoder_error_is_a_clean_failure(self):
        image = Image.new("RGB", (64, 64), "white")
        with mock.patch.object(cv2.QRCodeDetector, "detectAndDecode",
                               side_effect=cv2.error("synthetic decoder error")):
            self.assertEqual(generate.decode_with_opencv(image, DEFAULT_URL), (False, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
