#!/usr/bin/env python3
"""Offline unit tests for ComfyUI-Radiance and ComfyUI-Radiance-MiniMax."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
COMFY_DIR = ROOT / "integrations" / "comfyui" / "ComfyUI-Radiance"
MINIMAX_DIR = ROOT / "integrations" / "comfyui" / "ComfyUI-Radiance-MiniMax"


def _load_minimax_module():
    """Import MiniMax radiance_node.py with lightweight stubs for ComfyUI-only modules."""
    stub_names = ["folder_paths", "comfy_api", "comfy_api.latest", "comfy_api.input_impl"]
    need_requests_stub = importlib.util.find_spec("requests") is None
    if need_requests_stub:
        stub_names.append("requests")

    saved = {n: sys.modules.get(n) for n in stub_names}
    try:
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_output_directory = lambda: "/tmp"

        comfy_api = types.ModuleType("comfy_api")
        comfy_latest = types.ModuleType("comfy_api.latest")
        io_ns = types.SimpleNamespace(ComfyNode=object)
        comfy_latest.io = io_ns
        comfy_latest.ui = types.SimpleNamespace()
        comfy_latest.Types = types.SimpleNamespace()
        comfy_input = types.ModuleType("comfy_api.input_impl")
        comfy_input.VideoFromFile = object

        sys.modules["folder_paths"] = folder_paths
        sys.modules["comfy_api"] = comfy_api
        sys.modules["comfy_api.latest"] = comfy_latest
        sys.modules["comfy_api.input_impl"] = comfy_input
        if need_requests_stub:
            sys.modules["requests"] = types.ModuleType("requests")

        spec = importlib.util.spec_from_file_location(
            "minimax_radiance_node", MINIMAX_DIR / "radiance_node.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class MiniMaxNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mm = _load_minimax_module()

    def test_custom_size_rejects_trailing_garbage_and_zero_dimensions(self):
        for bad in ("512x512foo", "abc512x512", "0x512", "512x0", "0x0", "", "512"):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                self.mm._custom_size(bad)

    def test_custom_size_accepts_valid_dimensions(self):
        self.assertEqual(self.mm._custom_size("864x480"), "864x480")
        self.assertEqual(
            self.mm._resolve_size({"resolution": "custom", "custom_size": " 512 x 512 "}, "16:9"),
            "512x512",
        )

    def test_validate_inputs_accepts_default_call(self):
        self.assertTrue(self.mm.RadianceMiniMax.validate_inputs())
        self.assertTrue(self.mm.RadianceMiniMax.validate_inputs(loras="a", lora2="b"))

    def test_frontend_scripts_cancel_inflight_fetches_on_removal(self):
        main_js = (COMFY_DIR / "web" / "radiance.js").read_text()
        self.assertIn("AbortController", main_js)
        self.assertIn("onRemoved", main_js)

        mm_js = (MINIMAX_DIR / "web" / "radiance_size.js").read_text()
        self.assertIn("AbortController", mm_js)
        self.assertIn("onRemoved", mm_js)
        self.assertIn("encodeURIComponent(model)", mm_js)

    def test_download_to_closes_fd_if_fdopen_fails(self):
        client_py = (COMFY_DIR / "radiance_client.py").read_text()
        self.assertIn("if fd >= 0:", client_py)
        self.assertIn("os.close(fd)", client_py)


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(MiniMaxNodeTest))

    has_requests = importlib.util.find_spec("requests") is not None
    has_numpy = importlib.util.find_spec("numpy") is not None
    has_pil = importlib.util.find_spec("PIL") is not None

    # radiance_client.py imports requests, numpy and PIL at module level, and every
    # ComfyUI-Radiance suite imports radiance_client, so all three are needed to load any of them.
    missing = [name for name, ok in (("requests", has_requests), ("numpy", has_numpy),
                                     ("PIL", has_pil)) if not ok]
    if not missing:
        test_dir = str(COMFY_DIR / "tests")
        if str(COMFY_DIR) not in sys.path:
            sys.path.insert(0, str(COMFY_DIR))
        for pat in ["test_proxy.py", "test_payload.py", "test_client.py", "test_media.py"]:
            suite.addTests(loader.discover(test_dir, pattern=pat))
    else:
        print(f"comfyui_test: skipping ComfyUI-Radiance suites ({'/'.join(missing)} unavailable)")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
