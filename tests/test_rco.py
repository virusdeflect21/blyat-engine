import argparse
import contextlib
import importlib.util
import io
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("blyat_rco", ROOT / "tools" / "rco.py")
rco = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rco
spec.loader.exec_module(rco)


class RcoTests(unittest.TestCase):
    def run_cli(self, *args):
        output, error = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["rco.py", *args]), contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            code = rco.main()
        return code, output.getvalue(), error.getvalue()

    def test_default_uses_q8_engram_and_titus(self):
        code, output, _ = self.run_cli("plan")
        self.assertEqual(code, 0)
        args = shlex.split(output.splitlines()[1])
        self.assertIn("--blyat-resident", args)
        self.assertIn("--offline", args)
        self.assertTrue(args[args.index("--model") + 1].endswith("IQ3_XXS-00001-of-00002.gguf"))
        self.assertTrue(args[args.index("--ple") + 1].endswith("-Q8_0.gguf"))
        self.assertIn("--loop-file", args)
        self.assertEqual(args[args.index("--spec-type") + 1], "none")

    def test_mtp_mode_loads_same_model_without_adapter(self):
        code, output, _ = self.run_cli("plan", "--mode", "mtp", "--quant", "iq2-s")
        self.assertEqual(code, 0)
        args = shlex.split(output.splitlines()[1])
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertTrue(args[args.index("--model") + 1].endswith("IQ2_S-00001-of-00002.gguf"))
        self.assertNotIn("--loop-file", args)
        self.assertTrue(args[args.index("--ple") + 1].endswith("-Q8_0.gguf"))

    def test_insufficient_ram_stops_before_launch(self):
        with patch.object(rco, "available_ram", return_value=8 * rco.GIB), patch.object(rco.os, "execv") as launch:
            code, _, error = self.run_cli("serve")
        self.assertEqual(code, 1)
        self.assertIn("37.8 GiB", error)
        launch.assert_not_called()

    def test_insufficient_disk_stops_before_download(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                rco.shutil, "disk_usage", return_value=argparse.Namespace(free=7 * rco.GIB)
        ), patch.object(rco.subprocess, "run") as download:
            code, _, error = self.run_cli("fetch", "--assets", folder)
        self.assertEqual(code, 1)
        self.assertIn("37.39 GB", error)
        download.assert_not_called()
