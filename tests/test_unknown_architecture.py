#!/usr/bin/env python3
"""A GGUF of an architecture ds4 does not know is refused by its name."""
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

DS4 = str(pathlib.Path(sys.argv.pop(1) if len(sys.argv) > 1 else "./ds4").resolve())
GGUF_STRING = 8


def gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def load_error(architecture):
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1 if architecture else 0)
    if architecture:
        header += gguf_string("general.architecture")
        header += struct.pack("<I", GGUF_STRING) + gguf_string(architecture)
    with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
        f.write(header + bytes(4096))
        f.flush()
        run = subprocess.run([DS4, "-m", f.name, "-p", "x"], capture_output=True, text=True, timeout=60)
    assert run.returncode != 0
    return run.stderr


class UnknownArchitecture(unittest.TestCase):
    def test_unknown_architecture_is_named(self):
        err = load_error("some_new_arch")
        self.assertIn("some_new_arch", err)
        self.assertIn("older than the model", err)
        self.assertNotIn("deepseek4.block_count", err)

    def test_known_architectures_reach_their_own_validation(self):
        for arch, key in (("deepseek4", "deepseek4."), ("hy_v4_flash", "hy_v4_flash.")):
            with self.subTest(arch=arch):
                self.assertIn("metadata key is missing: " + key, load_error(arch))

    def test_file_without_an_architecture_is_checked_as_deepseek4(self):
        self.assertIn("deepseek4.block_count", load_error(None))


if __name__ == "__main__":
    unittest.main()
