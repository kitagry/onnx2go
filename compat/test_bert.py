from pathlib import Path
import subprocess
import tempfile
import unittest

from bert import build_standalone, check_generation, module_files
from probe import command


class BERTGeneration(unittest.TestCase):
    def test_nested_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "standalone"
            package.mkdir()
            (package / "model.go").write_text("package standalone\n")
            (root / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
            build_standalone(root)
            search = package / "cmd" / "search"
            search.mkdir(parents=True)
            main = search / "main.go"
            main.write_text('package main\nimport _ "model"\nfunc main() {}\n')
            command(["go", "build", "-mod=readonly", "-buildvcs=false", "./standalone"], root)
            with self.assertRaises(subprocess.CalledProcessError) as failed:
                build_standalone(root)
            self.assertIn("model", failed.exception.stderr)
            main.write_text("package main\nfunc main() {}\n")
            build_standalone(root)
            with self.assertRaisesRegex(AssertionError, "search"):
                check_generation(root, module_files(root), "", "")

    def test_module_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "encoder"
            output.mkdir()
            before = module_files(root)
            check_generation(root, before, "", "")
            for path in (root / "go.mod", root / "go.sum",
                         output / "go.mod", output / "go.sum"):
                with self.subTest(path=path):
                    before = module_files(root)
                    path.write_bytes(b"existing\r\n")
                    with self.assertRaises(AssertionError):
                        check_generation(root, before, "", "")
                    before = module_files(root)
                    check_generation(root, before, "", "")
                    path.write_bytes(b"existing\n")
                    with self.assertRaises(AssertionError):
                        check_generation(root, before, "", "")

    def test_dependency_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stdout, stderr in (("go get example.org/lib", ""), ("", "run go get example.org/lib")):
                with self.assertRaises(AssertionError):
                    check_generation(root, {}, stdout, stderr)
