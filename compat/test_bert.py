from pathlib import Path
import tempfile
import unittest

from bert import check_generation, module_files


class BERTGeneration(unittest.TestCase):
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
