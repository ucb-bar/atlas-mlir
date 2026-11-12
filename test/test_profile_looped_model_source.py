"""The model profiler binds extracted simulator source to a Git commit."""

import os
import shutil
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from tools.profile_looped_model import model_source_identity


class ModelSourceIdentityTest(unittest.TestCase):
    def test_exact_tree_and_changed_or_extra_source(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            root = Path(directory)
            repository = root / "repository"
            repository.mkdir()
            subprocess.run(["git", "init", "-q", str(repository)], check=True)
            package = repository / "npu_model"
            package.mkdir()
            (package / "__init__.py").write_text("REVISION = 1\n")
            subprocess.run(["git", "-C", str(repository), "add", "npu_model/__init__.py"], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.test",
                    "commit",
                    "-qm",
                    "source",
                ],
                check=True,
            )
            revision = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
            ).stdout.strip()
            source = root / "source"
            shutil.copytree(package, source / "npu_model")
            args = Namespace(model_root=source, model_git_dir=repository / ".git", model_revision=revision)
            self.assertEqual(model_source_identity(args)["revision"], revision)

            (source / "npu_model/__init__.py").write_text("REVISION = 2\n")
            with self.assertRaisesRegex(ValueError, "differs from Git commit"):
                model_source_identity(args)
            (source / "npu_model/__init__.py").write_text("REVISION = 1\n")
            (source / "npu_model/extra.py").write_text("unexpected = True\n")
            with self.assertRaisesRegex(ValueError, "untracked files"):
                model_source_identity(args)


if __name__ == "__main__":
    unittest.main()
