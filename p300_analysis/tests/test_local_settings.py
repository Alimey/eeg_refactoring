"""Личные настройки config_local.py / settings_local.py переопределяют общие."""

import contextlib
import importlib.util
import io
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()) as output:
        spec.loader.exec_module(module)
    return module, output.getvalue()


class LocalSettingsTests(unittest.TestCase):
    def test_config_local_overrides_and_extends(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.py"
            shutil.copyfile(ROOT / "config.py", config)
            plain, message = load(config, "config_copy")
            self.assertEqual(message, "")
            (Path(tmp) / "config_local.py").write_text(
                'SUBJECTS = [(1, 2)]\nEPOCH_TRANSITION = "both"\nSUBJECT_COMPONENTS[(9, 9)] = 3\n',
                encoding="utf-8")
            local, message = load(config, "config_copy_local")
            self.assertIn("Локальные настройки", message)
            self.assertEqual(local.SUBJECTS, [(1, 2)])
            self.assertEqual(local.EPOCH_TRANSITION, "both")
            self.assertEqual(local.SUBJECT_COMPONENTS[(9, 9)], 3)
            self.assertEqual({k: v for k, v in local.SUBJECT_COMPONENTS.items() if k != (9, 9)},
                             plain.SUBJECT_COMPONENTS)
            self.assertEqual(local.CONTRASTS, plain.CONTRASTS)

    def test_every_settings_file_supports_local_override(self):
        for path in sorted((ROOT / "experiments").glob("*/settings.py")):
            self.assertIn('with_name("settings_local.py")', path.read_text(encoding="utf-8"), path)


if __name__ == "__main__":
    unittest.main()
