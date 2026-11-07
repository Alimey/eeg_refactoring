"""Набор испытуемых и режим переходов отдельного исследования."""

import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from analysis_scope import configure_experiment, transition_mode


class ConfigureExperimentTests(unittest.TestCase):
    def run_quietly(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return configure_experiment(*args)

    def test_none_uses_main_config(self):
        with patch.object(config, "SUBJECTS", [(0, 1)]), patch.object(config, "EPOCH_TRANSITION", "both"):
            self.assertEqual(self.run_quietly(None, None), [(0, 1)])
            self.assertEqual(transition_mode(), "both")

    def test_experiment_values_override_main_config(self):
        with patch.object(config, "SUBJECTS", [(0, 1)]), patch.object(config, "EPOCH_TRANSITION", "both"):
            self.assertEqual(self.run_quietly([(1, 0), (1, 2)], "to_test"), [(1, 0), (1, 2)])
            self.assertEqual(transition_mode(), "to_test")

    def test_invalid_values(self):
        with patch.object(config, "EPOCH_TRANSITION", "both"):
            with self.assertRaisesRegex(ValueError, "EPOCH_TRANSITION"):
                self.run_quietly([(0, 0)], "forward")
            with self.assertRaisesRegex(ValueError, "Нет записи"):
                self.run_quietly([(0, 99)], None)
            with self.assertRaisesRegex(ValueError, "Не выбраны"):
                self.run_quietly([], None)


if __name__ == "__main__":
    unittest.main()
