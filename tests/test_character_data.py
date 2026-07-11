import importlib.util
import unittest
from pathlib import Path

from pogo_lm.model import ModelConfig, parameter_count


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("space_pirate_prepare", ROOT / "prepare.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SpacePirateTests(unittest.TestCase):
    def test_model_size_and_character_corpus(self) -> None:
        config = ModelConfig(
            vocab_size=2304,
            context_length=128,
            d_model=160,
            n_heads=4,
            n_layers=4,
            d_ff=640,
        )
        records = MODULE.pirate_dialogues(2_400)
        self.assertEqual(parameter_count(config), 1_995_200)
        self.assertEqual(len(records), len(set(records)))
        self.assertGreater(sum(record.count("<|user|>") == 2 for record in records), len(records) // 30)
