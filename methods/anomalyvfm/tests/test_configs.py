"""Step B configs: the training flags and the evaluation flags derived from them (tests/test_patches.py checks
them against the real train.py and test.py parsers)."""

import pytest

from anomalyvfm_repro import configs


def test_paper_eval_flags_are_the_model_flags_of_its_training_flags():
    assert configs.eval_flags("paper") == ["--model", "radio", "--image-size", "768", "--peft-type", "lora",
                                           "--num-up-layers", "2"]
    assert configs.eval_flags("code") == ["--model", "radio", "--image-size", "768"]  # test.py's defaults otherwise


def test_train_flags_and_unknown_config():
    assert configs.train_flags("code") == configs.CODE
    assert configs.train_flags("paper")[-5:] == configs.PAPER and "--no-l1-clip" not in configs.eval_flags("paper")
    with pytest.raises(ValueError, match="unknown config"):
        configs.train_flags("papr")
