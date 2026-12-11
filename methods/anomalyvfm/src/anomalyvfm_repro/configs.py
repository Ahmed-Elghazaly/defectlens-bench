"""The two Step B training configs and the test.py flags that rebuild the model each one trains.

Why: test.py builds the network from its own flags (--peft-type, --peft-rank, --num-up-layers, --image-size, --model)
before it loads the weights; it does not read them from the checkpoint. A model trained with other values must be
evaluated with the same values, or load_state_dict refuses it. GPU session 2 (B3-gpu2-v1) evaluated the paper model
(LoRA, 2 up layers) with test.py's defaults (DoRA, 1 up layer) and the load failed. Every notebook from then on takes
both command lines from here, and a test checks that train.py and test.py parse the same model flags (DECISIONS
2026-11-30 "paper model evaluation").
"""

CODE = ["--model", "radio", "--image-size", "768", "--seed", "12", "--no-evaluate", "--grad-checkpoint"]  # G3
PAPER = ["--peft-type", "lora", "--num-up-layers", "2", "--no-l1-clip"]  # K§1.2; patch 0002
CONFIGS = ("code", "paper")
# Flags both scripts accept that shape the network (patched train.py and test.py share exactly these, plus
# --mean-kernel-size and --out-path, which do not; tests/test_patches.py checks the list).
MODEL_FLAGS = ("--model", "--image-size", "--peft-type", "--peft-rank", "--num-up-layers")


def train_flags(name: str) -> list[str]:
    """train.py flags of a config, without steps, data and outputs."""
    if name not in CONFIGS:
        raise ValueError(f"unknown config {name!r}; expected one of {CONFIGS}")
    return [*CODE, *(PAPER if name == "paper" else [])]


def eval_flags(name: str) -> list[str]:
    """test.py flags that rebuild the network `name` trains: each model flag of train_flags(name), with its value."""
    argv, out = train_flags(name), []
    for i, flag in enumerate(argv):
        if flag in MODEL_FLAGS:
            out += [flag, argv[i + 1]]
    return out
