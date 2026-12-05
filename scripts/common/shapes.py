"""GEMM shapes measured for the tables (see DATA_SPEC.md, "Shapes").

Shared by the sweep and the RL environment. Standard library only.
C = A·B with A M×K and B K×N; M is the number of tokens.
"""

from typing import NamedTuple

VOCAB = 50257  # GPT-2 vocabulary size (LM head N)
TOKENS = (1, 512)  # decode, prefill


class Shape(NamedTuple):
    M: int
    N: int
    K: int

    def __str__(self):
        return f"{self.M}x{self.N}x{self.K}"


def layers(width):
    """(N, K) of each GPT-2 GEMM at a model width."""
    return {
        "qkv": (3 * width, width),
        "attn_out": (width, width),
        "mlp_up": (4 * width, width),
        "mlp_down": (width, 4 * width),
        "lm_head": (VOCAB, width),
    }


def shapes_at(widths):
    return [Shape(M, N, K) for w in widths for N, K in layers(w).values() for M in TOKENS]


# Widths on both sides of GPT-2 small's 768, so no training shape reuses a test (N, K)
TRAIN_SHAPES = shapes_at((512, 1024, 1280))  # 30
TEST_SHAPES = shapes_at((768,))  # 10, held out until evaluation

# While choosing hyperparameters (TUNING_SPEC.md, "Shapes by phase"): train on widths 512 and
# 1280, score on width 1024. Like the test width 768, the validation width lies between two
# training widths. The final runs train on all of TRAIN_SHAPES.
TUNE_TRAIN_SHAPES = shapes_at((512, 1280))  # 20
VAL_SHAPES = shapes_at((1024,))  # 10

# Three training shapes (width 1024 MLP up, decode and prefill, and MLP down)
PILOT_SHAPES = [Shape(1, 4096, 1024), Shape(512, 4096, 1024), Shape(512, 1024, 4096)]


def is_lm_head_prefill(s):
    return s.N == VOCAB and s.M > 1


# Order for the full sweep: shapes finish one at a time, so training shapes come first
# (usable early), then test shapes, then the 4 LM head prefill shapes (by far the slowest).
FULL_SHAPES = ([s for s in TRAIN_SHAPES if not is_lm_head_prefill(s)]
               + [s for s in TEST_SHAPES if not is_lm_head_prefill(s)]
               + [s for s in TRAIN_SHAPES + TEST_SHAPES if is_lm_head_prefill(s)])

assert len(TRAIN_SHAPES) == 30 and len(TEST_SHAPES) == 10
assert not {(s.N, s.K) for s in TRAIN_SHAPES} & {(s.N, s.K) for s in TEST_SHAPES}
assert set(PILOT_SHAPES) <= set(TRAIN_SHAPES)
assert not set(TUNE_TRAIN_SHAPES) & set(VAL_SHAPES)
assert set(TUNE_TRAIN_SHAPES) | set(VAL_SHAPES) == set(TRAIN_SHAPES)
assert sorted(FULL_SHAPES) == sorted(TRAIN_SHAPES + TEST_SHAPES)

if __name__ == "__main__":
    for name, group in [("train", TRAIN_SHAPES), ("test", TEST_SHAPES),
                        ("tune-train", TUNE_TRAIN_SHAPES), ("validation", VAL_SHAPES)]:
        print(f"{name} ({len(group)}): " + " ".join(map(str, group)))
    print(f"full sweep order: " + " ".join(map(str, FULL_SHAPES)))
