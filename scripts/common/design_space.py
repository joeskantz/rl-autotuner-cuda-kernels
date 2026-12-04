"""Design space of the tiled SGEMM kernel: parameter values and valid().

Shared by the variant generator and the RL environment (see DATA_SPEC.md).
Standard library only.
"""

from itertools import product
from typing import NamedTuple

# Compiled (template) parameters, in the kernel's template order
VALUES = {
    "BM": (16, 32, 64, 128),
    "BN": (32, 64, 128),
    "BK": (8, 16, 32),
    "TM": (1, 2, 4, 8),
    "TN": (1, 2, 4, 8),
    "VEC": (0, 1),
    "PAD": (0, 1),
    "STAGES": (1, 2, 3),
}

# Runtime parameter: every variant runs at every SPLITK value
SPLITK_VALUES = (1, 2, 4, 8)

# Per-block limits (RTX 5070 Ti, sm_120)
MIN_THREADS = 32           # one warp
MAX_THREADS = 1024
MAX_SMEM_BYTES = 101_376   # 99 KB, with the opt-in


class Variant(NamedTuple):
    """One compiled kernel (every parameter except SPLITK)."""
    BM: int
    BN: int
    BK: int
    TM: int
    TN: int
    VEC: int
    PAD: int
    STAGES: int


def threads(v):
    return (v.BM // v.TM) * (v.BN // v.TN)


def smem_bytes(v):
    """Same formula as sgemm_smem_bytes() in kernels/sgemm.cuh."""
    p = 4 if v.PAD else 0
    return 4 * v.STAGES * (v.BM * (v.BK + p) + v.BK * (v.BN + p))


def valid(v):
    """Whether this variant is compiled. Depends only on the config, not the shape.
    Accepts anything with the Variant fields (extra fields like SPLITK are ignored)."""
    return (
        v.BM % v.TM == 0
        and v.BN % v.TN == 0
        and MIN_THREADS <= threads(v) <= MAX_THREADS
        and smem_bytes(v) <= MAX_SMEM_BYTES
    )


def all_variants():
    """Every valid variant, in a fixed order."""
    candidates = (Variant(*vals) for vals in product(*VALUES.values()))
    return [v for v in candidates if valid(v)]


if __name__ == "__main__":
    vs = all_variants()
    print(f"{len(vs)} variants, {len(vs) * len(SPLITK_VALUES)} rows per shape")
