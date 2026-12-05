"""Loader for measured tables (data/<table>/, format in DATA_SPEC.md).

The environment and the baselines read measurements only through this module.

Held-out test shapes (scripts/common/shapes.py, TEST_SHAPES) are skipped unless allow_test=True, so nothing
tuned during development can see them by accident.
"""

import csv
import json
import math
from array import array
from pathlib import Path
from typing import NamedTuple

from scripts.common.design_space import SPLITK_VALUES, VALUES, all_variants
from scripts.common.shapes import TEST_SHAPES, Shape

ROOT = Path(__file__).resolve().parents[2]


class Config(NamedTuple):
    """One row's configuration, in the CSV's column order."""
    BM: int
    BN: int
    BK: int
    TM: int
    TN: int
    VEC: int
    STAGES: int
    SPLITK: int
    PAD: int

    def __str__(self):
        return (f"{self.BM}x{self.BN}x{self.BK} {self.TM}x{self.TN} "
                f"v{self.VEC} p{self.PAD} st{self.STAGES} s{self.SPLITK}")


# Allowed values of each Config field, in field order
PARAM_VALUES = {name: (SPLITK_VALUES if name == "SPLITK" else VALUES[name]) for name in Config._fields}

TIMING = ("ms_median", "ms_mean", "ms_std", "gflops")
# Not a state counter: kept in the CSV for checking the measurements only
CHECK_ONLY = ("ncu_duration_us",)


def flops(shape):
    return 2 * shape.M * shape.N * shape.K


def min_bytes(shape):
    """Bytes moved if A, B and C each cross memory exactly once (fp32)."""
    return 4 * (shape.M * shape.K + shape.K * shape.N + shape.M * shape.N)


# Raw counts that grow with the shape, divided so shapes are comparable (TUNING_SPEC.md, "Counters in the state")
NORMALIZE = {
    "ncu_smem_bank_conflicts": flops, # conflicts per FLOP
    "ncu_l1_to_l2_sectors": lambda s: min_bytes(s) / 32, # traffic / minimum traffic
}


class Measurement:
    """One row: timing (ms_median is what gflops and the reward use) and state counters.
    counters holds every ncu_* column except ncu_duration_us, with the NORMALIZE ones divided."""
    __slots__ = ("ms_median", "ms_mean", "ms_std", "gflops", "counters")

    def __init__(self, ms_median, ms_mean, ms_std, gflops, counters):
        self.ms_median, self.ms_mean, self.ms_std, self.gflops = ms_median, ms_mean, ms_std, gflops
        self.counters = counters

    def __repr__(self):
        return f"Measurement(gflops={self.gflops:.1f}, ms_median={self.ms_median:.5g})"


class Table:
    def __init__(self, path, meta, configs, counter_names, columns, skipped):
        self.path = path
        self.meta = meta
        self.counter_names = counter_names    # state counters, in CSV order
        self.skipped_test_shapes = skipped    # test shapes on disk that were not loaded
        self._configs = configs               # sorted tuple
        self._index = {c: i for i, c in enumerate(configs)}
        self._columns = columns               # shape -> {column: array('d'), aligned with configs}
        self._best = {s: max(range(len(configs)), key=cols["gflops"].__getitem__)
                        for s, cols in columns.items()}

    def shapes(self):
        """Loaded shapes, sorted."""
        return sorted(self._columns)

    def configs(self):
        """Every config with a row (the same for every shape), sorted."""
        return self._configs

    def has(self, config):
        return config in self._index

    def lookup(self, shape, config):
        cols, i = self._columns[shape], self._index[config]
        return Measurement(*(cols[c][i] for c in TIMING),
                           {c: cols[c][i] for c in self.counter_names})

    def best(self, shape):
        """Exhaustive best config for the shape (highest gflops)."""
        return self._configs[self._best[shape]]

    def best_gflops(self, shape):
        return self._columns[shape]["gflops"][self._best[shape]]

    def gflops(self, shape):
        """Every config's gflops, in configs() order (for whole-table analysis)."""
        return self._columns[shape]["gflops"]


def expected_configs(every=1):
    """Configs a complete table must have: valid() variants (every `every`-th, for subset
    tables) at each SPLITK value."""
    return {Config(v.BM, v.BN, v.BK, v.TM, v.TN, v.VEC, v.STAGES, s, v.PAD)
            for v in all_variants()[::every] for s in SPLITK_VALUES}


def shape_of(path):
    M, N, K = (int(part[1:]) for part in path.stem.split("_"))
    return Shape(M, N, K)


def load_table(path, allow_test=False):
    """Load every shape CSV under path (relative paths are from the repo root).
    Checks each shape's rows are exactly the valid() configs and that values are finite."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    meta_file = path / "meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    expected = expected_configs(meta.get("every", 1))
    configs = tuple(sorted(expected))
    index = {c: i for i, c in enumerate(configs)}

    files = sorted(path.glob("M*_N*_K*.csv"))
    if not files:
        raise FileNotFoundError(f"no shape CSVs in {path}")
    skipped = [shape_of(f) for f in files if shape_of(f) in TEST_SHAPES and not allow_test]
    counter_names, columns = None, {}

    for f in files:
        shape = shape_of(f)
        if shape in skipped:
            continue
        with open(f, newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            names = tuple(h for h in header if h.startswith("ncu_") and h not in CHECK_ONLY)
            if counter_names is None:
                counter_names = names
            elif names != counter_names:
                raise ValueError(f"{f.name}: counter columns {names} differ from {counter_names}")
            col = {h: i for i, h in enumerate(header)}
            key = [col[k] for k in ("M", "N", "K")]
            cfg = [col[k] for k in Config._fields]
            wanted = TIMING + counter_names
            src = [col[c] for c in wanted]
            scale = [NORMALIZE[c](shape) if c in NORMALIZE else 1.0 for c in wanted]
            arrays = {c: array("d", [math.nan]) * len(configs) for c in wanted}
            dst = [arrays[c] for c in wanted]
            seen = 0
            for row in reader:
                if tuple(int(row[i]) for i in key) != shape:
                    raise ValueError(f"{f.name}: row for shape {row[key[0]]}x{row[key[1]]}x{row[key[2]]}")
                i = index.get(Config(*(int(row[j]) for j in cfg)))
                if i is None:
                    raise ValueError(f"{f.name}: row for a config valid() does not accept")
                if not math.isnan(dst[0][i]):
                    raise ValueError(f"{f.name}: duplicate row")
                try:
                    for a, j, d in zip(dst, src, scale):
                        a[i] = float(row[j]) / d
                except ValueError:
                    raise ValueError(f"{f.name} line {reader.line_num}: empty or non-numeric value") from None
                seen += 1
        if seen != len(configs):
            raise ValueError(f"{f.name}: {len(configs) - seen} of {len(configs)} rows missing (stale or partial table?)")
        if not all(math.isfinite(x) for a in dst for x in a):
            raise ValueError(f"{f.name}: empty or non-finite values")
        columns[shape] = arrays

    if not columns:
        raise ValueError(f"{path}: only held-out test shapes (pass allow_test=True)")
    return Table(path, meta, configs, counter_names, columns, skipped)


if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    t = load_table(name if "/" in name else f"data/{name}")  # "pilot" or a path, like check_table.py
    print(f"{t.path}: {len(t.shapes())} shapes x {len(t.configs())} configs, counters: {', '.join(t.counter_names)}")
    if t.skipped_test_shapes:
        print(f"skipped {len(t.skipped_test_shapes)} held-out test shapes")
    for s in t.shapes():
        print(f"  {str(s):16s} best {t.best_gflops(s):8.0f} GFLOP/s  {t.best(s)}")
