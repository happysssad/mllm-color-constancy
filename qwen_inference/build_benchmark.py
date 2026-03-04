import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from reader.lib_hsi_reader import LibHSIReader
from benchmark_generation import BenchmarkDatasetGenerator


def main():
    libhsi_root = Path("/alpha/lobarev_e/dataset_libhsi/LIB-HSI")
    subset = "train"
    out_root = Path("./benchmarks/bench_v1")

    illuminants = ("D65", "A", "FL11", "D50", "D75")

    seed = 0

    phi_reflectance = None

    reader = LibHSIReader(libhsi_root, subset=subset)

    gen = BenchmarkDatasetGenerator(
        reader=reader,
        out_root=out_root,
        illuminants=illuminants,
        seed=seed,
    )

    gen.generate(
        n_scenes=200,
        pairs_per_scene=20,
        phi_reflectance=phi_reflectance,
        subset_name=subset,
    )

    print("Saved to:", out_root)


if __name__ == "__main__":
    main()