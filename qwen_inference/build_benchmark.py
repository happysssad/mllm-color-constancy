import sys
import os
import argparse
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reader.lib_hsi_reader import LibHSIReader
from benchmark_generation import BenchmarkDatasetGenerator


def get_next_bench_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    
    existing_benches = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("bench_v")]
    
    run_numbers = []
    for d in existing_benches:
        num_str = d.name.replace("bench_v", "")
        if num_str.isdigit():
            run_numbers.append(int(num_str))
            
    next_num = max(run_numbers) + 1 if run_numbers else 1

    return base_dir / f"bench_v{next_num}"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate benchmark dataset")

    parser.add_argument("--libhsi_root", type=str, default="/alpha/lobarev_e/dataset_libhsi/LIB-HSI")
    parser.add_argument("--benchmarks_root", type=str, default="./benchmarks", help="Base directory for benchmarks")
    parser.add_argument("--subset", type=str, default="train")
    
    parser.add_argument("--mode", type=str, choices=["nine", "four_interp", "four_random", "two_random", "four_other_lights"], default="four_interp",
                        help="Mode of options generation")
    parser.add_argument("--patch_color", type=str, 
                        choices=["white", "munsell_random"], 
                        default="white",
                        help="What color to paint the patch before changing illumination")
    parser.add_argument("--n_scenes", type=int, default=100, help="Number of scenes to generate")
    parser.add_argument("--pairs_per_scene", type=int, default=20, help="Illumination pairs per scene")

    parser.add_argument("--workers", type=int, default=10, help="Number of parallel processes")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    
    return parser.parse_args()

def main():
    args = parse_args()

    illuminants = ("D65", "A", "FL11", "D50", "D75")

    phi_reflectance = None

    base_bench_dir = Path(args.benchmarks_root)
    out_root = get_next_bench_dir(base_bench_dir)

    print(f"Starting generation...")
    print(f"Output dir: {out_root}")
    print(f"Mode: {args.mode}")
    print(f"Scenes: {args.n_scenes}, Workers: {args.workers}")

    reader = LibHSIReader(Path(args.libhsi_root), subset=args.subset)

    gen = BenchmarkDatasetGenerator(
        reader=reader,
        out_root=out_root,
        illuminants=illuminants,
        mode=args.mode,
        patch_color=args.patch_color,
        seed=args.seed,
    )

    gen.generate(
        n_scenes=args.n_scenes,
        pairs_per_scene=args.pairs_per_scene,
        phi_reflectance=phi_reflectance,
        subset_name=args.subset,
        num_workers=args.workers
    )

    print("Saved to:", out_root)


if __name__ == "__main__":
    main()