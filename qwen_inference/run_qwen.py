import json
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from qwen_inference import Qwen3VLBenchmarkInference

def get_paths(row: dict, bench_root: Path, num_options: int):
    d = bench_root / row["sample_dir"]
    context = d / "source.png"
    opts = [d / f"{i}.png" for i in range(num_options)]
    correct = int(row["correct_index"])

    return context, opts, correct


def make_prompt(cot: bool, num_options: int) -> tuple[str, str]:
    labels = [chr(65 + i) for i in range(num_options)]
    letters_str = "(" + ", ".join(labels) + ")"

    top_text = (
        "Task: Identify the correct colored patch under a change in illumination.\n\n"
        "Look at the reference image. Focus on the painted patch (the colored rectangle) in the scene.\n"
        f"Then you will be shown {num_options} test images of the same scene under different lighting.\n"
        f"In every test image, the scene is the same and it contains the patch, but the patch color is different in each option.\n"
        "Select the option which contains the patch that corresponds to the same physical material as in the reference image, but under the new lighting."
    )

    if cot:
        bottom_text = f"Describe the patch in each of the {num_options} options. Finally, state the correct option letter {letters_str}."
    else:
        bottom_text = f"Answer with only one letter {letters_str}. Do not explain."

    return top_text, bottom_text

def get_next_run_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    existing_runs = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]
    run_numbers = [int(d.name.split("_")[1]) for d in existing_runs if d.name.split("_")[1].isdigit()]
    next_num = max(run_numbers) + 1 if run_numbers else 1

    return base_dir / f"run_{next_num:03d}"

def parse_args():
    parser = argparse.ArgumentParser(description="Run Qwen inference on benchmark")
    
    parser.add_argument("--bench_root", type=str, required=True, 
                        help="Path to benchmark directory (e.g., benchmarks/bench_v6)")
    parser.add_argument("--runs_dir", type=str, default="qwen_runs", 
                        help="Base directory to save all runs")

    parser.add_argument("--num_options", type=int, choices=[2, 4, 9], default=4, 
                        help="Number of answer options (4 for sanity check, 9 for standard)")
    parser.add_argument("--cot", action="store_true", 
                        help="Enable Chain-of-Thought (ask model to describe images first)")

    parser.add_argument("--device", type=str, default="cuda:0", help="GPU device to use")
    parser.add_argument("--temp", type=float, default=0.0, help="Temperature for generation")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p for generation")
    parser.add_argument("--max_rows", type=int, default=None, 
                        help="Max rows to process (useful for quick testing)")
    
    return parser.parse_args()

def main():
    args = parse_args()

    bench_root = Path(args.bench_root)
    benchmark_csv = bench_root / "benchmark.csv"

    if not benchmark_csv.exists():
        raise FileNotFoundError(f"Cannot find benchmark.csv at {benchmark_csv}")

    runs_base_dir = Path("qwen_runs")
    current_run_dir = get_next_run_dir(runs_base_dir)
    current_run_dir.mkdir(parents=True, exist_ok=True)

    out_csv = current_run_dir / "qwen_answers.csv"
    config_json = current_run_dir / "experiment_config.json"

    LABELS = [chr(65 + i) for i in range(args.num_options)]

    max_new_tokens = 1024 if args.cot else 4

    top_instruction, bottom_instruction = make_prompt(cot=args.cot, num_options=args.num_options)

    config = {
        "benchmark_source": str(bench_root),
        "device_map": args.device,
        "max_rows": args.max_rows,
        "use_cot": args.cot,
        "num_options": args.num_options,
        "temperature": args.temp,
        "top_p": args.top_p,
        "max_new_tokens": max_new_tokens,
        "top_instruction": top_instruction,
        "bottom_instruction": bottom_instruction,
        "labels_used": LABELS
    }

    with open(config_json, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    
    print(f"Starting inference...")
    print(f"Benchmark: {bench_root}")
    print(f"Saving to: {current_run_dir}")
    print(f"CoT Enabled: {args.cot}")
    print(f"Options: {args.num_options} ({LABELS[0]}-{LABELS[-1]})")

    df = pd.read_csv(benchmark_csv)
    if args.max_rows is not None:
        df = df.iloc[:args.max_rows].copy()

    infer = Qwen3VLBenchmarkInference(device_map=args.device)

    out_rows = []

    for _, r in tqdm(df.iterrows(), total=len(df)):
        row = r.to_dict()

        context_path, opt_paths, correct_index = get_paths(row, bench_root, args.num_options)

        result = infer.infer_benchmark(
            context_image=str(context_path),
            choice_images=[str(p) for p in opt_paths],
            question_text=top_instruction,
            footer_text=bottom_instruction,
            choice_labels=LABELS,
            max_new_tokens=max_new_tokens,
            temperature=args.temp,
            top_p=args.top_p,   
            return_raw=True
        )

        pred_label = result["predicted_label"]
        shuffled_indices = result.get("shuffled_indices")

        pred_file_index = None
        if pred_label and shuffled_indices:
            try:
                label_pos = LABELS.index(pred_label)
                pred_file_index = int(shuffled_indices[label_pos])
            except ValueError:
                pred_file_index = None

        is_correct = int(pred_file_index == correct_index) if pred_file_index is not None else 0

        out_rows.append({
            "scene_id": row.get("scene_id", None),
            "sample_dir": row.get("sample_dir", None),
            "correct_index": correct_index,

            "predicted_label": pred_label,
            "predicted_pos": pred_file_index,

            "is_correct": int(is_correct),
            "raw_output": result["raw_output"],
            "shuffled_indices": json.dumps(shuffled_indices)
        })

        if len(out_rows) % 50 == 0:
            pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print("Saved:", out_csv)

if __name__ == "__main__":
    main()
