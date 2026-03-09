import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from qwen_inference import Qwen3VLBenchmarkInference

LABELS = list("ABCDEFGHI")


def get_paths(row: dict, bench_root: Path):
    d = bench_root / row["sample_dir"]
    context = d / "source.png"
    opts = [d / f"{i}.png" for i in range(9)]
    correct = int(row["correct_index"])

    return context, opts, correct


def make_prompt(cot: bool = False) -> str:

    base_query = (
        "Image 1 shows the scene under one illumination. "
        "Each option shows the same scene under a different illumination, but the patch color is modified. "
        "Choose the option where the patch corresponds to the same physical material under the new illumination. "
    )

    if cot:
        return f"{base_query} First analyze the illumination change and compare options step-by-step. Finally, state the correct option letter (A-I)."
    else:
        return  f"{base_query} Answer with only one letter (A-I). Do not explain."


def main():
    bench_root = Path("benchmarks/bench_v4")
    benchmark_csv = bench_root / "benchmark.csv"
    out_csv = bench_root / "qwen_answers.csv"

    device_map = "cuda:1"

    max_rows = None
    save_every = 50

    temperature = 0.0
    top_p = 1.0
    max_new_tokens = 4

    df = pd.read_csv(benchmark_csv)
    if max_rows is not None:
        df = df.iloc[:max_rows].copy()

    infer = Qwen3VLBenchmarkInference(device_map=device_map)

    question = make_prompt()

    out_rows = []
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for _, r in tqdm(df.iterrows(), total=len(df)):
        row = r.to_dict()

        context_path, opt_paths, correct_index = get_paths(row, bench_root)

        result = infer.infer_benchmark(
            context_image=str(context_path),
            choice_images=[str(p) for p in opt_paths],
            question_text=question,
            choice_labels=LABELS,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,   
            return_raw=True
        )

        pred_label = result["predicted_label"]
        pred_pos = LABELS.index(pred_label) if pred_label in LABELS else None

        is_correct = int(pred_pos == correct_index) if pred_pos is not None else 0

        out_rows.append({
            "scene_id": row.get("scene_id", None),
            "sample_dir": row.get("sample_dir", None),
            "correct_index": correct_index,
            "predicted_label": pred_label,
            "predicted_pos": pred_pos,
            "is_correct": int(is_correct),
            "raw_output": result["raw_output"],
        })

        if save_every and (len(out_rows) % save_every == 0):
            pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print("Saved:", out_csv)

if __name__ == "__main__":
    main()
