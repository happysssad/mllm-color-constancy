import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from qwen_inference import Qwen3VLBenchmarkInference

LABELS = list("ABCDEFGHI")


def parse_xyz(x):
    return np.array(json.loads(x), dtype=np.float32)


def constancy_index(S, G, R, eps=1e-6):
    a = np.linalg.norm(S - G)
    if a < eps:
        return float("nan")
    b = np.linalg.norm(R - G)

    return float(1.0 - b / a)


def brunswik_ratio(S, G, R, eps=1e-6):
    v = (G - S)
    denom = float(np.dot(v, v))
    if denom < eps:
        return float("nan")

    return float(np.dot((R - S), v) / denom)


def get_paths(row: dict, bench_root: Path):
    d = bench_root / row["sample_dir"]
    context = d / "source.png"
    opts = [d / f"{i}.png" for i in range(9)]
    correct = int(row["correct_index"])

    return context, opts, correct


def make_prompt() -> str:
    return (
    "Image 1 shows the scene under one illumination. "
    "Each option shows the same scene under a different illumination, but the patch color is modified. "
    "Choose the option where the patch corresponds to the same physical material under the new illumination. "
    "Answer with only one letter (A-I). Do not explain."
    )


def main():
    bench_root = Path("benchmarks/bench_v1")
    benchmark_csv = bench_root / "benchmark.csv"
    out_csv = bench_root / "qwen_answers.csv"


    device_map = "cuda:1"
    seed = 0

    max_rows = None
    save_every = 50

    temperature = 0.0
    top_p = 1.0
    max_new_tokens = 4

    df = pd.read_csv(benchmark_csv)
    if max_rows is not None:
        df = df.iloc[:max_rows].copy()

    rng = np.random.default_rng(seed)
    infer = Qwen3VLBenchmarkInference(device_map=device_map)

    question = make_prompt()

    out_rows = []
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for _, r in tqdm(df.iterrows(), total=len(df)):
        row = r.to_dict()

        context_path, opt_paths, correct_index = get_paths(row, bench_root)

        perm = rng.permutation(9)
        opt_paths_shuf = [opt_paths[i] for i in perm]
        correct_pos = int(np.where(perm == correct_index)[0][0])

        result = infer.infer_benchmark(
            context_image=str(context_path),
            choice_images=[str(p) for p in opt_paths_shuf],
            question_text=question,
            choice_labels=LABELS,
            return_raw=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )

        pred_label = result["predicted_label"]
        pred_pos = LABELS.index(pred_label) if pred_label in LABELS else None

        src_xyz = parse_xyz(row["src_xyz"])
        gt_xyz  = parse_xyz(row["gt_xyz"])

        pred_old_index = None
        pred_ci = None
        pred_br = None

        if pred_pos is not None:
            pred_old_index = int(perm[pred_pos])
            pred_xyz = parse_xyz(row[f"opt{pred_old_index}_xyz"])

            pred_ci = constancy_index(src_xyz, gt_xyz, pred_xyz)
            pred_br = brunswik_ratio(src_xyz, gt_xyz, pred_xyz)

        is_correct = int(pred_pos == correct_pos) if pred_pos is not None else 0

        out_rows.append({
            "scene_id": row.get("scene_id", None),
            "sample_dir": row.get("sample_dir", None),

            "correct_index_original": int(correct_index),
            "perm_newpos_to_oldpos": json.dumps(perm.tolist()),
            "correct_pos_shuffled": int(correct_pos),

            "predicted_label": pred_label,
            "predicted_pos": pred_pos,
            "is_correct": int(is_correct),

            "raw_output": result["raw_output"],
            "pred_old_index": pred_old_index,
            "pred_CI": pred_ci,
            "pred_BR": pred_br,
        })

        if save_every and (len(out_rows) % save_every == 0):
            pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print("Saved:", out_csv)

    acc = float(np.mean([x["is_correct"] for x in out_rows])) if out_rows else 0.0
    print(f"Accuracy: {acc:.4f} ({sum(x['is_correct'] for x in out_rows)}/{len(out_rows)})")

    cis = [x["pred_CI"] for x in out_rows if x["pred_CI"] is not None and not np.isnan(x["pred_CI"])]
    brs = [x["pred_BR"] for x in out_rows if x["pred_BR"] is not None and not np.isnan(x["pred_BR"])]

    print("Mean CI:", float(np.mean(cis)) if cis else None)
    print("Mean BR:", float(np.mean(brs)) if brs else None)

    summary = {
    "n": len(out_rows),
    "n_correct": int(sum(x["is_correct"] for x in out_rows)),
    "accuracy": float(acc),
    "mean_CI": float(np.mean(cis)) if cis else None,
    "mean_BR": float(np.mean(brs)) if brs else None,
    }

    summary_path = out_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved summary:", summary_path)

if __name__ == "__main__":
    main()
