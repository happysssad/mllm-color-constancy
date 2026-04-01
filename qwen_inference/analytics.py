import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import colour
import matplotlib.pyplot as plt
import seaborn as sns


LABELS = list("ABCD")

OPTION_MEANINGS = {
    1: "c2",
}

ILLUM_TEMP = {
        "D75": 7506,
        "D65": 6504,
        "D50": 5002,
        "FL11": 3999,
        "A": 2856
    }


def parse_xyz(x):
    return np.array(json.loads(x), dtype=np.float32)


def parse_perm(x):
    return json.loads(x)


def xyz100_to_lab(xyz100: np.ndarray) -> np.ndarray:
    return colour.XYZ_to_Lab(xyz100 / 100.0)


def delta_e_2000_from_xyz100(xyz1: np.ndarray, xyz2: np.ndarray) -> float:
    lab1 = xyz100_to_lab(xyz1)
    lab2 = xyz100_to_lab(xyz2)

    return float(colour.difference.delta_E_CIE2000(lab1, lab2))


def constancy_index(src_xyz: np.ndarray, gt_xyz: np.ndarray, pred_xyz: np.ndarray, eps: float = 1e-8) -> float:
    d_src_gt = delta_e_2000_from_xyz100(src_xyz, gt_xyz)
    if d_src_gt < eps:
        return float("nan")

    d_pred_gt = delta_e_2000_from_xyz100(pred_xyz, gt_xyz)

    return float(1.0 - d_pred_gt / d_src_gt)


def brunswik_ratio(src_xyz: np.ndarray, gt_xyz: np.ndarray, pred_xyz: np.ndarray, eps: float = 1e-8) -> float:
    src_lab = xyz100_to_lab(src_xyz)
    gt_lab = xyz100_to_lab(gt_xyz)
    pred_lab = xyz100_to_lab(pred_xyz)

    direction = gt_lab - src_lab
    denom = float(np.dot(direction, direction))
    if denom < eps:
        return float("nan")

    return float(np.dot(pred_lab - src_lab, direction) / denom)


def save_histogram(values, title, xlabel, out_path, bins=30, color='skyblue', remove_outliers=True):
    values = np.asarray(values, dtype=np.float32)
    values = values[~np.isnan(values)]
    
    if len(values) == 0:
        return

    original_count = len(values)

    if remove_outliers:
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        filtered_values = values[(values >= lower_bound) & (values <= upper_bound)]
        new_count = len(filtered_values)
        
        outliers_count = original_count - new_count
        outliers_percent = (outliers_count / original_count) * 100
        
        print(f"\n--- Статистика для: {xlabel} ---")
        print(f"Всего валидных значений (без NaN): {original_count}")
        print(f"Удалено выбросов: {outliers_count} ({outliers_percent:.1f}%)")
        print(f"Границы отсечения (IQR): от {lower_bound:.2f} до {upper_bound:.2f}")
        print(f"Осталось значений для графика: {new_count}")
        print(f"---\n")
        
        values = filtered_values
        
        if len(values) == 0:
            print(f"Предупреждение: после удаления выбросов нет данных для {title}")
            return

    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))

    sns.histplot(values, bins=bins, color=color, edgecolor="black", alpha=0.6)
    
    mean_val = np.mean(values)
    median_val = np.median(values)

    plt.axvline(median_val, color='green', linestyle='-', linewidth=2, label=f'Медиана: {median_val:.2f}')
    plt.axvline(mean_val, color='purple', linestyle='--', linewidth=2, label=f'Среднее: {mean_val:.2f}')

    plt.axvline(1.0, color='red', linestyle='-', linewidth=2.5, label='Идеал (1.0)')

    plt.title(title, fontsize=22, pad=15)
    plt.xlabel(xlabel, fontsize=20)
    plt.ylabel("Количество примеров", fontsize=20)
    plt.legend(fontsize=18)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_bar(labels, counts, title, xlabel, ylabel, out_path, color_or_palette=None):
    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))
    
    if isinstance(color_or_palette, list):
        sns.barplot(x=labels, y=counts, hue=labels, palette=color_or_palette, edgecolor="black", alpha=0.8, legend=False)
    else:
        sns.barplot(x=labels, y=counts, color=color_or_palette, edgecolor="black", alpha=0.8)
    
    plt.title(title, fontsize=20, pad=15)
    plt.xlabel(xlabel, fontsize=16)
    plt.ylabel(ylabel, fontsize=16)
    
    plt.xticks(fontsize=14, rotation=0)
    plt.yticks(fontsize=12)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Qwen results")
    parser.add_argument("--run_dir", type=str, default="qwen_runs/run_013", help="Path to run dir")
    parser.add_argument("--bench_root", type=str, default="benchmarks/bench_v11", help="Path to benchmark dir")
    return parser.parse_args()


def main():
    args = parse_args()
    
    bench_root = Path(args.bench_root)
    answ_root = Path(args.run_dir)
    
    benchmark_csv = bench_root / "benchmark.csv"
    answers_csv = answ_root / "qwen_answers.csv"

    out_dir = answ_root / "analytics"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_sample_csv = out_dir / "per_sample_metrics.csv"
    summary_json = out_dir / "summary.json"

    ci_hist_png = out_dir / "hist_ci.png"
    ci_hist2_png = out_dir / "hist_ci2.png"
    br_hist_png = out_dir / "hist_br.png"
    br_hist2_png = out_dir / "hist_br2.png"
    letter_hist_png = out_dir / "hist_answers_letters.png"
    option_hist_png = out_dir / "hist_answers_option_types.png"

    print(f"Загрузка CSV-файлов:\nБенчмарк: {benchmark_csv}\nОтветы: {answers_csv}")
    df_bench = pd.read_csv(benchmark_csv)
    df_answers = pd.read_csv(answers_csv)

    print("Объединение таблиц...")
    df = pd.merge(
        df_answers,
        df_bench,
        on=["scene_id", "sample_dir"],
        how="inner",
        suffixes=("_ans", "_bench")
    )

    rows = []

    print("Вычисление метрик по каждому примеру...")
    for _, row in df.iterrows():
        src_xyz = parse_xyz(row["src_xyz"])

        correct_index = int(row["correct_index_bench"]) if "correct_index_bench" in row else int(row["correct_index"])
        gt_xyz = parse_xyz(row[f"gt_xyz"])

        predicted_pos = row["predicted_pos"]
        predicted_label = row["predicted_label"] if pd.notna(row["predicted_label"]) else None

        pred_ci = np.nan
        pred_br = np.nan
        predicted_option_meaning = None

        candidates_permutation = parse_perm(row["candidates_permutation"])

        if pd.notna(predicted_pos):
            predicted_pos = int(predicted_pos)
            pred_xyz = parse_xyz(row[f"opt{predicted_pos}_xyz"])

            pred_ci = constancy_index(src_xyz, gt_xyz, pred_xyz)
            pred_br = brunswik_ratio(src_xyz, gt_xyz, pred_xyz)

            original_option_index = int(candidates_permutation[predicted_pos])
            
            all_meanings = json.loads(row["option_meanings_bench"]) if "option_meanings_bench" in row else json.loads(row["option_meanings"])
            predicted_option_meaning = all_meanings[predicted_pos]

            if predicted_option_meaning.startswith("correct"):
                predicted_category = "Correct"
            elif predicted_option_meaning.startswith("source"):
                predicted_category = "Source"
            elif predicted_option_meaning.startswith("distractor"):
                predicted_category = "Distractor"
            else:
                predicted_category = "Unknown"

        rows.append({
            "scene_id": row["scene_id"],
            "sample_dir": row["sample_dir"],
            "illum_s1": row["illum_s1"],
            "illum_s2": row["illum_s2"],
            "correct_index": int(row["correct_index_bench"]) if "correct_index_bench" in row else int(row["correct_index"]),
            "predicted_label": predicted_label,
            "predicted_pos": int(predicted_pos) if pd.notna(predicted_pos) else None,
            "predicted_option_meaning": predicted_option_meaning,
            "predicted_category": predicted_category,
            "is_correct": int(row["is_correct"]),
            "CI": pred_ci,
            "BR": pred_br,
        })

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(per_sample_csv, index=False)
    print("Сохранены метрики по каждому примеру:", per_sample_csv)

    accuracy = float(df_metrics["is_correct"].mean()) if len(df_metrics) > 0 else 0.0

    ci_values = df_metrics["CI"].to_numpy(dtype=np.float32)
    br_values = df_metrics["BR"].to_numpy(dtype=np.float32)

    ci_mean = float(np.nanmean(ci_values)) if np.any(~np.isnan(ci_values)) else None
    ci_median = float(np.nanmedian(ci_values)) if np.any(~np.isnan(ci_values)) else None

    br_mean = float(np.nanmean(br_values)) if np.any(~np.isnan(br_values)) else None
    br_median = float(np.nanmedian(br_values)) if np.any(~np.isnan(br_values)) else None

    print(f"Accuracy: {accuracy:.4f}")
    print(f"CI mean: {ci_mean}")
    print(f"CI median: {ci_median}")
    print(f"BR mean: {br_mean}")
    print(f"BR median: {br_median}")

    save_histogram(
        values=ci_values,
        title="Распределение индекса цветовой константности (CI)",
        xlabel="Constancy Index",
        out_path=ci_hist_png,
        bins=30,
        color='pink',
        remove_outliers=False
    )

    save_histogram(
        values=ci_values,
        title="Распределение индекса цветовой константности (CI)",
        xlabel="Constancy Index",
        out_path=ci_hist2_png,
        bins=30,
        color='pink',
    )

    

    save_histogram(
        values=br_values,
        title="Распределение коэффициента Брунсвика (BR)",
        xlabel="Brunswik Ratio",
        out_path=br_hist_png,
        bins=30,
        color='dodgerblue',
        remove_outliers=False
    )

    save_histogram(
        values=br_values,
        title="Распределение коэффициента Брунсвика (BR)",
        xlabel="Brunswik Ratio",
        out_path=br_hist2_png,
        bins=30,
        color='dodgerblue'
    )

    print("Сохранены гистограммы CI и BR")

    # Статистика ответов по буквам
    possible_labels = ["A", "B", "C", "D"]
    actual_labels = df_metrics["predicted_label"].dropna().unique().tolist()
    all_labels = sorted(list(set(possible_labels + actual_labels)))

    letter_counts = []
    for label in all_labels:
        count = int((df_metrics["predicted_label"] == label).sum())
        letter_counts.append(count)

    save_bar(
        labels=all_labels,
        counts=letter_counts,
        title="Распределение ответов модели по буквам",
        xlabel="Выбранная буква",
        ylabel="Количество",
        out_path=letter_hist_png,
        # bar_color="#40bd97"
    )

    letter_stats = {label: count for label, count in zip(all_labels, letter_counts)}


    unique_meanings = df_metrics["predicted_option_meaning"].dropna().unique().tolist()
    unique_meanings.sort() # Сортируем по алфавиту для красоты

    option_type_counts = []
    for opt_name in unique_meanings:
        count = int((df_metrics["predicted_option_meaning"] == opt_name).sum())
        option_type_counts.append(count)

    save_bar(
        labels=unique_meanings,
        counts=option_type_counts,
        title="Распределение ответов модели по типам вариантов",
        xlabel="Тип варианта",
        ylabel="Количество",
        out_path=option_hist_png,
        # bar_color="purple"
    )

    option_type_stats = {name: count for name, count in zip(unique_meanings, option_type_counts)}

    broad_categories = ["Correct", "Source", "Distractor"]
    russian_labels = ["Верный", "Исходный", "Другое освещение"]
    broad_counts = []
    category_colors = ["#4daf4a", "#ffc425", "#e41a1c"]
    
    for cat in broad_categories:
        count = int((df_metrics["predicted_category"] == cat).sum())
        broad_counts.append(count)

    category_hist_png = out_dir / "hist_answers_categories.png"
    save_bar(
        labels=russian_labels,
        counts=broad_counts,
        title="Выбор модели по основным категориям",
        xlabel="Категория",
        ylabel="Количество ответов",
        out_path=category_hist_png,
        color_or_palette=category_colors
    )

    category_stats = {name: count for name, count in zip(broad_categories, broad_counts)}

    df_metrics["temp_s1"] = df_metrics["illum_s1"].map(ILLUM_TEMP)
    df_metrics["temp_s2"] = df_metrics["illum_s2"].map(ILLUM_TEMP)
    df_metrics["delta_T"] = df_metrics["temp_s1"] - df_metrics["temp_s2"]

    bins = [-10000, -2600, -1600, 0, 1600, 2600, 10000]

    bin_labels = [
        "Сильно холоднее\n(3-4 шага)",
        "Умеренно холоднее\n(2 шага)", 
        "Слегка холоднее\n(1 шаг)", 
        "Слегка теплее\n(1 шаг)",    
        "Умеренно теплее\n(2 шага)", 
        "Сильно теплее\n(3-4 шага)",      
    ]

    df_metrics["temp_step_category"] = pd.cut(df_metrics["delta_T"], bins=bins, labels=bin_labels)

    temp_step_accuracy = df_metrics.groupby("temp_step_category", observed=False)["is_correct"].mean().reset_index()
    temp_step_accuracy["is_correct"] = temp_step_accuracy["is_correct"].fillna(0)

    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")

    custom_palette = ["#2166ac", "#67a9cf", "#d1e5f0", "#fddbc7", "#ef8a62", "#b2182b"]

    sns.barplot(
        x="temp_step_category", 
        y=temp_step_accuracy["is_correct"] * 100, 
        data=temp_step_accuracy,
        hue="temp_step_category",
        palette=custom_palette, 
        edgecolor="black",
        legend=False
    )

    plt.title("Зависимость точности от изменения цветовой температуры ($\Delta T$)", fontsize=18, pad=15)
    plt.xlabel("Направление и сила сдвига ($\Delta T$)", fontsize=14)
    plt.ylabel("Точность (Accuracy, %)", fontsize=14)
    plt.ylim(0, 100)

    num_options = len(possible_labels) if 'possible_labels' in locals() else 4
    random_baseline = (1.0 / num_options) * 100
    plt.axhline(random_baseline, color='red', linestyle='--', linewidth=2, label=f'Случайное угадывание ({random_baseline}%)')
    plt.legend(fontsize=12)
    
    temp_hist_png = out_dir / "hist_accuracy_temp.png"
    plt.tight_layout()
    plt.savefig(temp_hist_png, dpi=300)
    plt.close()

    temp_stats_dict = {str(row["temp_step_category"]).replace('\n', ' '): float(row["is_correct"]) for _, row in temp_step_accuracy.iterrows()}
    
    summary = {
        "n_samples": int(len(df_metrics)),
        "accuracy": accuracy,
        "CI_mean": ci_mean,
        "CI_median": ci_median,
        "BR_mean": br_mean,
        "BR_median": br_median,
        "answer_letter_counts": letter_stats,
        "answer_option_type_counts": option_type_stats,
        "answer_category_counts": category_stats,
        "accuracy_by_temp_steps": temp_stats_dict,
        "files": {
            "per_sample_metrics_csv": str(per_sample_csv),
            "ci_histogram_png": str(ci_hist_png),
            "ci2_histogram_png": str(ci_hist2_png),
            "br_histogram_png": str(br_hist_png),
            "br2_histogram_png": str(br_hist2_png),
            "answer_letters_histogram_png": str(letter_hist_png),
            "answer_option_types_histogram_png": str(option_hist_png),
            "answer_categories_histogram_png": str(category_hist_png),
            "accuracy_vs_temp_steps_png": str(temp_hist_png)
        }
    }

    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("Сохранена сводка:", summary_json)

if __name__ == "__main__":
    main()