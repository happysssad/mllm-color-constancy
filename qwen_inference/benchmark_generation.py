from pathlib import Path
import json
import itertools
import multiprocessing as mp
import numpy as np
import pandas as pd
import colour
import imageio.v2 as imageio

from reader.lib_hsi_reader import LibHSIReader
from reader.benchmark_sample import BenchmarkSampleGenerator, BenchmarkSample, ReflectanceSpec

class BenchmarkDatasetGenerator:
    """
    Generates benchmark dataset:
      - choose N scenes randomly
      - for each scene choose K illumination ordered pairs (s1 -> s2)
      - for each pair generate:
        source.png, gt.png, 0.png..8.png, meta.json
      - also writes benchmark.csv and protocol.json
    """

    def __init__(
        self,
        reader: LibHSIReader,
        out_root: str | Path,
        illuminants: tuple[str, ...],
        seed: int = 0,
    ):
        self.reader = reader
        self.sample_gen = BenchmarkSampleGenerator(reader)

        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)

        self.illuminants = tuple(illuminants)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.pairs = list(itertools.permutations(self.illuminants, 2))


    def generate(
            self,
            n_scenes: int = 200,
            pairs_per_scene: int = 20,
            phi_reflectance: ReflectanceSpec | None = None,
            subset_name: str | None = None,
            num_workers: int = 10
        ) -> None:

        names = self.reader.get_list_names()
        chosen_names = self.rng.choice(names, size=n_scenes, replace=False).tolist()

        rows: list[dict] = []

        protocol = {
            "subset": subset_name,
            "seed": self.seed,
            "n_scenes": int(n_scenes),
            "chosen_names": chosen_names,
            "pairs_per_scene": int(pairs_per_scene),
            "illuminants": list(self.illuminants)
        }
        (self.out_root / "protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        pairs_to_use = self.pairs[:pairs_per_scene]

        tasks = [(scene_id, name, pairs_to_use, phi_reflectance, n_scenes) for scene_id, name in enumerate(chosen_names)]

        if num_workers > 1:
            print(f"Запуск генерации в {num_workers} процессов...")
            with mp.Pool(processes=num_workers) as pool:
                for scene_rows in pool.imap_unordered(self._process_scene, tasks):
                    rows.extend(scene_rows)
        else:
            for task in tasks:
                rows.extend(self._process_scene(task))

        pd.DataFrame(rows).to_csv(self.out_root / "benchmark.csv", index=False)
        print("CSV сохранен. Генерация завершена")


    def _process_scene(self, args) -> list[dict]:
        scene_id, name, pairs_to_use, phi_reflectance, n_scenes = args

        local_rng = np.random.default_rng(self.seed + scene_id)
        scene_rows: list[dict] = []

        img = self.reader.get_by_name(name)

        scene_dir = self.out_root / f"{scene_id:03d}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        
        for variant_id, (illum_s1, illum_s2) in enumerate(pairs_to_use):
            sample = self.sample_gen.build_sample(img, illum_s1, illum_s2, phi_reflectance, rng=local_rng)                

            patch_xyz_source, patch_xyz_gt = self._compute_patch_xyz(
                img, illum_s1, illum_s2, phi_reflectance
            )

            variant_dir = scene_dir / f"{variant_id:02d}"
            variant_dir.mkdir(parents=True, exist_ok=True)

            source_path = variant_dir / "source.png"
            gt_path = variant_dir / "gt.png"
            opt_paths = [variant_dir / f"{i}.png" for i in range(9)]
            meta_path = variant_dir / "meta.json"

            self._save_png(source_path, sample.source_rgb8)
            self._save_png(gt_path, sample.target_rgb8)

            for p, im in zip(opt_paths, sample.candidates_rgb8):
                self._save_png(p, im)

            cand_xyz = [self._rgb8_to_xyz100(c).tolist() for c in sample.candidates_colors_rgb8]
            cand_perm = sample.meta.get("cand_perm")

            meta = {
                "scene_id": int(scene_id),
                "variant_id": int(variant_id),
                "libhsi_name": name,
                "illum_s1": illum_s1,
                "illum_s2": illum_s2,
                "correct_index": int(sample.correct_index),
                "candidates_permutation": cand_perm,

                "patch_xyz_source": patch_xyz_source.tolist(),
                "patch_xyz_gt": patch_xyz_gt.tolist(),
                "candidates_colors_rgb8": sample.candidates_colors_rgb8,
                "candidates_patch_xyz": cand_xyz,

                "paths": {
                    "source": "source.png",
                    "gt": "gt.png",
                    "options": [f"{i}.png" for i in range(9)],
                },
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            sample_dir = str(variant_dir.relative_to(self.out_root))
            row = {
                "scene_id": int(scene_id),
                "libhsi_name": name,
                "sample_dir": sample_dir,
                
                "illum_s1": illum_s1,
                "src_xyz": json.dumps(patch_xyz_source.tolist()),

                "illum_s2": illum_s2,
                "gt_xyz": json.dumps(patch_xyz_gt.tolist()),

                "correct_index": int(sample.correct_index),
                "candidates_permutation": json.dumps(cand_perm)
            }

            for i in range(9):
                row[f"opt{i}_xyz"] = json.dumps(cand_xyz[i])

            scene_rows.append(row)

        print(f"[{scene_id + 1}/{n_scenes}] done: {name}")

        return scene_rows

    def _compute_patch_xyz(self, img, illum_s1: str, illum_s2: str, phi_reflectance):
        if phi_reflectance is None:
            hsi_used = img.hsi_cube
        else:
            hsi_used = self.reader.replace_white_patch_reflectance(
                img.hsi_cube, img.white_patch_coords, phi_reflectance
            )

        xyz1 = self.reader.hsi_to_xyz(hsi_used, illum_s1)
        xyz2 = self.reader.hsi_to_xyz(hsi_used, illum_s2)

        m = img.white_patch_coords
        patch_xyz_source = xyz1[m, :].astype(np.float32).mean(axis=0)
        patch_xyz_gt = xyz2[m, :].astype(np.float32).mean(axis=0)

        return patch_xyz_source, patch_xyz_gt


    @staticmethod
    def _save_png(path: Path, rgb8: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(str(path), rgb8)

    
    @staticmethod
    def _rgb8_to_xyz100(rgb8: tuple[int, int, int]) -> np.ndarray:
        rgb = np.array(rgb8, dtype=np.float32) / 255.0
        XYZ = colour.sRGB_to_XYZ(rgb) * 100.0

        return XYZ.astype(np.float32)
