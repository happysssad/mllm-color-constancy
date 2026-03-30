from dataclasses import dataclass
from typing import Any, Callable, Union, Tuple, List, Optional

import numpy as np

ReflectanceSpec = Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]


@dataclass
class BenchmarkSample:
    source_rgb8: np.ndarray
    target_rgb8: np.ndarray
    correct_index: int
    candidates_rgb8: list[np.ndarray]
    candidates_colors_rgb8: list[tuple[int, int, int]]
    meta: dict[str, Any]

 
class BenchmarkSampleGenerator:
    """
    Generates:
      - source image under illum_s1
      - target image under illum_s2
      - 9 candidate images - target with recolored patch
    """

    def __init__(
        self,
        reader,
        gray_rgb8: Tuple[int, int, int] = (128, 128, 128),
        mode: str = "nine",
        all_illuminants: Tuple[str, ...] = ("D65", "A", "FL11", "D50", "D75")
    ):
        self.reader = reader
        self.gray = np.array(gray_rgb8, dtype=np.float32)
        self.interp_k = (1.0 / 3.0, 2.0 / 3.0)

        self.all_illuminants = all_illuminants

        valid_modes = ["nine", "four_interp", "four_random", "two_random", "four_other_lights"]
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode: {mode}. Valid modes are: {valid_modes}")
        
        self.mode = mode


    def build_sample(self, img, illum_s1: str, illum_s2: str, phi_reflectance: Optional[ReflectanceSpec], 
                    rng: Optional[np.random.Generator] = None) -> BenchmarkSample:
        
        mask_white = img.white_patch_coords
        mask_cc = img.color_checker_coords
        mask_combined = np.logical_or(mask_white, mask_cc)

        if phi_reflectance is None:
            hsi_new_reflectance = img.hsi_cube
        else:
            hsi_new_reflectance = self.reader.replace_white_patch_reflectance(
                img.hsi_cube,
                mask_white,
                phi_reflectance
            )

        source_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s1)
        target_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s2)

        c1 = self._mean_rgb_on_mask(source_rgb8, mask_white)
        c2 = self._mean_rgb_on_mask(target_rgb8, mask_white)

        c1_int = self._to_rgb8(c1)
        c2_int = self._to_rgb8(c2)

        source_rgb8_paint = self._paint_patch(source_rgb8, mask_combined, c1_int)
        target_rgb8_paint = self._paint_patch(target_rgb8, mask_combined, c2_int)

        if rng is None:
            rng = np.random.default_rng()

        if self.mode == "nine":
            colors, correct_index = self._make_nine_colors(c1, c2)
        elif self.mode == "four_interp":
            colors, correct_index = self._make_four_colors(c1, c2)
        elif self.mode == "four_random":
            colors, correct_index = self._make_four_diff_colors(c2, rng)
        elif self.mode == "two_random":
            colors, correct_index = self._make_two_diff_colors(c2, rng)
        elif self.mode == "four_other_lights":
            colors, correct_index, meanings = self._make_four_other_light_colors(
                hsi_new_reflectance, mask_white, illum_s1, illum_s2, c1_int, c2_int, rng
            )

        # paint white and color patches
        candidates = [self._paint_patch(target_rgb8, mask_combined, col) for col in colors]
            
        perm = rng.permutation(len(colors))

        colors = [colors[i] for i in perm]
        candidates = [candidates[i] for i in perm]
        meanings = [meanings[i] for i in perm]

        correct_index = int(np.where(perm == correct_index)[0][0])

        meta = {
            "scene": getattr(img, "name", None),
            "illum_s1": illum_s1,
            "illum_s2": illum_s2,
            "gray": [int(x) for x in self.gray],
            "interp_k": [float(x) for x in self.interp_k],
            "c1_mean_rgb": [float(x) for x in c1],
            "c2_mean_rgb": [float(x) for x in c2],
            "correct_index": int(correct_index),
            "cand_perm": perm.tolist(),
            "option_meanings": meanings,
            "mode": self.mode
        }

        return BenchmarkSample(
            source_rgb8=source_rgb8_paint,
            target_rgb8=target_rgb8_paint,
            correct_index=int(correct_index),
            candidates_rgb8=candidates,
            candidates_colors_rgb8=colors,
            meta=meta
        )


    def _mean_rgb_on_mask(self, rgb8: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return rgb8[mask, :].astype(np.float32).mean(axis=0)

    
    def _make_nine_colors(self, c1: np.ndarray, c2: np.ndarray) -> Tuple[List[Tuple[int,int,int]], int]:
        """
        Returns 9 colors in this order:
          0: c1
          1: c2 - correct (ground truth)
          2: gray
          3: c12(t1)
          4: c12(t2)
          5: c1g(t1)
          6: c1g(t2)
          7: c2g(t1)
          8: c2g(t2)
        """

        t1, t2 = self.interp_k
        g = self.gray

        c12_1 = self._lerp(c1, c2, t1)
        c12_2 = self._lerp(c1, c2, t2)

        c1g_1 = self._lerp(c1, g, t1)
        c1g_2 = self._lerp(c1, g, t2)

        c2g_1 = self._lerp(c2, g, t1)
        c2g_2 = self._lerp(c2, g, t2)

        colors = [
            self._to_rgb8(c1),
            self._to_rgb8(c2),
            self._to_rgb8(g),
            self._to_rgb8(c12_1),
            self._to_rgb8(c12_2),
            self._to_rgb8(c1g_1),
            self._to_rgb8(c1g_2),
            self._to_rgb8(c2g_1),
            self._to_rgb8(c2g_2)            
        ]

        correct_index = 1

        return colors, correct_index


    def _make_four_colors(self, c1: np.ndarray, c2: np.ndarray) -> Tuple[List[Tuple[int,int,int]], int]:
        """
        Returns 4 colors (No Gray):
        0: c1 (Source)
        1: c2 (GT) - Correct
        2: c12(t1) - Interp Source->GT 33%
        3: c12(t2) - Interp Source->GT 66%
        """

        t1, t2 = self.interp_k

        c12_1 = self._lerp(c1, c2, t1)
        c12_2 = self._lerp(c1, c2, t2)

        colors = [
            self._to_rgb8(c1),
            self._to_rgb8(c2),
            self._to_rgb8(c12_1),
            self._to_rgb8(c12_2)
        ]

        correct_index = 1

        return colors, correct_index


    def _make_four_diff_colors(self, c2: np.ndarray, rng: np.random.Generator) -> Tuple[List[Tuple[int,int,int]], int]:
        palette = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
            (128, 0, 128), (0, 255, 255), (255, 165, 0), (255, 20, 147)
        ]
        chosen_indices = rng.choice(len(palette), size=3, replace=False)
        distractors = [palette[i] for i in chosen_indices]

        colors = [distractors[0], self._to_rgb8(c2), distractors[1], distractors[2]]

        correct_index = 1

        return colors, correct_index

    def _make_two_diff_colors(self, c2: np.ndarray, rng: np.random.Generator) -> Tuple[List[Tuple[int,int,int]], int]:
        palette = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
            (128, 0, 128), (0, 255, 255), (255, 165, 0), (255, 20, 147)
        ]
        chosen_index = rng.choice(len(palette))
        distractor = palette[chosen_index]
        colors = [distractor, self._to_rgb8(c2)]

        correct_index = 1

        return colors, correct_index

    def _make_four_other_light_colors(self, hsi_cube, mask_white, illum_s1, illum_s2, c1_int, c2_int, rng):
        """
        Returns 4 colors:
        0: c1 (Source)
        1: c2 (GT) - Correct
        2: c3
        3: c4
        """

        other_illums = [ill for ill in self.all_illuminants if ill not in (illum_s1, illum_s2)]

        chosen_other_illums = rng.choice(other_illums, size=2, replace=False)
        
        colors = [c1_int, c2_int]

        meanings = [
            f"source_illum_{illum_s1}", 
            f"correct_illum_{illum_s2}", 
            f"distractor_{chosen_other_illums[0]}", 
            f"distractor_{chosen_other_illums[1]}"
        ]

        for ill in chosen_other_illums:
            rgb_img = self.reader.hsi_to_image(hsi_cube, ill)
            c = self._mean_rgb_on_mask(rgb_img, mask_white)
            colors.append(self._to_rgb8(c))
            
        correct_index = 1
        
        return colors, correct_index, meanings

    @staticmethod
    def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        return (1.0 - t) * a + t * b


    @staticmethod
    def _to_rgb8(c: np.ndarray) -> Tuple[int, int, int]:
        c = np.clip(c, 0.0, 255.0)
        return int(c[0] + 0.5), int(c[1] + 0.5), int(c[2] + 0.5)


    @staticmethod
    def _paint_patch(rgb8: np.ndarray, mask: np.ndarray, color_rgb8: Tuple[int, int, int]) -> np.ndarray:
        out = rgb8.copy()
        out[mask] = np.array(color_rgb8, dtype=np.uint8)

        return out