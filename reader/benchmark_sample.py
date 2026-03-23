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
        gray_rgb8: Tuple[int, int, int] = (128, 128, 128)
    ):
        self.reader = reader
        self.gray = np.array(gray_rgb8, dtype=np.float32)
        self.interp_k = (1.0 / 3.0, 2.0 / 3.0)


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
                mask_combined,
                phi_reflectance
            )

        source_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s1)
        target_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s2)

        c1 = self._mean_rgb_on_mask(source_rgb8, mask_white)
        c2 = self._mean_rgb_on_mask(target_rgb8, mask_white)

        colors, correct_index = self._make_nine_colors(c1, c2)

        # paint white and color patches
        candidates = [self._paint_patch(target_rgb8, mask_combined, col) for col in colors]

        if rng is None:
            rng = np.random.default_rng()
            
        perm = rng.permutation(len(colors))

        colors = [colors[i] for i in perm]
        candidates = [candidates[i] for i in perm]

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
            "cand_perm": perm.tolist()
        }

        return BenchmarkSample(
            source_rgb8=source_rgb8,
            target_rgb8=target_rgb8,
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