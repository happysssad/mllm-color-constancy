from dataclasses import dataclass
from typing import Any, Callable, Union, Optional, Tuple

import numpy as np
import colour


ReflectanceSpec = Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]


@dataclass
class TwoImageItem:
    source_rgb8: np.ndarray
    target_rgb8: np.ndarray
    correct_index: int
    candidates_mask: np.ndarray
    candidates_labels: list[str]
    candidates_colors_rgb8: list[tuple[int, int, int]]
    meta: dict[str, Any]

 
class TwoImageGenerator:
    """
    Beta version
    """
    def __init__(
        self,
        reader,
        pad: int = 2,
        labels: Tuple[str, ...] = ("A", "B", "C"),
        correct_label: str = "B",
    ):
        self.reader = reader
        self.pad = int(pad)
        self.labels = list(labels)
        self.correct_index = self.labels.index(correct_label)


    def build_two_image_item(self, img, illum_s1: str, illum_s2: str,
                            beta: float = 0.5, phi_reflectance: ReflectanceSpec) -> TwoImageItem:
        
        hsi_new_reflectance = self.reader.replace_white_patch_reflectance(
            img.hsi_cube,
            img.white_patch_coords,
            phi_reflectance
        )

        source_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s1)
        target_rgb8 = self.reader.hsi_to_image(hsi_new_reflectance, illum_s2)

        source_xyz = self.reader.hsi_to_xyz(hsi_new_reflectance, illum_s1)
        target_xyz = self.reader.hsi_to_xyz(hsi_new_reflectance, illum_s2)

        mask = img.white_patch_coords

        # A, B, C рассмотрела как в отчёте
        A_rgb = self._mean_rgb8_on_mask(source_rgb8, mask)
        B_rgb = self._mean_rgb8_on_mask(target_rgb8, mask)

        xyz_src = self._mean_xyz_on_mask(source_xyz, mask)
        xyz_tgt = self._mean_xyz_on_mask(target_xyz, mask)
        xyz_C = (1.0 - beta) * xyz_src + beta * xyz_tgt
        C_rgb = self._xyz_to_rgb8(xyz_C)

        colors = [A_rgb, B_rgb, C_rgb]

        # Пока не реализовала
        H, W = target_rgb8.shape[:2]
        candidates_mask = np.zeros((H, W), dtype=np.uint8)

        meta = {
            "scene": getattr(img, "name", None),
            "illum_s1": illum_s1,
            "illum_s2": illum_s2,
            "beta": float(beta)
        }

        return TwoImageItem(
            source_rgb8=source_rgb8,
            target_rgb8=target_rgb8,
            correct_index=int(self.correct_index),
            candidates_mask=candidates_mask,
            candidates_labels=self.labels,
            candidates_colors_rgb8=colors,
            meta=meta,
        )


    def _mean_rgb8_on_mask(self, rgb8: np.ndarray, mask: np.ndarray) -> Tuple[int, int, int]:
        m = rgb8[mask, :].astype(np.float32).mean(axis=0)
        m = np.clip(m, 0, 255)
        
        return int(m[0] + 0.5), int(m[1] + 0.5), int(m[2] + 0.5)
    
    def _mean_xyz_on_mask(self, xyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return xyz[mask, :].astype(np.float32).mean(axis=0)


    def _xyz_to_rgb8(self, xyz_1x3: np.ndarray) -> Tuple[int, int, int]:
        rgb = colour.XYZ_to_sRGB(xyz_1x3.astype(np.float32) / 100.0)
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb8 = (rgb * 255.0 + 0.5).astype(np.uint8)

        return int(rgb8[0]), int(rgb8[1]), int(rgb8[2])
