import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Iterator, Callable, Union
from pathlib import Path
import imageio
import re
import colour
# from .constants import WAVELENGTHS, HSI_SHAPE, WHITEBOARD_HEX, COLORCHECKER_HEX
wavelengths = {'wavelength' : [397.32,400.20,403.09,405.97,408.85,411.74,414.63,417.52,420.40,423.29,426.19,429.08,431.97,434.87,437.76,440.66,443.56,446.45,449.35,452.25,455.16,458.06,460.96,463.87,466.77,469.68,472.59,475.50,478.41,481.32,484.23,487.14,490.06,492.97,495.89,498.80,501.72,504.64,507.56,510.48,513.40,516.33,519.25,522.18,525.10,528.03,530.96,533.89,536.82,539.75,542.68,545.62,548.55,551.49,554.43,557.36,560.30,563.24,566.18,569.12,572.07,575.01,577.96,580.90,583.85,586.80,589.75,592.70,595.65,598.60,601.55,604.51,607.46,610.42,613.38,616.34,619.30,622.26,625.22,628.18,631.15,634.11,637.08,640.04,643.01,645.98,648.95,651.92,654.89,657.87,660.84,663.81,666.79,669.77,672.75,675.73,678.71,681.69,684.67,687.65,690.64,693.62,696.61,699.60,702.58,705.57,708.57,711.56,714.55,717.54,720.54,723.53,726.53,729.53,732.53,735.53,738.53,741.53,744.53,747.54,750.54,753.55,756.56,759.56,762.57,765.58,768.60,771.61,774.62,777.64,780.65,783.67,786.68,789.70,792.72,795.74,798.77,801.79,804.81,807.84,810.86,813.89,816.92,819.95,822.98,826.01,829.04,832.07,835.11,838.14,841.18,844.22,847.25,850.29,853.33,856.37,859.42,862.46,865.50,868.55,871.60,874.64,877.69,880.74,883.79,886.84,889.90,892.95,896.01,899.06,902.12,905.18,908.24,911.30,914.36,917.42,920.48,923.55,926.61,929.68,932.74,935.81,938.88,941.95,945.02,948.10,951.17,954.24,957.32,960.40,963.47,966.55,969.63,972.71,975.79,978.88,981.96,985.05,988.13,991.22,994.31,997.40,1000.49,1003.58]}
WAVELENGTHS = np.array(wavelengths['wavelength'], dtype=np.float32)

HSI_SHAPE = (512, 512, 204)

WHITEBOARD_HEX = "#c7c5bd"
COLORCHECKER_HEX = "#f0d4ad"

VIS_MASK = WAVELENGTHS <= 780.0
VIS_WL = np.asarray(WAVELENGTHS)[VIS_MASK]

@dataclass
class HyperspectralImage:
    """
    Container for hyperspectral image and related data.
    
    Attributes
    ----------
    name : str
        Image name (without extension)
    hsi_cube : np.ndarray
        3D array of hyperspectral cube in (height, width, bands) format
        Reflectance values
    markup : np.ndarray
        3D array of RGB preview in (height, width, 3) format
    preview : np.ndarray 
        3D array of RGB preview in (height, width, 3) format
    white_patch_coords : np.ndarray
        Binary mask where True indicates white patch pixels
    color_checker_coords : np.ndarray
        Binary mask where True indicates color checker pixels
    """
    name: str
    hsi_cube: np.ndarray
    markup: np.ndarray
    preview: np.ndarray

    white_patch_coords:  np.ndarray
    color_checker_coords:  np.ndarray

class LibHSIReader:
    """
    Reader for Lib-HSI dataset.
    
    Provides reading of hyperspectral images from a structured dataset
    with train, validation, and test subsets.
    
    Parameters
    ----------
    root : str or Path
        Path to the root directory of the dataset
    subset : str 
        train or validation or test
    
    Attributes
    ----------
    subsets : dict
        Dictionary with paths to dataset subsets
    """

    def __init__(self, root: str | Path, subset: str):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Root dataset directory not found: {self.root}")

        self.cur_subset = subset

        self.subsets = dict()
        for sub in ("train", "validation", "test"):
            path = self.root / sub
            if path.exists() and path.is_dir():
                self.subsets[sub] = {
                    'root': path,
                    'reflect': path / 'reflectance_cubes',
                    'labels': path / 'labels',
                    'rgb': path / 'rgb'
                }

        self._samples, self._lines, self._bands = HSI_SHAPE


    @property
    def samples(self) -> int:
        return self._samples


    @property
    def lines(self) -> int:
        return self._lines


    @property
    def bands(self) -> int:
        return self._bands


    def get_list_names(self) -> List[str]:
        """
        Get list of all available image names in the specified subset.
        
        Returns
        -------
        List[str]
            List of file names (without extensions) in alphabetical order
        """
        subset_paths = self.subsets[self.cur_subset]
        reflect_dir = subset_paths['reflect']

        if not reflect_dir.exists():
            return []

        return sorted(p.stem for p in reflect_dir.glob("*.dat"))


    def get_by_name(self, name: str) -> HyperspectralImage:
        """
        Load hyperspectral image by file's name.
        
        Parameters
        ----------
        name : str
            File name (with or without extension)
        
        Returns
        -------
        HyperspectralImage
            Object containing HSI cube, markup, RGB preview, white_patch_coords, color_checker_coords
        
        Raises
        ------
        FileNotFoundError
            If file with the specified name is not found
        """

        basename = Path(name).stem
        dirs = self.subsets[self.cur_subset]
        reflect_dir = dirs['reflect']
        labels_dir = dirs['labels']
        rgb_dir = dirs['rgb']

        dat_path, hdr_path = self._find_reflect_files(reflect_dir, basename)
        hsi_cube = self._read_envi(dat_path, hdr_path)
        hsi_cube = np.rot90(hsi_cube, k=-1, axes=(0, 1))

        lbl_path = self._find_png(labels_dir, basename)
        if lbl_path is None:
            raise FileNotFoundError(f"Markup PNG not found for '{basename}' in {labels_dir}")
        markup = np.asarray(imageio.imread(str(lbl_path)))

        rgb_path = self._find_png(rgb_dir, basename)
        if rgb_path is None:
            raise FileNotFoundError(f"RGB preview PNG not found for '{basename}' in {rgb_dir}")
        preview = np.asarray(imageio.imread(str(rgb_path)))
        
        white_coords = self.get_white_patch_coords(markup)
        color_coords = self.get_color_checker_coords(markup)

        return HyperspectralImage(
            name=basename,
            hsi_cube=hsi_cube,
            markup=markup,
            preview=preview,
            white_patch_coords=white_coords,
            color_checker_coords=color_coords
        )


    def get_by_number(self, number: int) -> HyperspectralImage:
        """
        Load hyperspectral image by its sequential number.
        
        Parameters
        ----------
        number : int
            Sequential image number (0-based indexing)
        
        Returns
        -------
        HyperspectralImage
            Object containing HSI cube, markup, RGB preview, white_patch_coords, color_checker_coords
        
        Raises
        ------
        IndexError
            If number is out of available range
        """

        names = self.get_list_names()
        if number < 0 or number >= len(names):
            raise IndexError("Number out of range")

        return self.get_by_name(names[number])


    def __len__(self) -> int:
        return len(self.get_list_names())


    def __getitem__(self, index_or_name: int | str) -> np.ndarray:
        if isinstance(index_or_name, int):
            return self.get_by_number(index_or_name).hsi_cube
        else:
            return self.get_by_name(index_or_name).hsi_cube


    def __iter__(self) -> Iterator[np.ndarray]:
        for name in self.get_list_names():
            yield self.get_by_name(name).hsi_cube


    def _find_reflect_files(self, reflect_dir: Path, name: str) -> Tuple[Path, Optional[Path]]:
        if not reflect_dir.exists():
            raise FileNotFoundError(f"Reflectance directory not found: {reflect_dir}")

        dat_path = reflect_dir / f"{name}.dat"
        hdr_path = reflect_dir / f"{name}.hdr"

        if not dat_path.exists():
            raise FileNotFoundError(f"Reflectance data file not found: {dat_path}")

        if not hdr_path.exists():
            raise FileNotFoundError(f"Reflectance header file not found: {hdr_path}")

        return dat_path, hdr_path


    def _parse_hdr(self, hdr_path: Path) -> Dict[str, str]:
        text = hdr_path.read_text(encoding='utf-8', errors='ignore')
        cleaned = re.sub(r'\{([^}]*)\}', lambda m: '{' + m.group(1).replace('\n', ' ').strip() + '}', text, flags=re.DOTALL)

        hdr = dict()
        for line in cleaned.splitlines():
            line = line.strip()

            if not line or line.startswith(';'):
                continue

            if '=' in line:
                k, v = line.split('=', 1)
                k = k.strip().lower()
                v = v.strip().strip('"')
                hdr[k] = v

        return hdr


    def _read_envi(self, dat_path: Path, hdr_path: Path | None) -> np.ndarray:
        endian = '<' 
        np_dtype = np.dtype(endian + np.dtype(np.float32).str[1:])

        samples, lines, bands = HSI_SHAPE
        count = samples * lines * bands
        data = np.fromfile(str(dat_path), dtype=np_dtype, count=count)

        if data.size != count:
            raise ValueError("File size does not match header information")

        data = data.reshape((lines, bands, samples))
        data = np.transpose(data, (0, 2, 1))

        return data


    def _find_png(self, folder: Path, name: str) -> Optional[Path]:
        path_png = folder / f"{name}.png"
        if path_png.exists():
            return path_png

        for png_file in folder.glob(f"{name}*.png"):
            if png_file.is_file():
                return png_file

        return None


    def _hex_to_rgb(self, hex_code: str) -> Tuple[int, int, int]:
        hex_code = hex_code.lstrip('#')

        r = int(hex_code[0:2], 16)
        g = int(hex_code[2:4], 16) 
        b = int(hex_code[4:6], 16)

        return(r, g, b)


    def get_white_patch_coords(self, markup: np.ndarray) -> np.ndarray:
        """
        Return binary mask (H, W) where white patch pixels are True.
        
        Parameters
        ----------
        markup : np.ndarray
            RGB segmentation mask (H, W, 3) uint8, or None
            
        Returns
        -------
        np.ndarray
            Binary mask (H, W) bool, True for white patch pixels
            Returns None if markup is None
        """
        if markup is None:
            return None

        target_rgb = self._hex_to_rgb(WHITEBOARD_HEX)
        target = np.array(target_rgb, dtype=np.int16)

        mask = np.all(np.abs(markup.astype(np.int16) - target) == 0, axis=2)
    
        return mask


    def get_color_checker_coords(self, markup: np.ndarray) -> np.ndarray:
        """
        Return binary mask (H, W) where color checker pixels are True.
        
        Parameters
        ----------
        markup : np.ndarray
            RGB segmentation mask (H, W, 3) uint8, or None
            
        Returns
        -------
        np.ndarray
            Binary mask (H, W) bool, True for color checker pixels
            Returns None if markup is None
        """
        if markup is None:
            return None

        target_rgb = self._hex_to_rgb(COLORCHECKER_HEX)
        target = np.array(target_rgb, dtype=np.int16)

        mask = np.all(np.abs(markup.astype(np.int16) - target) == 0, axis=2)
    
        return mask


    def relight_hsi(self, hsi_cube: np.ndarray, illum: str) -> np.ndarray:
        hsi_vis = hsi_cube[:, :, VIS_MASK]
        spd = self._get_illuminant_spd(illum)

        return hsi_vis * spd[None, None, :]


    _ILLUMINANT_CACHE: Dict[str, np.ndarray] = {}

    def _get_illuminant_spd(self, name: str) -> np.ndarray:
        key = name.upper()
        if key not in self._ILLUMINANT_CACHE:
            sd = colour.SDS_ILLUMINANTS[key]
            self._ILLUMINANT_CACHE[key] = sd[VIS_WL].astype(np.float32)

        return self._ILLUMINANT_CACHE[key]


    def hsi_to_image(self, hsi_cube: np.ndarray, illum: str) -> np.ndarray:
        xyz = self.hsi_to_xyz(hsi_cube, illum)

        rgb = colour.XYZ_to_sRGB(xyz / 100.0)

        rgb = np.nan_to_num(rgb, nan=1.0) 
        rgb = np.clip(rgb, 0.0, 1.0)
        
        rgb8 = (rgb * 255.0 + 0.5).astype(np.uint8)

        return rgb8


    def hsi_to_xyz(self, hsi_cube: np.ndarray, illum: str) -> np.ndarray:
        hsi_illum = self.relight_hsi(hsi_cube, illum)

        cmf = self._get_cmf()
        dl = np.gradient(VIS_WL).astype(np.float32)
        weights = cmf * dl[:, None]
        xyz = np.tensordot(hsi_illum, weights, axes=([2],[0])).astype(np.float32)

        illum_spd = self._get_illuminant_spd(illum)
        k = 100.0 / (np.sum(illum_spd * cmf[:, 1] * dl) + 1e-12)
        xyz *= k

        return xyz


    _CMF_CACHE = None


    def _get_cmf(self) -> np.ndarray:
        if self._CMF_CACHE is None:
            cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
            wl = np.asarray(cmfs.domain, dtype=np.float32)
            values = np.asarray(cmfs.values, dtype=np.float32)

            xbar = np.interp(VIS_WL, wl, values[:, 0], left=0.0, right=0.0).astype(np.float32)
            ybar = np.interp(VIS_WL, wl, values[:, 1], left=0.0, right=0.0).astype(np.float32)
            zbar = np.interp(VIS_WL, wl, values[:, 2], left=0.0, right=0.0).astype(np.float32)

            self._CMF_CACHE = np.stack([xbar, ybar, zbar], axis=1).astype(np.float32)

        return self._CMF_CACHE


    ReflectanceSpec = Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]

    def replace_white_patch_reflectance(self, hsi_cube: np.ndarray, white_mask: np.ndarray, 
                                        new_reflectance: ReflectanceSpec) -> np.ndarray:
        
        out = hsi_cube.copy()

        bands = out.shape[2]
        
        if bands == WAVELENGTHS.shape[0]:
            wl = WAVELENGTHS
        elif bands == VIS_WL.shape[0]:
            wl = VIS_WL

        spec = new_reflectance(wl) if callable(new_reflectance) else new_reflectance
        spec = np.asarray(spec, dtype=np.float32).reshape(-1)
        
        out[white_mask, :] = spec[None, :]
        
        return out