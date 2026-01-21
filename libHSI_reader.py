import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import imageio
import re

@dataclass
class HyperspectralImage:
    """
    Container for hyperspectral image and related data.
    
    Attributes
    ----------
    name : str
        Image name (without extension).
    hsi_cube : np.ndarray
        3D array of hyperspectral cube in (height, width, bands) format.
        Reflectance values.
    markup : np.ndarray, optional
        2D array of segmentation mask in (height, width) format.
        May be None if markup is not available.
    preview : np.ndarray, optional  
        3D array of RGB preview in (height, width, 3) format.
        May be None if preview is not available.
    """
    name: str
    hsi_cube: np.ndarray
    markup: Optional[np.ndarray] = None
    preview: Optional[np.ndarray] = None
    

class LibHSIReader:
    """
    Reader for Lib-HSI dataset.
    
    Provides reading of hyperspectral images from a structured dataset
    with train, validation, and test subsets.
    
    Parameters
    ----------
    root : str or Path
        Path to the root directory of the dataset.
    
    Attributes
    ----------
    subsets : dict
        Dictionary with paths to dataset subsets.
    """
    ENVI_DTYPES: Dict[int, str] = {
        1: 'uint8',
        2: 'int16', 
        3: 'int32',
        4: 'float32',
        5: 'float64',
        6: 'complex64',
        9: 'complex128',
        12: 'uint16',
        13: 'uint32',
        14: 'int64',
        15: 'uint64'
    }

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Root dataset directory not found: {self.root}")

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
    
    def _get_subset(self, subset:str):
        if subset not in self.subsets:
            raise KeyError(f"Subset '{subset}' not found. Available: {list(self.subsets.keys())}")
        return self.subsets[subset]
    
    def get_list_names(self, subset: str = "test") -> List[str]:
        """
        Get list of all available image names in the specified subset.
    
        Parameters
        ----------
        subset : str, optional
            Dataset subset: "train", "validation", or "test".
            Default is "test".
        
        Returns
        -------
        List[str]
            List of file names (without extensions) in alphabetical order.
        
        Raises
        ------
        KeyError
            If the specified subset does not exist.
        """
        subset_paths = self._get_subset(subset)
        reflect_dir = subset_paths['reflect']

        if not reflect_dir.exists():
            return []

        names = []
        for file_path in sorted(reflect_dir.iterdir()):
            if not file_path.is_file():
                continue
            base = file_path.name

            while '.' in base:
                base = base.rsplit('.', 1)[0]
            if base not in names:
                names.append(base)
        
        return names

    def get_by_name(self, name: str, subset: str = "test") -> HyperspectralImage:
        """
        Load hyperspectral image by file's name.
        
        Parameters
        ----------
        name : str
            File name (with or without extension).
        subset : str, optional
            Dataset subset: "train", "validation", or "test".
            Default is "test".
        
        Returns
        -------
        HyperspectralImage
            Object containing HSI cube, markup, RGB preview.
        
        Raises
        ------
        FileNotFoundError
            If file with the specified name is not found.
        KeyError
            If the specified subset does not exist.
        """

        basename = Path(name).stem
        dirs = self._get_subset(subset)
        reflect_dir = dirs['reflect']
        labels_dir = dirs['labels']
        rgb_dir = dirs['rgb']

        dat_path, hdr_path = self._find_reflect_files(reflect_dir, name)
        hsi_cube = self._read_envi(dat_path, hdr_path)

        markup = None
        if labels_dir.exists():
            lbl = self._find_png(labels_dir, basename)
            if lbl is not None:
                markup = imageio.imread(lbl)

                if not isinstance(markup, np.ndarray):
                    markup = np.asarray(markup)

        preview = None
        if rgb_dir.exists():
            rgb = self._find_png(rgb_dir, basename)
            if rgb is not None:
                preview = imageio.imread(rgb)
                if not isinstance(preview, np.ndarray):
                    preview = np.asarray(preview)

        return HyperspectralImage(name=basename, hsi_cube=hsi_cube, markup=markup, preview=preview)

    def get_by_number(self, number: int, subset: str = "test") -> HyperspectralImage:
        """
        Load hyperspectral image by its sequential number.
        
        Parameters
        ----------
        number : int
            Sequential image number (0-based indexing).
        subset : str, optional
            Dataset subset: "train", "validation", or "test".
            Default is "test".
        
        Returns
        -------
        HyperspectralImage
            Object containing HSI cube, markup mask, and RGB preview.
        
        Raises
        ------
        IndexError
            If number is out of available range.
        KeyError
            If the specified subset does not exist.
        """

        names = self.get_list_names(subset)
        if number < 0 or number >= len(names):
            raise IndexError("Number out of range")

        return self.get_by_name(names[number], subset=subset)

    def _find_reflect_files(self, reflect_dir: Path, name: str) -> Tuple[Path, Optional[Path]]:
        if not reflect_dir.exists():
            raise FileNotFoundError(f"Reflectance directory not found: {reflect_dir}")

        dat_candidate = None
        hdr_candidate = None

        for path in reflect_dir.iterdir():
            if not path.is_file():
                continue
            if path.name.startswith(name):

                if path.suffix.lower() == '.dat':
                    dat_candidate = path

                if path.suffix.lower() == '.hdr':
                    hdr_candidate = path

        if dat_candidate is None:
            for path in reflect_dir.iterdir():
                if path.is_file() and path.name.startswith(name) and path.suffix.lower() != '.hdr':
                    dat_candidate = path
                    break

        if dat_candidate is None:
            raise FileNotFoundError(f"No reflectance data file for '{name}' in {reflect_dir}")

        if hdr_candidate is None:
            alt = dat_candidate.with_suffix('.hdr')
            if alt.exists():
                hdr_candidate = alt

        return dat_candidate, hdr_candidate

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
        
    def _read_envi(self, dat_path: Path, hdr_path: Optional[Path]) -> np.ndarray:
        if hdr_path is None or not hdr_path.exists():
            alt = dat_path.with_suffix('.hdr')
            if alt.exists():
                hdr_path = alt
            else:
                raise FileNotFoundError(f"Header (.hdr) not found for {dat_path}")

        hdr = self._parse_hdr(hdr_path)

        samples = int(hdr['samples'])
        lines = int(hdr['lines'])
        bands = int(hdr['bands'])
        interleave = hdr.get('interleave', 'bsq').strip().lower()
        data_type_code = int(hdr.get('data type', 4))
        byte_order = int(hdr.get('byte order', 0))

        if data_type_code not in self.ENVI_DTYPES:
            raise NotImplementedError(f"Unsupported ENVI data type: {data_type_code}")

        np_type_name = self.ENVI_DTYPES[data_type_code]
        if byte_order == 0:
            endian = '<' 
        else:
            endian = '>'

        base_dt = np.dtype(np_type_name)
        np_dtype = np.dtype(endian + base_dt.str[1:])

        count = samples * lines * bands
        data = np.fromfile(str(dat_path), dtype=np_dtype, count=count)

        if data.size != count:
            raise ValueError("File size does not match header information")

        if interleave == 'bsq':
            data = data.reshape((bands, lines, samples))
            data = np.transpose(data, (1, 2, 0))
        elif interleave == 'bil':
            data = data.reshape((lines, bands, samples))
            data = np.transpose(data, (0, 2, 1))
        elif interleave == 'bip':
            data = data.reshape((lines, samples, bands))
        else:
            raise ValueError(f"Unsupported interleave type: {interleave}")

        return data

    def _find_png(self, folder: Path, name: str) -> Optional[Path]:
        path_png = folder / f"{name}.png"
        if path_png.exists():
            return path_png

        for png_file in folder.glob(f"{name}*.png"):
            if png_file.is_file():
                return png_file

        return None