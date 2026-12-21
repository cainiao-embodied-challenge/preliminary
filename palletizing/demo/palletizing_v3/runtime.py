import importlib.util
import os
from pathlib import Path


def prepare():
    spec = importlib.util.find_spec('sapien')
    if spec is None:
        raise RuntimeError('SAPIEN is not installed; use the documented Python 3.10 simulation environment')
    bundled = Path(spec.origin).parent / 'vulkan_library'
    icd_dir = Path('/usr/share/vulkan/icd.d')
    has_nvidia_icd = (icd_dir / 'nvidia_icd.json').is_file()
    # Respect Mesa/RADV ICDs on AMD systems instead of forcing SAPIEN's bundled NVIDIA ICD.
    has_amd_icd = icd_dir.is_dir() and any(icd_dir.glob('*radeon*.json'))
    if not has_nvidia_icd and not has_amd_icd:
        os.environ.setdefault('VK_ICD_FILENAMES', str(bundled / 'nvidia_icd.json'))
    if not any(Path(d).is_dir() for d in ('/usr/share/glvnd/egl_vendor.d', '/etc/glvnd/egl_vendor.d')):
        os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(bundled / '10_nvidia.json'))
