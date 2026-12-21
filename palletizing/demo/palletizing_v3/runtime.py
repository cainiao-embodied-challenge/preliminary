import importlib.util
import os
from pathlib import Path


def prepare():
    spec = importlib.util.find_spec('sapien')
    if spec is None:
        raise RuntimeError('SAPIEN is not installed; use the documented Python 3.10 simulation environment')
    bundled = Path(spec.origin).parent / 'vulkan_library'
    if not Path('/usr/share/vulkan/icd.d/nvidia_icd.json').is_file():
        os.environ.setdefault('VK_ICD_FILENAMES', str(bundled / 'nvidia_icd.json'))
    if not any(Path(d).is_dir() for d in ('/usr/share/glvnd/egl_vendor.d', '/etc/glvnd/egl_vendor.d')):
        os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(bundled / '10_nvidia.json'))
