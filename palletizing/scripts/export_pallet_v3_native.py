"""Deliver validated raw v3 episodes using the original RoboTwin HDF5 writer."""
import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The offline exporter must not initialize envs/SAPIEN or a renderer.
_NAME = 'pallet_v3_native'
if _NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_NAME, ROOT / 'envs/palletizing_v3/native.py')
    native = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = native
    _spec.loader.exec_module(native)
else:
    native = sys.modules[_NAME]
export_collection = native.export_collection


def main():
    parser = argparse.ArgumentParser(description='Export audited v3 successes to data/<task_name>/<variant>/ native RoboTwin layout')
    parser.add_argument('--task-name', default='palletizing_v3')
    parser.add_argument('--raw-root', default=None, help='Audited raw root (default data/<task_name>/_raw)')
    parser.add_argument('--delivery-root', default=None, help='Native delivery root (default data/<task_name>)')
    args = parser.parse_args()
    delivery = Path(args.delivery_root) if args.delivery_root else ROOT / 'data' / args.task_name
    raw = Path(args.raw_root) if args.raw_root else delivery / native.RAW_DIRNAME
    try:
        report = export_collection(raw, delivery)
        print(native.dataset.json_text(report))
        return 0
    except Exception as exc:
        parser.exit(2, f'Native export error: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
