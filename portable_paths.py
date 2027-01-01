"""Portable installations keep relocatable paths on disk and absolute paths at runtime."""
import os
from pathlib import Path

ROOT = Path(__file__).absolute().parent
marker = ROOT / 'portable.txt'
EDITION = marker.read_text(encoding='ascii').strip() if marker.is_file() else ''
HOME = ROOT.parent if EDITION else ROOT
OUTPUT = HOME / 'output'
DATA = HOME / 'data' if EDITION else ROOT
PYTHON = HOME / 'runtime' / 'python.exe'


def volume_id(anchor):
    """Volume serial survives drive letter changes. Do not probe network shares."""
    if os.name != 'nt' or anchor.startswith('\\\\'):
        return ''
    import ctypes
    serial = ctypes.c_ulong()
    kernel = ctypes.windll.kernel32
    if kernel.GetDriveTypeW(anchor) in (2, 3) and kernel.GetVolumeInformationW(
            anchor, None, 0, ctypes.byref(serial), None, None, None, 0):
        return f'{serial.value:08x}'
    return ''


def pack(value):
    if not value:
        return ''
    p = Path(os.path.normpath(value))
    if p.is_relative_to(HOME):
        return 'portable://' + p.relative_to(HOME).as_posix()
    if p.is_absolute():
        serial = volume_id(p.anchor)
        if serial:
            if p.anchor == HOME.anchor:
                return f'volume://{serial}/' + p.relative_to(p.anchor).as_posix()
            return f'external://{serial}/' + p.as_posix()
    return str(p)


def unpack(value):
    if not isinstance(value, str) or not value:
        return ''
    kind, sep, tail = value.partition('://')
    if not sep:
        return value if Path(value).is_absolute() else ''
    base = HOME
    if kind in ('volume', 'external'):
        serial, _, tail = tail.partition('/')
        base = Path(HOME.anchor if kind == 'volume' else Path(tail).anchor)
        if not serial or not base.anchor or volume_id(base.anchor) != serial:
            return ''
        if kind == 'external':
            return str(Path(tail)) if Path(tail).is_absolute() else ''
    elif kind != 'portable':
        return ''
    part = Path(tail)
    if part.anchor or '..' in part.parts:
        return ''
    return str(base / part)


def map_paths(values, transform):
    """Only transform known path fields, never user prompts, names or preset keys."""
    if not EDITION:
        return values
    result = values.copy()
    for key in ('source', 'dest', 'te', 'model_root', 'comfy', 'python'):
        if key in result:
            result[key] = transform(result[key])
    for key in ('recent', 'destinations'):
        if key in result and isinstance(result[key],list):
            result[key] = [p for v in result[key] if (p := transform(v))]
    for key in ('config', 'environment', 'runtime'):
        if isinstance(result.get(key), dict):
            result[key] = map_paths(result[key], transform)
    return result


def restore(config):
    """Only UI restore may choose a default. An executing job must keep its exact paths."""
    if not EDITION:
        return config
    for key in ('source', 'te'):
        if not config.get(key) or not Path(config[key]).is_file():
            config[key] = ''
            if key == 'source':
                config['name'] = ''
                config['output_names'] = {}
    if not config.get('dest') or not Path(config['dest']).is_dir():
        config['dest'] = str(OUTPUT)
    return config
