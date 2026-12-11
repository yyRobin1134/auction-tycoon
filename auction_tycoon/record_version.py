import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path


@lru_cache(maxsize=1)
def installed_version() -> tuple[str, int | None]:
    try:
        data = json.loads(Path(__file__).with_name('plugin.json').read_text(encoding='utf-8'))
        version, code = data['version'], data['versionCode']
        if isinstance(version, str) and version and type(code) is int and code > 0:
            return version, code
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return 'unknown', None


def version_fields() -> dict:
    version, code = installed_version()
    return {'plugin_version': version, 'plugin_version_code': code}


@lru_cache(maxsize=32)
def _digest(path: Path, size: int, modified: int) -> str:
    return sha256(path.read_bytes()).hexdigest()


def asset_revision(path: Path) -> str | None:
    try:
        stat = path.stat()
        return _digest(path, stat.st_size, stat.st_mtime_ns)
    except OSError:
        return None
