"""Resolve recorded pre-reorganization paths without rewriting frozen run records.

The migration manifest permits only the exact before/after hashes recorded during
the folder move. Later edits still fail a frozen-file check.
"""
from pathlib import Path
import hashlib
import json
from functools import lru_cache


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=8)
def migration(root):
    path = Path(root) / '.project-layout/migration.json'
    return json.loads(path.read_text()) if path.exists() else {'moves': {}, 'edits': {}}


def remap(root, value):
    moves = migration(root)['moves']
    def convert(text):
        for old, new in sorted(moves.items(), key=lambda item: -len(item[0])):
            if text == old or text.startswith(old + '/'):
                return new + text[len(old):]
        return text
    if isinstance(value, str):
        return convert(value)
    if isinstance(value, list):
        return [remap(root, item) for item in value]
    if isinstance(value, dict):
        return {convert(key): remap(root, item) for key, item in value.items()}
    return value


def frozen_files_match(root, expected, prefix=None):
    root = Path(root).resolve()
    manifest = migration(root)
    for name, old_hash in expected.items():
        relative = str((Path(prefix) / name).relative_to(root)) if prefix else name
        current = remap(root, relative)
        path = root / current
        if not path.is_file():
            return False
        actual = sha(path)
        if actual == old_hash:
            continue
        edit = manifest['edits'].get(current)
        if not edit or edit['before_sha256'] != old_hash or edit['after_sha256'] != actual:
            return False
    return True
