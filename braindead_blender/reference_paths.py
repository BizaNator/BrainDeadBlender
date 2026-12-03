"""Resolve authoring artifacts from a caller-supplied skeleton reference manifest.

This module has no Blender dependency so CPU wrappers use the same resolver.
It stores no default directory and no skeletal transforms. Set
BDB_SKELETON_REFERENCE, pass manifest_path, or pass reference_root when that
directory already contains skeleton_reference_v1.json.
"""
import hashlib
import json
import os
from pathlib import Path
import re


PROFILES = ('NATIVE_DEVICE', 'NATIVE_PLAYER', 'FAB_UEFN')
MANIFEST_FILENAME = 'skeleton_reference_v1.json'


def reference_paths(profile='NATIVE_DEVICE', *, manifest_path=None, reference_root=None):
    if profile not in PROFILES:
        raise ValueError('Unknown target profile: ' + profile)
    explicit = manifest_path or os.environ.get('BDB_SKELETON_REFERENCE')
    if not explicit and reference_root:
        candidate = Path(reference_root) / MANIFEST_FILENAME
        if candidate.is_file():
            explicit = candidate
        else:
            raise FileNotFoundError(
                'Skeleton reference manifest is not configured. '
                'Pass manifest_path, set BDB_SKELETON_REFERENCE, or place '
                + MANIFEST_FILENAME + ' in the reference_root directory.')
    if not explicit:
        raise FileNotFoundError(
            'Skeleton reference manifest is not configured. '
            'Set BDB_SKELETON_REFERENCE or pass manifest_path to a JSON manifest '
            'whose authoring_derivatives name the FBX and provenance files.')
    manifest = Path(explicit)
    if not manifest.is_file():
        raise FileNotFoundError('Skeleton reference manifest not found: ' + str(manifest))
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if data.get('schema_version') != '1.0.0':
        raise ValueError('Unsupported skeleton reference schema: ' + str(manifest))
    entries = [row for row in data.get('authoring_derivatives', []) if row.get('profile') == profile]
    if len(entries) != 1:
        raise ValueError('Expected one authoring derivative for ' + profile)
    entry = entries[0]

    def artifact(kind, required=True):
        record = entry.get(kind)
        if record is None and not required:
            return None
        if not isinstance(record, dict) or not isinstance(record.get('path'), str):
            raise ValueError('Missing reference artifact: ' + kind)
        digest = record.get('sha256', '')
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', digest):
            raise ValueError('Invalid reference artifact hash: ' + kind)
        path = (manifest.parent / record['path']).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
            raise ValueError('Reference artifact hash mismatch: ' + str(path))
        return path

    return artifact('fbx'), artifact('contract', required=profile != 'FAB_UEFN')
