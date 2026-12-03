"""Shared reference resolution: stale artifacts cannot silently become defaults."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('reference_paths',
    Path(__file__).resolve().parents[1] / 'braindead_blender/reference_paths.py')
resolver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resolver)


class ReferencePathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'reference.json'
        self.entry = {'profile': 'NATIVE_PLAYER'}
        for kind in ('fbx', 'contract'):
            path = self.root / ('player.' + kind)
            path.write_bytes(kind.encode())
            self.entry[kind] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        self.write()

    def write(self):
        self.manifest.write_text(json.dumps({'schema_version': '1.0.0', 'authoring_derivatives': [self.entry]}))

    def resolve(self):
        return resolver.reference_paths('NATIVE_PLAYER', manifest_path=self.manifest)

    def test_relative_artifacts_resolve(self):
        self.assertEqual(self.resolve(), (self.root / 'player.fbx', self.root / 'player.contract'))

    def test_changed_reference_bytes_are_rejected(self):
        (self.root / 'player.fbx').write_bytes(b'stale replacement')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.resolve()

    def test_changed_provenance_bytes_are_rejected(self):
        (self.root / 'player.contract').write_bytes(b'changed provenance')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.resolve()

    def test_missing_derivative_does_not_fall_back(self):
        self.entry['profile'] = 'NATIVE_DEVICE'
        self.write()
        with self.assertRaisesRegex(ValueError, 'Expected one'):
            self.resolve()

    def test_explicit_missing_manifest_is_rejected(self):
        self.manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            self.resolve()

    def test_unconfigured_resolver_does_not_invent_a_path(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(FileNotFoundError) as missing_root:
                resolver.reference_paths(reference_root=self.root)
            with self.assertRaises(FileNotFoundError) as missing_all:
                resolver.reference_paths()
        for raised in (missing_root, missing_all):
            message = str(raised.exception)
            self.assertIn('BDB_SKELETON_REFERENCE', message)
            for banned in ('B:\\', '/mnt/tank', '10.15.', 'Brains'):
                self.assertNotIn(banned, message)

    def test_reference_root_manifest_resolves(self):
        placed = self.root / resolver.MANIFEST_FILENAME
        placed.write_text(self.manifest.read_text(encoding='utf-8'), encoding='utf-8')
        with patch.dict('os.environ', {}, clear=True):
            resolved = resolver.reference_paths('NATIVE_PLAYER', reference_root=self.root)
        self.assertEqual(resolved, (self.root / 'player.fbx', self.root / 'player.contract'))

    def test_env_manifest_resolves_without_a_root(self):
        with patch.dict('os.environ', {'BDB_SKELETON_REFERENCE': str(self.manifest)}, clear=True):
            resolved = resolver.reference_paths('NATIVE_PLAYER')
        self.assertEqual(resolved, (self.root / 'player.fbx', self.root / 'player.contract'))


if __name__ == '__main__':
    unittest.main()
