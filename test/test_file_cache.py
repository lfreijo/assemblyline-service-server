import os
import time
from unittest.mock import MagicMock, patch

import pytest

from assemblyline.filestore import FileStoreException


@pytest.fixture(autouse=True)
def cache_env(tmp_path):
    """Set up environment variables for FileCache and yield the cache dir."""
    env = {
        'FILE_CACHE_ENABLED': 'true',
        'FILE_CACHE_DIR': str(tmp_path / 'cache'),
        'FILE_CACHE_TTL': '10',
        'FILE_CACHE_MAX_SIZE_MB': '0',
        'FILE_CACHE_CLEANUP_INTERVAL': '9999',  # Don't auto-run during tests
    }
    with patch.dict(os.environ, env):
        yield tmp_path / 'cache'


def _make_cache(extra_env=None):
    """Create a fresh FileCache with optional env overrides."""
    if extra_env:
        with patch.dict(os.environ, extra_env):
            from assemblyline_service_server.file_cache import FileCache
            return FileCache()
    from assemblyline_service_server.file_cache import FileCache
    return FileCache()


class TestGet:
    def test_miss_returns_none(self, cache_env):
        cache = _make_cache()
        assert cache.get('aabbcc1234567890' * 4) is None

    def test_hit_returns_path(self, cache_env):
        cache = _make_cache()
        sha = 'aa' + 'bb' * 31
        # Manually place a file
        subdir = cache_env / sha[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        filepath = subdir / sha
        filepath.write_bytes(b'hello')

        result = cache.get(sha)
        assert result is not None
        assert os.path.basename(result) == sha

    def test_get_refreshes_mtime(self, cache_env):
        cache = _make_cache()
        sha = 'aa' + 'cc' * 31
        subdir = cache_env / sha[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        filepath = subdir / sha
        filepath.write_bytes(b'data')

        # Set mtime to 5 seconds ago
        old_time = time.time() - 5
        os.utime(str(filepath), (old_time, old_time))

        cache.get(sha)
        new_mtime = os.stat(str(filepath)).st_mtime
        assert new_mtime > old_time

    def test_expired_file_returns_none(self, cache_env):
        cache = _make_cache()
        sha = 'bb' + 'dd' * 31
        subdir = cache_env / sha[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        filepath = subdir / sha
        filepath.write_bytes(b'old')

        # Set mtime to well past TTL (10s)
        old_time = time.time() - 20
        os.utime(str(filepath), (old_time, old_time))

        assert cache.get(sha) is None
        assert not filepath.exists()

    def test_disabled_cache_returns_none(self, cache_env):
        cache = _make_cache({'FILE_CACHE_ENABLED': 'false'})
        assert cache.get('aa' + 'bb' * 31) is None


class TestPutFromDownload:
    def test_downloads_and_caches(self, cache_env):
        cache = _make_cache()
        sha = 'cc' + 'dd' * 31
        file_content = b'malware sample bytes'

        filestore = MagicMock()
        filestore.download.side_effect = lambda s, path: open(path, 'wb').write(file_content)

        result = cache.put_from_download(sha, filestore)
        assert result is not None
        assert os.path.isfile(result)
        with open(result, 'rb') as f:
            assert f.read() == file_content

        filestore.download.assert_called_once()
        call_args = filestore.download.call_args
        assert call_args[0][0] == sha
        # Second arg is the temp file path (atomic write), not the final path
        assert call_args[0][1].startswith(os.path.dirname(result))

    def test_atomic_write_no_partial_files(self, cache_env):
        cache = _make_cache()
        sha = 'dd' + 'ee' * 31
        expected_path = cache._cache_path(sha)

        filestore = MagicMock()
        filestore.download.side_effect = FileStoreException("not found")

        with pytest.raises(FileStoreException):
            cache.put_from_download(sha, filestore)

        # No file or temp file should remain
        assert not os.path.exists(expected_path)
        subdir = os.path.dirname(expected_path)
        if os.path.exists(subdir):
            remaining = os.listdir(subdir)
            assert not any(f.startswith('.tmp_') for f in remaining)

    def test_disabled_returns_none(self, cache_env):
        cache = _make_cache({'FILE_CACHE_ENABLED': 'false'})
        filestore = MagicMock()
        assert cache.put_from_download('aa' + 'bb' * 31, filestore) is None
        filestore.download.assert_not_called()

    def test_put_then_get_roundtrip(self, cache_env):
        cache = _make_cache()
        sha = 'ee' + 'ff' * 31
        content = b'test content'

        filestore = MagicMock()
        filestore.download.side_effect = lambda s, path: open(path, 'wb').write(content)

        cache.put_from_download(sha, filestore)

        path = cache.get(sha)
        assert path is not None
        with open(path, 'rb') as f:
            assert f.read() == content


class TestTwoLevelDirectory:
    def test_directory_structure(self, cache_env):
        cache = _make_cache()
        sha = 'ab' + 'cd' * 31
        content = b'structured'

        filestore = MagicMock()
        filestore.download.side_effect = lambda s, path: open(path, 'wb').write(content)

        result = cache.put_from_download(sha, filestore)
        assert result is not None

        # Verify two-level structure: cache_dir/ab/<full_sha>
        parts = result.split(os.sep)
        assert parts[-2] == 'ab'
        assert parts[-1] == sha


class TestCleanup:
    def test_removes_expired_files(self, cache_env):
        cache = _make_cache()

        # Create an expired file
        sha = 'aa' + '11' * 31
        subdir = cache_env / sha[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        filepath = subdir / sha
        filepath.write_bytes(b'expired')
        old_time = time.time() - 20
        os.utime(str(filepath), (old_time, old_time))

        # Create a fresh file
        sha2 = 'aa' + '22' * 31
        filepath2 = subdir / sha2
        filepath2.write_bytes(b'fresh')

        cache._cleanup()

        assert not filepath.exists()
        assert filepath2.exists()

    def test_enforces_max_size(self, cache_env):
        cache = _make_cache({'FILE_CACHE_MAX_SIZE_MB': '0'})
        # Override max_size_mb directly to test size eviction with small limit
        cache.max_size_mb = 1  # 1 MB

        subdir = cache_env / 'aa'
        subdir.mkdir(parents=True, exist_ok=True)

        # Create files that together exceed 1MB
        for i in range(3):
            sha = f'aa{i:062d}'
            filepath = subdir / sha
            filepath.write_bytes(b'x' * (400 * 1024))  # 400KB each = 1.2MB total
            # Stagger mtimes so eviction order is deterministic
            os.utime(str(filepath), (time.time() - (3 - i), time.time() - (3 - i)))

        cache._cleanup()

        remaining = [f for f in os.listdir(str(subdir)) if not f.startswith('.')]
        # Should have evicted at least 1 file to get under 1MB
        assert len(remaining) < 3

    def test_removes_orphaned_temp_files(self, cache_env):
        cache = _make_cache()

        subdir = cache_env / 'ff'
        subdir.mkdir(parents=True, exist_ok=True)

        # Old orphaned temp file (> 10 minutes)
        old_tmp = subdir / '.tmp_orphaned'
        old_tmp.write_bytes(b'orphan')
        old_time = time.time() - 700
        os.utime(str(old_tmp), (old_time, old_time))

        # Recent temp file (should NOT be removed)
        new_tmp = subdir / '.tmp_recent'
        new_tmp.write_bytes(b'recent')

        cache._cleanup()

        assert not old_tmp.exists()
        assert new_tmp.exists()


class TestDiskErrors:
    def test_get_handles_permission_error(self, cache_env):
        cache = _make_cache()
        sha = 'aa' + 'bb' * 31
        subdir = cache_env / sha[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        filepath = subdir / sha
        filepath.write_bytes(b'data')

        with patch('os.stat', side_effect=PermissionError("denied")):
            # Should not crash; PermissionError is not FileNotFoundError
            # so it will propagate — this tests that it doesn't silently corrupt
            with pytest.raises(PermissionError):
                cache.get(sha)

    def test_put_handles_makedirs_error(self, cache_env):
        cache = _make_cache()
        sha = 'aa' + 'bb' * 31

        filestore = MagicMock()
        with patch('os.makedirs', side_effect=PermissionError("denied")):
            with pytest.raises(PermissionError):
                cache.put_from_download(sha, filestore)
