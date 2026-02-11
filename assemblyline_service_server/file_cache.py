import logging
import os
import tempfile
import threading
import time

LOGGER = logging.getLogger('assemblyline.svc.file_cache')


class FileCache:
    """Local disk cache for files downloaded from the object store.

    Files are stored by SHA256 in a two-level directory structure
    (sha256[:2]/sha256) to avoid filesystem performance issues with
    too many files in one directory.

    Concurrency safety: Files are SHA256-addressed (content-addressable),
    so concurrent writes produce identical content. Atomic os.rename()
    from a temp file in the same directory prevents readers from seeing
    partial writes. On Unix, if a file is deleted while being read via
    an open fd, the inode stays alive until the fd is closed.
    """

    def __init__(self):
        self.enabled = os.environ.get('FILE_CACHE_ENABLED', 'true').lower() == 'true'
        self.cache_dir = os.environ.get('FILE_CACHE_DIR', '/var/cache/assemblyline/files')
        self.ttl = int(os.environ.get('FILE_CACHE_TTL', '3600'))
        self.max_size_mb = int(os.environ.get('FILE_CACHE_MAX_SIZE_MB', '0'))
        self.cleanup_interval = int(os.environ.get('FILE_CACHE_CLEANUP_INTERVAL', '300'))

        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._start_cleanup_thread()
            LOGGER.info("File cache enabled: dir=%s ttl=%ds max_size=%sMB cleanup_interval=%ds",
                        self.cache_dir, self.ttl,
                        self.max_size_mb if self.max_size_mb else 'unlimited',
                        self.cleanup_interval)
        else:
            LOGGER.info("File cache disabled")

    def _cache_path(self, sha256: str) -> str:
        return os.path.join(self.cache_dir, sha256[:2], sha256)

    def get(self, sha256: str) -> str | None:
        """Return path to cached file if it exists and is within TTL.

        Touches mtime on access to implement "time since last access" semantics.
        Returns None on miss or if cache is disabled.
        """
        if not self.enabled:
            return None

        path = self._cache_path(sha256)
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            LOGGER.debug("Cache MISS: %s", sha256)
            return None

        age = time.time() - stat.st_mtime
        if age > self.ttl:
            LOGGER.debug("Cache EXPIRED: %s (age=%.0fs)", sha256, age)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            return None

        # Touch mtime to extend TTL from last access
        try:
            os.utime(path, None)
        except FileNotFoundError:
            return None

        LOGGER.debug("Cache HIT: %s", sha256)
        return path

    def put_from_download(self, sha256: str, filestore) -> str | None:
        """Download file from filestore into cache using atomic write.

        Returns cache path on success, None on failure.
        """
        if not self.enabled:
            return None

        path = self._cache_path(sha256)
        subdir = os.path.dirname(path)
        os.makedirs(subdir, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(prefix='.tmp_', dir=subdir)
        try:
            os.close(fd)
            filestore.download(sha256, tmp_path)
            os.rename(tmp_path, path)
            LOGGER.debug("Cache STORED: %s", sha256)
            return path
        except Exception:
            # Clean up temp file on any failure
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            raise

    def _start_cleanup_thread(self):
        thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        thread.start()

    def _cleanup_loop(self):
        while True:
            time.sleep(self.cleanup_interval)
            try:
                self._cleanup()
            except Exception:
                LOGGER.exception("Error during cache cleanup")

    def _cleanup(self):
        """Remove expired files and enforce max cache size."""
        now = time.time()
        entries = []  # (path, mtime, size)
        removed_count = 0

        for subdir_name in os.listdir(self.cache_dir):
            subdir = os.path.join(self.cache_dir, subdir_name)
            if not os.path.isdir(subdir):
                continue

            for filename in os.listdir(subdir):
                filepath = os.path.join(subdir, filename)

                try:
                    stat = os.stat(filepath)
                except FileNotFoundError:
                    continue

                # Clean up orphaned temp files older than 10 minutes
                if filename.startswith('.tmp_'):
                    if now - stat.st_mtime > 600:
                        try:
                            os.unlink(filepath)
                            removed_count += 1
                        except FileNotFoundError:
                            pass
                    continue

                age = now - stat.st_mtime
                if age > self.ttl:
                    try:
                        os.unlink(filepath)
                        removed_count += 1
                    except FileNotFoundError:
                        pass
                else:
                    entries.append((filepath, stat.st_mtime, stat.st_size))

        # Enforce max cache size by evicting oldest first
        if self.max_size_mb > 0:
            max_bytes = self.max_size_mb * 1024 * 1024
            total_size = sum(e[2] for e in entries)

            if total_size > max_bytes:
                # Sort by mtime ascending (oldest first)
                entries.sort(key=lambda e: e[1])
                for filepath, _, size in entries:
                    if total_size <= max_bytes:
                        break
                    try:
                        os.unlink(filepath)
                        total_size -= size
                        removed_count += 1
                    except FileNotFoundError:
                        total_size -= size

        if removed_count:
            LOGGER.info("Cache cleanup: removed %d files", removed_count)
