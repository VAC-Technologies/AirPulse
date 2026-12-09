"""Single-machine cross-process advisory file locking for AirPulse CLI runners."""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - exercised on POSIX hosts
    import fcntl

logger = logging.getLogger(__name__)


class ProcessLockError(RuntimeError):
    """Raised when a cross-process lock is actively held by another process."""


_WIN_LOCK_OFFSET = 1_048_576


def _lock_fd(fd: int) -> None:
    if os.name == "nt":
        # Lock a fixed high sentinel byte so byte-0 JSON metadata remains readable.
        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:  # pragma: no cover - POSIX branch
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:  # pragma: no cover - POSIX branch
        fcntl.flock(fd, fcntl.LOCK_UN)


def _read_lock_metadata(lock_path: Path) -> dict[str, Any] | None:
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


class CrossProcessLock:
    """Non-destructive advisory file lock preventing concurrent overlapping runs.

    Relies on OS kernel advisory locks (`msvcrt.locking` on Windows, `fcntl.flock`
    on POSIX) so active locks are never deleted and crashed processes automatically
    release their kernel lock upon descriptor teardown.
    """

    def __init__(
        self,
        lock_path: str | Path,
        *,
        operation: str = "airpulse_job",
        timeout_seconds: float = 0.0,
        poll_interval_seconds: float = 0.2,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.operation = operation
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._fd: int | None = None

    @property
    def is_acquired(self) -> bool:
        """Return True while this instance holds the OS file lock."""
        return self._fd is not None

    def acquire(self) -> "CrossProcessLock":
        """Acquire the advisory lock, raising ProcessLockError if held past timeout."""
        if self._fd is not None:
            return self

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout_seconds

        while True:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                _lock_fd(fd)
            except OSError as exc:
                os.close(fd)
                if time.monotonic() < deadline:
                    time.sleep(self.poll_interval_seconds)
                    continue
                holder = _read_lock_metadata(self.lock_path)
                holder_desc = (
                    f" (held by pid={holder.get('pid')}, operation={holder.get('operation')}, "
                    f"started_at={holder.get('started_at_utc')})"
                    if holder
                    else ""
                )
                raise ProcessLockError(
                    f"Could not acquire lock {self.lock_path} for {self.operation}{holder_desc}."
                ) from exc

            # Lock succeeded (including stale file left by a terminated process).
            metadata = {
                "pid": os.getpid(),
                "operation": self.operation,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            payload = (json.dumps(metadata, sort_keys=True) + "\n").encode("utf-8")
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, payload)
                os.fsync(fd)
            except Exception:
                try:
                    _unlock_fd(fd)
                except OSError:
                    pass
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
            self._fd = fd
            return self

    def release(self) -> None:
        """Release the OS advisory lock while keeping the lock file persistent."""
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            _unlock_fd(fd)
        except OSError as exc:  # pragma: no cover - defensive cleanup
            logger.warning("Failed to unlock %s: %s", self.lock_path, exc)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "CrossProcessLock":
        return self.acquire()

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.release()
