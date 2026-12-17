"""Opt-in overview-camera recording; no simulator or legacy-demo imports."""

import json
import os
from pathlib import Path
import re
import select
import stat
import subprocess
import time
from numbers import Integral

import numpy as np


class _RecordingError(RuntimeError):
    pass


class OverviewRecording:
    FPS = 10
    SAMPLE_TICKS = 6
    WRITE_TIMEOUT = 2.0

    def __init__(self, output: Path, run_id: str):
        self.run_id = run_id
        self.status = "idle"
        self.error = None
        self.count = 0
        self.frame_ticks = []
        self.target = Path(output).absolute() / str(run_id) / "overview.mp4"
        self.temporary = None
        self._output = Path(output).absolute()
        self._process = None
        self._run_fd = None
        self._pending_fd = None
        self._pending_identity = None
        self._width = None
        self._height = None
        self._last_seen = None
        self._reason = None
        self._task_success = False
        self._renamed = False
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
            self._fail(_RecordingError("invalid run_id"))

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    @staticmethod
    def _directory(path, create=False):
        """Walk from root with O_NOFOLLOW, including existing output ancestors."""
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(path.anchor, flags)
        try:
            for part in path.parts[1:]:
                if part == "..":
                    raise _RecordingError("parent traversal is forbidden")
                if create:
                    try:
                        os.mkdir(part, mode=0o755, dir_fd=fd)
                    except FileExistsError:
                        pass
                next_fd = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            return fd
        except Exception:
            os.close(fd)
            raise

    def _assert_run_path(self):
        fd = self._directory(self.target.parent)
        try:
            actual, owned = os.fstat(fd), os.fstat(self._run_fd)
            if (actual.st_dev, actual.st_ino) != (owned.st_dev, owned.st_ino):
                raise _RecordingError("recording directory was replaced")
        finally:
            os.close(fd)

    def _pending_stat(self):
        info = os.stat("overview.pending.mp4", dir_fd=self._run_fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != self._pending_identity:
            raise _RecordingError("pending video was replaced")
        return info

    def _start(self, width, height):
        import imageio_ffmpeg

        output_fd = self._directory(self._output, create=True)
        try:
            # Never reuse an existing run, even if it is empty or a symlink.
            os.mkdir(self.run_id, mode=0o755, dir_fd=output_fd)
            self._run_fd = os.open(self.run_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=output_fd)
        finally:
            os.close(output_fd)
        self._pending_fd = os.open(
            "overview.pending.mp4", os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644, dir_fd=self._run_fd,
        )
        info = os.fstat(self._pending_fd)
        self._pending_identity = (info.st_dev, info.st_ino)
        self.temporary = self.target.parent / "overview.pending.mp4"
        self._width, self._height = width, height
        # Pass an owned descriptor, not a traversable output pathname, to FFmpeg.
        self._process = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(self.FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-threads", "2", "-preset", "ultrafast",
            "-crf", "18", "-movflags", "+faststart", "-f", "mp4",
            f"/proc/self/fd/{self._pending_fd}",
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            bufsize=0, pass_fds=(self._pending_fd,))
        os.set_blocking(self._process.stdin.fileno(), False)
        self.status = "recording"

    def _write(self, frame):
        fd = self._process.stdin.fileno()
        data = memoryview(np.ascontiguousarray(frame)).cast("B")
        deadline = time.monotonic() + self.WRITE_TIMEOUT
        while data:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                raise _RecordingError("ffmpeg_write_timeout")
            try:
                written = os.write(fd, data)
            except BlockingIOError:
                continue
            if written <= 0:
                raise _RecordingError("ffmpeg pipe closed")
            data = data[written:]

    def append(self, frame, tick: int, final=False) -> bool:
        if self.status not in ("idle", "recording"):
            return False
        try:
            if not isinstance(tick, Integral) or isinstance(tick, bool) or tick < 0:
                raise _RecordingError("tick must be a nonnegative integer")
            tick = int(tick)
            if self._last_seen is not None and tick < self._last_seen:
                raise _RecordingError("tick moved backwards")
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise _RecordingError("frame must be RGB uint8 HWC")
            height, width = frame.shape[:2]
            if not width or not height or width % 2 or height % 2:
                raise _RecordingError("yuv420p requires positive even dimensions")
            if self._width is not None and (width, height) != (self._width, self._height):
                raise _RecordingError("frame dimensions changed")
            self._last_seen = tick
            if self.count:
                self._assert_run_path()
                self._pending_stat()
                last = self.frame_ticks[-1]
                if tick == last or (not final and tick < last + self.SAMPLE_TICKS):
                    return False
            else:
                self._start(width, height)
            self._write(frame)
            self.frame_ticks.append(tick)
            self.count += 1
            return True
        except Exception as exc:
            self._fail(exc)
            return False

    def _rename_video(self):
        # A same-directory hard link publishes atomically without NAS renameat2 support.
        try:
            os.link("overview.pending.mp4", "overview.mp4", src_dir_fd=self._run_fd,
                    dst_dir_fd=self._run_fd, follow_symlinks=False)
        except FileExistsError as error:
            raise _RecordingError("target already exists") from error
        self._renamed = True
        os.unlink("overview.pending.mp4", dir_fd=self._run_fd)
        self.temporary = None

    def finish(self, reason="complete", task_success=False) -> bool:
        if self.ready:
            return True
        if self.status != "recording" or not self.count:
            return False
        self.status = "finalizing"
        self._reason = str(reason)
        self._task_success = bool(task_success)
        try:
            self._process.stdin.close()
            if self._process.wait(timeout=10) != 0:
                raise _RecordingError("ffmpeg encoding failed")
            self._assert_run_path()
            if self._pending_stat().st_size <= 0:
                raise _RecordingError("ffmpeg produced an empty video")
            self._rename_video()
            snapshot = self.snapshot()
            metadata = {key: snapshot[key] for key in (
                "fps", "width", "height", "frame_count", "frame_ticks", "run_id",
                "start_tick", "end_tick", "reason", "task_success", "partial",
            )}
            metadata["camera"] = "overview"
            # Readiness is only set after the metadata file has closed successfully.
            fd = os.open("metadata.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o644, dir_fd=self._run_fd)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._assert_run_path()
            self.status = "ready"
            self._close_files()
            return True
        except Exception as exc:
            self._fail(exc)
            return False

    def snapshot(self) -> dict:
        return {
            "status": self.status, "error": self.error, "frame_count": self.count,
            "frame_ticks": list(self.frame_ticks), "fps": self.FPS, "run_id": self.run_id,
            "video_ready": self.ready,
            "partial": bool(self.count and (self.frame_ticks[0] > 0 or
                            (self._reason is not None and self._reason != "complete"))),
            "start_tick": self.frame_ticks[0] if self.count else None,
            "end_tick": self.frame_ticks[-1] if self.count else None,
            "width": self._width if self.count else None,
            "height": self._height if self.count else None,
            "reason": self._reason, "task_success": self._task_success,
        }

    def _close_files(self):
        for name in ("_pending_fd", "_run_fd"):
            fd = getattr(self, name)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, name, None)

    def _fail(self, exc):
        self.status = "error"
        # Exception filenames/FFmpeg argv must not leak absolute paths to HTTP.
        self.error = str(exc) if isinstance(exc, _RecordingError) else type(exc).__name__
        process = self._process
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                if process.stdin is not None and not process.stdin.closed:
                    process.stdin.close()
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=1)
                except Exception:
                    pass
        if self._run_fd is not None and self._pending_identity is not None and not self._renamed:
            try:
                self._pending_stat()
                os.unlink("overview.pending.mp4", dir_fd=self._run_fd)
            except Exception:
                pass
        self._close_files()

    def __del__(self):
        if getattr(self, "status", None) in ("recording", "finalizing"):
            self._fail(_RecordingError("recording abandoned without finish"))
