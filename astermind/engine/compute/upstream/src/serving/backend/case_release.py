"""Linux change detection for one verified local vLLM release during startup.

The descriptor belongs to a disposable CPU fork server. Children inherit the
same event queue and only poll it, so one change invalidates every reader.
"""
import ctypes
import os
from pathlib import Path
import select
import sys


class ReleaseWatch:
    def __init__(self, root, fd):
        self.root = root
        self.fd = fd
        self.device_inode = self._identity()

    def _identity(self):
        st = self.root.stat()
        return st.st_dev, st.st_ino

    def check(self, root):
        # Never read from the queue. Write, rename, unmount, overflow, and
        # descriptor errors all invalidate this case, including after fork.
        poller = select.poll()
        poller.register(self.fd, select.POLLIN)
        if root != self.root or self._identity() != self.device_inode or poller.poll(0):
            raise RuntimeError("vLLM source changed during case startup")

    def close(self):
        os.close(self.fd)


def watch_release(root: Path):
    """Decline sharing if the tree cannot be completely watched."""
    if sys.platform != "linux":
        return None
    fd = -1
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            return None
        watch = ReleaseWatch(root, fd)
        # MODIFY | ATTRIB | CLOSE_WRITE | MOVED_FROM/TO | CREATE | DELETE
        # | DELETE_SELF | MOVE_SELF | DONT_FOLLOW
        changes = 0x002 | 0x004 | 0x008 | 0x040 | 0x080 | 0x100 | 0x200 | 0x400 | 0x800 | 0x02000000
        stack = [root]
        while stack:
            path = stack.pop()
            if path.is_symlink() or libc.inotify_add_watch(fd, os.fsencode(path), changes) < 0:
                return None
            if path.is_dir():
                stack.extend(path.iterdir())
            elif not path.is_file():
                return None
        watch.check(root)
        fd = -1
        return watch
    except (AttributeError, OSError):
        return None
    finally:
        if fd >= 0:
            os.close(fd)

