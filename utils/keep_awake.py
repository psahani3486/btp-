"""
Prevent the machine from sleeping during a long training run.

On Windows this calls SetThreadExecutionState with ES_CONTINUOUS |
ES_SYSTEM_REQUIRED, which asks the OS not to enter idle sleep while our process
is alive. The flag is automatically cleared when the process exits, so it needs
no cleanup and changes no system power settings. (It does not override a manual
lid-close sleep — keep the lid open / laptop plugged in for very long runs.)

No-op on non-Windows platforms.
"""

import sys


def keep_awake():
    """Ask the OS to stay awake for the lifetime of this process. Returns True
    if the request was applied."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        )
        return True
    except Exception as e:
        # Non-fatal: worst case the machine may sleep. We surface it, not hide it.
        print(f"[keep_awake] could not set execution state: {e}")
        return False
