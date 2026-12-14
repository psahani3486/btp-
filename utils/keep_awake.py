"""Windows power-management helper to keep the system awake during long training runs."""

import sys

def keep_awake():
    """Prevent Windows system sleep during training via `SetThreadExecutionState`."""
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

        print(f"[keep_awake] could not set execution state: {e}")
        return False
