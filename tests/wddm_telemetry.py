"""Sample this process's local-video-memory budget on its CUDA adapter."""

import ctypes
import sys
import threading
from contextlib import ExitStack, contextmanager
from uuid import UUID


_GIB = 1024**3
_SYSTEM32 = 0x00000800


class _Luid(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_int32)]


class _VideoMemory(ctypes.Structure):
    _fields_ = [("budget", ctypes.c_uint64), ("usage", ctypes.c_uint64),
                ("available_for_reservation", ctypes.c_uint64), ("reservation", ctypes.c_uint64)]


def _guid(value):
    return (ctypes.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le)


def _method(interface, index, result, *parameters):
    table = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *parameters)(table[index])


@contextmanager
def _local_memory_query(device):
    if sys.platform != "win32":
        yield None
        return

    query = None
    with ExitStack() as release:
        try:
            cuda = ctypes.WinDLL("nvcuda.dll", winmode=_SYSTEM32)
            dxgi = ctypes.WinDLL("dxgi.dll", winmode=_SYSTEM32)
            luid, node_mask = _Luid(), ctypes.c_uint()
            if cuda.cuInit(0) or cuda.cuDeviceGetLuid(ctypes.byref(luid), ctypes.byref(node_mask), device) or not node_mask.value:
                raise OSError("CUDA adapter has no WDDM device LUID")
            node = (node_mask.value & -node_mask.value).bit_length() - 1

            factory = ctypes.c_void_p()
            factory_id = _guid("1bc6ea02-ef36-464f-bf0c-21ca39e5168a")  # IDXGIFactory4
            if dxgi.CreateDXGIFactory1(ctypes.byref(factory_id), ctypes.byref(factory)) < 0:
                raise OSError("DXGI factory unavailable")
            release.callback(_method(factory, 2, ctypes.c_ulong), factory)  # IUnknown::Release

            adapter = ctypes.c_void_p()
            adapter_id = _guid("645967a4-1392-4310-a798-8053ce3e93fd")  # IDXGIAdapter3
            by_luid = _method(factory, 26, ctypes.c_long, _Luid, ctypes.c_void_p, ctypes.c_void_p)
            if by_luid(factory, luid, ctypes.byref(adapter_id), ctypes.byref(adapter)) < 0:
                raise OSError("DXGI could not find the CUDA adapter")
            release.callback(_method(adapter, 2, ctypes.c_ulong), adapter)
            memory_info = _method(adapter, 14, ctypes.c_long, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)

            def query():
                memory = _VideoMemory()
                status = memory_info(adapter, node, 0, ctypes.byref(memory))  # LOCAL segment
                return (memory.budget, memory.usage) if status >= 0 and memory.budget else None
        except (AttributeError, OSError):
            pass
        yield query


@contextmanager
def watch_wddm_budget(device, interval=0.05):
    metrics = {"samples": 0}
    with _local_memory_query(device) as query:
        if query is None:
            yield metrics
            return

        def sample():
            info = query()
            if info is None:
                return
            budget, usage = info
            metrics["samples"] += 1
            metrics["min_budget_gib"] = min(metrics.get("min_budget_gib", float("inf")), budget / _GIB)
            metrics["peak_usage_gib"] = max(metrics.get("peak_usage_gib", 0), usage / _GIB)
            metrics["peak_budget_ratio"] = max(metrics.get("peak_budget_ratio", 0), usage / budget)

        stop = threading.Event()

        def poll():
            while not stop.wait(interval):
                sample()

        sample()
        worker = threading.Thread(target=poll, name="wddm-budget", daemon=True)
        worker.start()
        try:
            yield metrics
        finally:
            stop.set()
            worker.join()
            sample()
