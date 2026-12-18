import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from StatTools.analysis.dfa import dfa, dfa_worker
from StatTools.analysis.dpcca import dpcca, dpcca_worker
from StatTools.generators import generate_fbn

try:
    import cupy as cp

    if not cp.cuda.runtime.getDeviceCount():
        cp = None
except Exception as error:
    print("CUDA unavailable:", error)
    cp = None

cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
degree, step = cfg["degree"], cfg["step"]


def system_info():
    cpu = platform.processor() or platform.machine()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    code = hashlib.sha256()
    for path in [
        "analysis/dfa.py",
        "analysis/dpcca.py",
        "generators/kasdin_generator.py",
    ]:
        code.update((ROOT / "StatTools" / path).read_bytes().replace(b"\r\n", b"\n"))
    code.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    info = dict(
        cpu=cpu,
        threads=psutil.cpu_count(),
        ram=psutil.virtual_memory().total,
        os=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        config=cfg,
        timing="single_pass_sync",
        source=code.hexdigest(),
        gpu=None,
    )
    if cp is not None:
        rt = cp.cuda.runtime
        device = rt.getDeviceProperties(rt.getDevice())
        info.update(
            gpu=device["name"].decode(),
            vram=device["totalGlobalMem"],
            cupy=cp.__version__,
            cuda=rt.runtimeGetVersion(),
            driver=rt.driverGetVersion(),
        )
    return info


class DeviceArrays:
    # Let dpcca_worker keep its outputs on the GPU until the copy is timed.
    def __getattr__(self, name):
        return getattr(cp, name)

    def asnumpy(self, array):
        return array


device_arrays = DeviceArrays()


def measure(x, scales, backend, reference):
    row = dict(status="ok")
    if backend == "cpu":
        start = perf_counter()
        if len(x) == 1:
            result = (dfa(x[0], degree=degree, s_values=scales)[1],)
        else:
            result = dpcca(x, degree, step, scales)[:3]
        row["total_ms"] = (perf_counter() - start) * 1000
    else:
        stream = cp.cuda.get_current_stream()
        stream.synchronize()
        start = perf_counter()
        data = cp.asarray(x)
        stream.synchronize()
        uploaded = perf_counter()

        if len(x) == 1:
            output = (dfa_worker(0, data, degree, scales, xp=cp)[0][1],)
        else:
            output = dpcca_worker(scales, data, step, degree, xp=device_arrays)
        stream.synchronize()
        computed = perf_counter()
        result = tuple(cp.asnumpy(v) for v in output)
        stream.synchronize()
        end = perf_counter()

        row["total_ms"] = (end - start) * 1000
        row["h2d_ms"] = (uploaded - start) * 1000
        row["compute_ms"] = (computed - uploaded) * 1000
        row["d2h_ms"] = (end - computed) * 1000
        row["pool_mib"] = cp.get_default_memory_pool().total_bytes() / 2**20
        row["max_error"] = max(
            float(np.max(abs(a - b))) for a, b in zip(result, reference)
        )
        for a, b in zip(result, reference):
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-7, atol=1e-10):
                row["status"] = "mismatch"

    if not all(np.isfinite(v).all() for v in result):
        raise ValueError("Non-finite result")
    return row, result


def run_case(writer, file, x, scales):
    algo = "DFA" if len(x) == 1 else "DPCCA"
    case = dict(
        algorithm=algo,
        length=x.shape[1],
        signals=len(x),
        scales=str(scales),
        input_hash=hashlib.sha256(x).hexdigest(),
    )
    reference = None
    for backend in ["cpu", "cuda"] if cp is not None else ["cpu"]:
        print(algo, x.shape, backend, flush=True)
        if backend == "cuda":
            cp.get_default_memory_pool().free_all_blocks()
        for repeat in range(cfg["repeats"] + 1):
            try:
                row, values = measure(x, scales, backend, reference)
                if backend == "cpu":
                    reference = values
                if repeat == 0 and row["status"] == "ok":
                    continue
            except Exception as error:
                row = dict(status="error", detail=repr(error))
            writer.writerow(dict(case, backend=backend, repeat=repeat, **row))
            file.flush()
            if row["status"] != "ok":
                print(row, flush=True)
                return


info = system_info()
folder = HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
folder.mkdir(parents=True)
(folder / "system.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(folder, info["gpu"] or "CPU only")
fields = "algorithm length signals scales input_hash backend repeat total_ms h2d_ms compute_ms d2h_ms pool_mib max_error status detail".split()
with (folder / "results.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for n in cfg["lengths"]:
        scales = [s for s in cfg["scales"] if s <= n // 4]
        if not scales or min(scales) <= degree + 1 or min(scales) * step < 1:
            raise ValueError(f"Check config for length {n}")
        x = np.empty((max(cfg["signals"]), n))
        for i in range(len(x)):
            x[i] = generate_fbn(
                cfg["hurst"],
                n,
                method="kasdin",
                seed=cfg["seed"] + i,
                filter_coefficients_length=min(n, cfg["filter_coefficients_length"]),
            )[0]
        for count in [1] + cfg["signals"]:
            run_case(writer, file, x[:count], scales)
        del x
