"""Build the eight native blocks of a lossless SciIce column and average over SO(3)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
from threading import Event
import time

import numpy as np

from staged_column import ROOT, promote, saved_layer
from average import native_order_limit
from average_order import average_order
from refinement import available_ram, so3_ram
from run import acquire_gpu, gpu_processes, write


SECTORS = [(s, p) for s in (1, 2, 3, 0) for p in (1, 0)]


def solve(plan, output, cpu_only, cpu_threads, host_threads, average_threads, cuda_chart=False, packet=32,
          chart_save=128):
    stages = plan["stages"]
    nr, nt = plan["nr"], plan["nt"]
    order_avg = plan["contraction_order"]
    if (not stages or stages[-1][1] != nr or nt <= 0 or nt % 2
            or any(l <= prev_l or stop <= prev_stop
                   for (l, stop), (prev_l, prev_stop) in zip(stages, [[0, 0]] + stages))
            or plan["radial_grid"] != "midpoint" or plan["angles"] < 2
            or not 1 <= order_avg <= stages[-1][0]
            or any(not np.isfinite(plan[k]) or plan[k] <= 0
                   for k in ("ka", "index", "aspect", "wavelength"))):
        raise ValueError("Invalid column plan or radial schedule")

    # The device chart makes a CUDA layer far cheaper than a CPU layer, so the
    # card takes every block instead of sharing them with a CPU worker.
    devices = ["cpu"] if cpu_only else (["cuda"] if cuda_chart else ["cpu", "cuda"])
    for name in ["compact_so3", *(f"iitm_hex_{d}" for d in devices)]:
        if not (ROOT / "build" / name).is_file():
            raise FileNotFoundError(f"Build {name} before starting")
    if order_avg > 256 and order_avg > native_order_limit(ROOT / "build/compact_so3"):
        raise ValueError("Contraction order exceeds the compiled SO(3) limit")

    folders = [output / f"L{l}-mid{nr}-{nt}" for l, _ in stages]
    for folder in folders:
        folder.mkdir(exist_ok=True)
    cancelled = Event()

    def advance(device, s, p, idx, done):
        order, stop = stages[idx]
        folder = folders[idx]
        path = folder / f"s{s}p{p}.bin"
        if idx and not path.exists():
            done = stages[idx - 1][1]
            promote(folders[idx - 1] / path.name, path, order, done, s)
        end = min(stop, done + (packet if device == "cuda" else 32))
        threads = str(cpu_threads if device == "cpu" else host_threads)
        env = dict(os.environ, IITM_FAST_LAYERS="1", IITM_LAYER_RULE="radial",
                   IITM_CHECKPOINT_EVERY="16", IITM_CUDA_3M_PRODUCTS="1",
                   IITM_CUDA_TF32_PRODUCTS="0", OMP_WAIT_POLICY="PASSIVE",
                   OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
        if device == "cuda" and cuda_chart:
            # One checkpoint per packet: the chart file continues the march exactly,
            # also into the next stage, whose order it extends.
            # Chart-only saves inside the process keep restart points without the T conversion.
            env.update(IITM_CUDA_CHART="1", IITM_CHECKPOINT_EVERY=str(packet),
                       IITM_CHART_SAVE_EVERY=str(chart_save))
            if idx:
                env["IITM_CHART_FROM"] = str(folders[idx - 1])
        elif device == "cuda" and s in (1, 2) and order >= 340:
            env.setdefault("IITM_CUDA_TILE", "512")
        command = [ROOT / "build" / f"iitm_hex_{device}",
                   *map(str, (plan["ka"], plan["index"], plan["aspect"], order, nr, nt, s, p)),
                   device, folder, str(end), "midpoint"]
        write(output / f"{device}.json", dict(phase="layers", sector=s, parity=p, order=order,
                                              checkpoint=done, through=end))
        begin = time.monotonic()
        with (folder / f"s{s}p{p}.{device}.log").open("a+b") as log:
            start = log.tell()
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode and device == "cuda" and not cuda_chart and "IITM_CUDA_TILE" not in env:
                log.seek(max(start, log.tell() - 2048))
                tail = log.read().lower()
                if b"alloc" in tail or b"out of memory" in tail:
                    env["IITM_CUDA_TILE"] = "256"
                    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            result.check_returncode()
        if saved_layer(path, plan, order, s, p, stop) != end:
            raise RuntimeError(f"Missing layer {end} of {path}")
        if idx and cuda_chart:
            # The next stage has its own chart now.
            for chart in folders[idx - 1].glob(f"s{s}p{p}.chart*"):
                chart.unlink()
        with (output / f"{device}-packets.csv").open("a") as log:
            log.write(f"{int(time.time())},{s},{p},{order},{done},{end},{time.monotonic()-begin:.4f}\n")

    def worker(device):
        pairs = SECTORS if cpu_only or device == "cuda" else [pair for pair in SECTORS if pair[0] in (3, 0)]
        while not cancelled.is_set():
            busy = False
            for s, p in pairs:
                with ExitStack() as locks:
                    lease = locks.enter_context((output / f"claim-s{s}p{p}.lock").open("a"))
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        busy = True
                        continue
                    for idx, (order, stop) in enumerate(stages):
                        done = saved_layer(folders[idx] / f"s{s}p{p}.bin", plan, order, s, p, stop)
                        if done < stop:
                            break
                    else:
                        continue
                    if device == "cuda":
                        slot = acquire_gpu()
                        if slot is None:
                            busy = True
                            continue
                        locks.enter_context(slot)
                        if gpu_processes():
                            busy = True
                            continue
                    advance(device, s, p, idx, done)
                    break
            else:
                if not busy:
                    return
                cancelled.wait(2)

    with ThreadPoolExecutor(len(devices)) as pool:
        futures = [pool.submit(worker, device) for device in devices]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            cancelled.set()

    ram = available_ram()
    while ram and ram < so3_ram(order_avg, True, True):
        write(output / "average.json", dict(phase="waiting_for_RAM"))
        time.sleep(20)
        ram = available_ram()
    angles = np.linspace(0, 180, plan["angles"])
    report = average_order(folders[-1], output / f"average-L{order_avg}", order_avg,
                           plan["wavelength"], average_threads, angles, resume_output=True)
    write(output / "complete.json", dict(report, physical_convergence="not independently established"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("ka200.json"))
    parser.add_argument("--resume", action="store_true", help="Continue a matching plan from disk")
    parser.add_argument("--cpu-only", action="store_true", help="Compute all eight blocks on CPU")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--host-threads", type=int, default=6, help="Host threads for the CUDA worker")
    parser.add_argument("--average-threads", type=int, default=12)
    parser.add_argument("--cuda-chart", action="store_true",
                        help="Lossless layers in an FP32 real chart on the card; the card takes all blocks")
    parser.add_argument("--packet", type=int, default=32,
                        help="Layers per CUDA process and shared-GPU lock (with --cuda-chart, 1200 runs each "
                             "stage in one process; --chart-save keeps the restart points)")
    parser.add_argument("--chart-save", type=int, default=128,
                        help="With --cuda-chart: layers between chart-only saves inside a CUDA process "
                             "(no T conversion, no T file); a restart continues from the last one. 0 = off")
    args = parser.parse_args()
    if min(args.cpu_threads, args.host_threads, args.average_threads, args.packet) < 1:
        parser.error("Thread counts and the packet length must be positive")
    if args.chart_save < 0:
        parser.error("--chart-save must not be negative")
    if args.cuda_chart and args.cpu_only:
        parser.error("--cuda-chart needs the card")
    plan = json.loads(args.plan.read_text())
    output = args.output.resolve()
    if not args.resume:
        output.mkdir(parents=True)
    with (output / "target.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "plan.json"
        if args.resume:
            if json.loads(manifest.read_text()) != plan:
                parser.error("The saved plan differs from the requested plan")
            if (output / "complete.json").exists():
                return
        else:
            write(manifest, plan)
        solve(plan, output, args.cpu_only, args.cpu_threads, args.host_threads, args.average_threads,
              args.cuda_chart, args.packet, args.chart_save)


if __name__ == "__main__":
    main()
