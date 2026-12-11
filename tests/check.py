"""Small regressions for mirror-sector projection, checkpoint resume and compact SO(3)."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import numpy as np

here = Path(os.environ.get("IITM_TEST_BIN", Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import average as so3
import size_series as series
from types import SimpleNamespace


def sector(folder, sector, parity, stop, split, full_q=False, fast=False, aspect=1.6495721976846451,
           order=12, dense_shells=False):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if fast:
        env["IITM_FAST_LAYERS"] = "1"
        env["IITM_RHS_TILE"] = "3"  # Exercise short final tiles and both checkpoint charts.
    else:
        env.pop("IITM_FAST_LAYERS", None)
    if dense_shells:
        env["IITM_DENSE_SHELLS"] = "1"
    else:
        env.pop("IITM_DENSE_SHELLS", None)
    if full_q:
        env["IITM_FULL_Q"] = "1"
    else:
        env.pop("IITM_FULL_Q", None)
    if split:
        env.pop("IITM_FULL_SECTORS", None)
    else:
        env["IITM_FULL_SECTORS"] = "1"
    subprocess.run(
        [
            here / "iitm_hex_cpu",
            "6",
            "1.3116",
            str(aspect),
            str(order),
            "24",
            "64",
            str(sector),
            str(parity),
            "cpu",
            folder,
            str(stop),
            "fitted",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    with (folder / f"s{sector}p{parity}.bin").open("rb") as f:
        f.readline()
        if int(f.readline()) != stop:
            raise ValueError("unexpected checkpoint layer")
        return np.fromfile(f, np.complex128)


def quadrature_support(folder):
    # Reference trace and azimuth-changing coefficient from the unpruned quadrature.
    cases = [
        (0.25, 10, -4.688413606821902 + 2.624343861554458j, -0.031971033992149 - 0.031771287397299j),
        (4.0, 4, -5.765165625194506 + 3.038944404435864j, -0.001829603398361 - 0.004053949609966j),
    ]
    for aspect, col, trace, coupling in cases:
        data = sector(folder / f"aspect-{aspect}", 1, 1, 24, True, fast=True, aspect=aspect)
        n = int(np.sqrt(data.size))
        block = data.reshape((n, n), order="F")
        np.testing.assert_allclose([block.trace(), block[1, col]], [trace, coupling], rtol=1e-10, atol=1e-13)


def reduced_shell_error(folder):
    worst = 0.
    for s, aspect in ((0, 0.4), (1, 1.6495721976846451)):
        ref = sector(folder / f"dense-{s}", s, 1, 24, True, fast=True, aspect=aspect, order=40, dense_shells=True)
        if s == 1:
            # This unsplit block is large enough to solve for the radial response.
            # Cross-check its dense FP64 result against the independent complex solver.
            direct = sector(folder / "complex-radial", s, 1, 24, True, aspect=aspect, order=40)
            np.testing.assert_array_less(np.linalg.norm(direct - ref), 1e-10 * np.linalg.norm(direct))
        dst = folder / f"reduced-{s}"
        sector(dst, s, 1, 16, True, fast=True, aspect=aspect, order=40)
        actual = sector(dst, s, 1, 24, True, fast=True, aspect=aspect, order=40)
        worst = max(worst, np.linalg.norm(actual - ref) / np.linalg.norm(ref))
    return worst


def mirror_error(folder):
    worst = 0.0
    for s in range(4):
        for p in (0, 1):
            ref = sector(folder / "plain", s, p, 24, False, full_q=True)
            split = sector(folder / "split", s, p, 24, True)
            sector(folder / "resume", s, p, 8, False, full_q=True)
            resumed = sector(folder / "resume", s, p, 24, True)
            sector(folder / "standing", s, p, 8, True, fast=True)
            standing = sector(folder / "standing", s, p, 24, True, fast=True)
            for block in (split, resumed, standing):
                worst = max(worst, np.linalg.norm(block - ref) / np.linalg.norm(ref))
    return worst


def handoff_error(folder):
    # A mixed-precision checkpoint can slightly violate lossless unitarity.
    # Both continuations must preserve exactly the same incoming complex field.
    source = folder / "handoff-input"
    sector(source, 1, 0, 8, True)
    checkpoint = source / "s1p0.bin"
    with checkpoint.open("rb") as stream:
        header = stream.readline() + stream.readline()
        values = np.fromfile(stream, np.complex128)
    values[0] += 3e-5 + 2e-5j
    results = []
    for name, fast in (("complex", False), ("standing", True)):
        dest = folder / ("handoff-" + name)
        dest.mkdir()
        with (dest / checkpoint.name).open("wb") as stream:
            stream.write(header)
            values.tofile(stream)
        results.append(sector(dest, 1, 0, 16, True, fast=fast))
    return np.linalg.norm(results[0] - results[1]) / np.linalg.norm(results[0])


def compact_error(folder):
    order = 7
    az = np.array([m % 6 for l in range(1, order + 1) for m in range(-l, l + 1)])
    local = np.array([np.sum(az[:i] == value) for i, value in enumerate(az)])
    full = np.zeros((2, len(az), 2, len(az)), complex, order="F")
    compact = np.zeros((2, max(local) + 1, 2, len(az)), complex, order="F")
    rng = np.random.default_rng(42)
    for j in range(len(az)):
        for i in np.flatnonzero(az == az[j]):
            block = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            full[:, i, :, j] = compact[:, local[i], :, j] = block
    angles = np.linspace(0, np.pi, 19)
    angles.tofile(folder / "theta")
    result = []
    for matrix, flags in ((full, []), (compact, ["compact"])):
        matrix.ravel(order="F").tofile(folder / "matrix")
        subprocess.run(
            [
                here / "compact_so3",
                str(order),
                str(len(angles)),
                folder / "matrix",
                folder / "theta",
                folder / "result",
                "6",
                *flags,
            ],
            env=dict(os.environ, OMP_NUM_THREADS="2"),
            check=True,
        )
        result.append(np.fromfile(folder / "result"))
    return np.max(abs(result[0] - result[1]))


def check_native_average(folder):
    binary = here / "compact_so3"
    assert so3.supports_native_blocks(binary)
    plain = folder / "plain"
    angles = np.linspace(0, 180, 19)
    def evaluate():
        diagnostics = {}
        csca = so3.average(plain, .532, binary, 2, angles, diagnostics)
        with np.load(plain / "mueller.npz") as result:
            return result["mueller_um2_per_sr"], [csca, *diagnostics.values()]
    with patch.object(so3, "supports_native_blocks", return_value=False):
        reference, reference_diagnostics = evaluate()
    native, diagnostics = evaluate()
    np.testing.assert_array_equal(native, reference)
    np.testing.assert_allclose(diagnostics, reference_diagnostics, rtol=2e-13, atol=1e-14)


def check_accuracy_cli(folder):
    import json
    import run
    from refinement import adaptive_grids
    options = dict(min_grid=[78, 312, 600], max_grids=4)
    grids = list(adaptive_grids(2, options))
    assert grids[0] == (78, 312, 600) and len(grids) == 4
    assert all(all(b > a for a,b in zip(left,right)) and right[2] % 2 == 0
               for left,right in zip(grids,grids[1:]))
    angles = np.linspace(0, 180, 1801)
    def matrix(value):
        data = np.ones((len(angles), 7))
        data[:,0], data[:,2], data[:,3] = angles, value, .8
        return data
    # A failed comparison in the middle must reset the strict success count.
    output = folder / "adaptive-status"
    args = ["-o", str(output), "-k", "2", "-e", "1", "--strict", "-d", "cpu"]
    samples = [matrix(v) for v in (0., .001, .2, .201, .202)]
    with patch.object(run, "run_case", side_effect=samples):
        assert run.main(args + ["--max-grids","5"], auto_default=True) == 0
    status = json.loads((output/"status.json").read_text())
    assert len(status["cases"]) == 5 and status["passed_comparisons"] == 2
    with patch.object(run, "run_case", side_effect=samples):
        assert run.main(args + ["--max-grids","4"], auto_default=True) == 2
    status = json.loads((output/"status.json").read_text())
    assert status["stage"] == "convergence_open" and status["reason"] == "grid_count_limit"
    assert status["passed_comparisons"] == 1
    zero = matrix(0)
    zero[:,3] = zero[:,1]
    assert run.difference(zero,zero)["relative_LDR_180"] == 0.
    assert run.difference(samples[0],zero)["relative_LDR_180"] is None


def check_series_grid_choice(folder):
    cases = series.grids(26.)
    previous = [dict(node=n, ka_eq=26., L=cases[-1][0], state="average_checked_1pct",
                     max_mueller_delta_pct=.4, relative_LDR_delta_pct=.3) for n in (1,2)]
    def select(started=False):
        return series.starting_grids(cases, previous, started, 46, True, folder)
    assert select() == cases
    for row in previous:
        cache = folder/f"node-{row['node']:03d}"/'L{}-r{}-t{}'.format(*cases[0])/'series_average.json'
        cache.parent.mkdir(parents=True,exist_ok=True)
        cache.write_text("{}")
    assert select() == cases[1:] and select(True) == cases
    previous[-1]['L']=cases[1][0]
    assert select() == cases


def check_series_restart(folder):
    # The first average may finish in the background. Retain its blocks until
    # both outputs are validated and do not launch a conditional third grid.
    cases = [(120, 10, 12), (121, 12, 14), (122, 14, 16)]
    options = SimpleNamespace(average_gib=46, native_blocks=True)
    row = dict(node=1, **series.physical(6.5))
    data = np.ones((1801, 7))
    data[:, 0] = np.linspace(0, 180, len(data))
    data[:, 3] = 0.8
    scheduled = []
    def solve(case, opts, node_dir, qualified, pool, pending):
        scheduled.append((pool is not None, pending is not None))
        dest = node_dir / 'L{}-r{}-t{}'.format(*case)
        dest.mkdir()
        (dest / 's0p0.bin').touch()
        np.savetxt(dest/'mueller.csv', data, delimiter=',', header='theta and elements')
        return pool.submit(data.copy) if pool is not None else data
    with patch.object(series, 'grids', return_value=cases), patch.object(series, 'available_ram', return_value=64*series.GIB), patch.object(series, 'run_case', side_effect=solve):
        series.run_node(folder, row, [], options, [])
        assert row['state'] == 'average_checked_1pct'
        assert (folder / 'node-001/L120-r10-t12/series_average.json').exists()
        assert not (folder / 'node-001/L120-r10-t12/s0p0.bin').exists()
        assert (folder / 'node-001/L121-r12-t14/s0p0.bin').exists()
        series.run_node(folder, row, [], options, [])
        assert scheduled == [(True, False), (False, True)]


def check_chart_selection(folder):
    source = folder / "chart-source"
    values = sector(source, 1, 0, 8, True, fast=True, order=16)
    n = int(np.sqrt(values.size))
    name = "s1p0.bin"
    with (source / name).open("rb") as stream:
        header = stream.readline() + stream.readline()
    # The same small physical perturbation can be benign in a propagating
    # channel and very large after balancing an evanescent channel.
    for entry, columns in ((0, n), (-1, 2*n)):
        seed = values.copy()
        seed[entry] += 4e-11
        outputs = []
        for force in (False, True):
            dest = folder / f"guard-{entry}-{force}"
            dest.mkdir()
            with (dest / name).open("wb") as stream:
                stream.write(header)
                seed.tofile(stream)
            env = dict(os.environ, IITM_FAST_LAYERS="1", IITM_CHECK_REAL_CHART="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            if force:
                env["IITM_COMPLEX_STANDING"] = "1"
            else:
                env.pop("IITM_COMPLEX_STANDING", None)
            log = subprocess.check_output(
                [here / "iitm_hex_cpu", "6", "1.3116", "1.6495721976846451", "16", "24", "64",
                 "1", "0", "cpu", dest, "16", "fitted"], env=env, stderr=subprocess.STDOUT, text=True)
            if not force:
                assert f"columns {columns}\n" in log
            with (dest / name).open("rb") as stream:
                stream.readline()
                stream.readline()
                outputs.append(np.fromfile(stream, np.complex128))
        if columns == 2*n:
            np.testing.assert_array_equal(*outputs)
        else:
            assert np.linalg.norm(outputs[0]-outputs[1]) < 1e-9 * np.linalg.norm(outputs[1])


def check_standing_restart(folder):
    # Capture an atomic intermediate checkpoint from a live CPU packet. Start
    # another process from this file and compare with the uninterrupted packet.
    for chart in ("ordinary", "complex", "checked"):
        base = folder / f"native-source-{chart}"
        resume = folder / f"native-resume-{chart}"
        resume.mkdir()
        order = 16 if chart == "checked" else 32
        seed = sector(base, 1, 0, 8, True, fast=True, order=order)
        checkpoint = "s1p0.bin"
        if chart == "checked":
            with (base / checkpoint).open("r+b") as stream:
                stream.readline()
                stream.readline()
                seed[0] += 4e-11
                seed.tofile(stream)
        os.link(base / checkpoint, resume / checkpoint)
        cmd = [str(here / "iitm_hex_cpu"), "6", "1.3116", "1.6495721976846451",
               str(order), "24", "64", "1", "0", "cpu"]
        env = dict(os.environ, IITM_FAST_LAYERS="1", IITM_STANDING_PACKET="1",
                   IITM_CHECKPOINT_EVERY="8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("IITM_COMPLEX_STANDING", None)
        if chart == "complex":
            env["IITM_COMPLEX_STANDING"] = "1"
        elif chart == "checked":
            env["IITM_CHECK_REAL_CHART"] = "1"
        # Block the final portable write so the intermediate file stays visible
        # even if the machine completes all eight remaining layers immediately.
        fifo = resume / "s1p0.tmp"
        os.mkfifo(fifo)
        with subprocess.Popen([*cmd, resume, "24", "fitted"], env=env, stdout=subprocess.PIPE,
                              text=True) as worker:
            try:
                assert any(" layer 16/" in line for line in worker.stdout)
            finally:
                worker.terminate()
                worker.wait(timeout=10)
        fifo.unlink()
        subprocess.run([*cmd, base, "24", "fitted"], env=env, stdout=subprocess.DEVNULL, check=True)
        log = subprocess.check_output([*cmd, resume, "24", "fitted"], env=env, text=True)
        assert " layer 17/" in log and " layer 9/" not in log
        assert (base / checkpoint).read_bytes() == (resume / checkpoint).read_bytes()
        assert not (resume / "s1p0.standing").exists()


def check_grouped_material(folder):
    for group, parity in ((0, 0), (0, 1), (1, 0), (2, 1), (3, 0)):
        args = (group, parity, 24, True)
        with patch.dict(os.environ, IITM_MATERIAL_ASSEMBLY="pairs"):
            expected = sector(folder / f"pairs-{group}-{parity}", *args, fast=True, order=24)
        with patch.dict(os.environ, IITM_MATERIAL_ASSEMBLY="blas"):
            actual = sector(folder / f"blas-{group}-{parity}", *args, fast=True, order=24)
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-13)


def check_midpoint_checkpoint(folder):
    dest = folder / "midpoint"
    dest.mkdir()
    cmd = [here / "iitm_hex_cpu", "6", "1.3116", "1.65", "14", "24", "64", "1", "0", "cpu", dest]
    env = dict(os.environ, IITM_FAST_LAYERS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([*cmd, "8", "midpoint"], env=env, stdout=subprocess.DEVNULL, check=True)
    with (dest / "s1p0.bin").open("rb") as stream:
        assert stream.readline().split()[0] == b"IITMHEX3"
    wrong = subprocess.run([*cmd, "24", "fitted"], env=env, capture_output=True)
    assert wrong.returncode and b"incompatible" in wrong.stderr
    subprocess.run([*cmd, "24", "midpoint"], env=env, stdout=subprocess.DEVNULL, check=True)


def check_cuda_angles(folder):
    for case, (aspect, sector, fitted, tiled) in enumerate((
        (.25, 0, True, False), (1.6495721976846451, 1, True, False),
        (4., 3, True, True), (1.2, 2, False, False),
    )):
        outputs = []
        for host in (True, False):
            dest = folder / f"cuda-{case}-{int(host)}"
            dest.mkdir()
            env = dict(os.environ, IITM_FAST_LAYERS="1", OMP_NUM_THREADS="2")
            if host:
                env["IITM_HOST_ANGLES"] = "1"
            else:
                env.pop("IITM_HOST_ANGLES", None)
            if tiled:
                env["IITM_CUDA_TILE"] = "13"
            else:
                env.pop("IITM_CUDA_TILE", None)
            for stop in (9, 32):
                cmd = [here / "iitm_hex_cuda", "6", "1.3116", str(aspect), "24",
                       "32", "96", str(sector), "0", "cuda", dest, str(stop)]
                subprocess.run(cmd + (["fitted"] if fitted else []), env=env,
                               check=True, stdout=subprocess.DEVNULL)
            with (dest / f"s{sector}p0.bin").open("rb") as f:
                f.readline()
                assert int(f.readline()) == 32
                outputs.append(np.fromfile(f, np.complex128))
        np.testing.assert_array_less(np.linalg.norm(outputs[1]-outputs[0]),
                                     1e-5*np.linalg.norm(outputs[0]))


def run_block(folder, sector, stops, backend="cpu", rule="midpoint", env_extra=None, order=24, layers=48,
              nodes=96):
    """Run one block in packets ending at each of stops; return its T block."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    for name in ("IITM_FAST_LAYERS", "IITM_CUDA_CHART", "IITM_ORTHO_EVERY", "IITM_FULL_SECTORS"):
        env.pop(name, None)
    env.update(env_extra or {})
    folder.mkdir(parents=True, exist_ok=True)
    for stop in stops:
        cmd = [here / f"iitm_hex_{backend}", "6", "1.3116", "1.6495721976846451", str(order), str(layers),
               str(nodes), str(sector), "0", backend, folder, str(stop), rule]
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with (folder / f"s{sector}p0.bin").open("rb") as f:
        f.readline()
        assert int(f.readline()) == stops[-1]
        return np.fromfile(f, np.complex128)


def check_long_real_stretch(folder):
    """The CPU real chart stays accurate over a long stretch without checkpoints."""
    reference = run_block(folder / "stretch-ref", 1, [48])
    fast = run_block(folder / "stretch-fast", 1, [48],
                     env_extra=dict(IITM_FAST_LAYERS="1", IITM_CHECKPOINT_EVERY="1000", IITM_ORTHO_EVERY="8"))
    error = np.linalg.norm(fast - reference) / np.linalg.norm(reference)
    assert error < 1e-11, error
    return error


def check_cuda_chart(folder):
    """FP32 device chart against the FP64 layers, in one process and in packets
    that continue through the chart file or, without it, through the T checkpoint."""
    worst = 0.
    for sector, rule in ((1, "midpoint"), (0, "midpoint"), (2, "fitted"), (3, "fitted")):
        reference = run_block(folder / f"chart-ref-{sector}", sector, [48], rule=rule)
        chart = dict(IITM_FAST_LAYERS="1", IITM_CUDA_CHART="1", IITM_CHECKPOINT_EVERY="1000")
        single = run_block(folder / f"chart-one-{sector}", sector, [48], "cuda", rule, chart)
        packets = run_block(folder / f"chart-packets-{sector}", sector, [13, 30, 48], "cuda", rule,
                            dict(chart, IITM_CHECKPOINT_EVERY="7"))
        assert not list((folder / f"chart-packets-{sector}").glob("*.chart*")), "finished block kept a chart file"
        for value in (single, packets):
            error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
            assert error < 1e-5, (sector, rule, error)
            worst = max(worst, error)
    # Without the chart file the next packet starts from the lossless T checkpoint.
    folder_t = folder / "chart-from-t"
    run_block(folder_t, 1, [20], "cuda", "midpoint", chart)
    for leftover in folder_t.glob("*.chart*"):
        leftover.unlink()
    from_t = run_block(folder_t, 1, [48], "cuda", "midpoint", chart)
    reference = run_block(folder / "chart-ref-1b", 1, [48])
    error = np.linalg.norm(from_t - reference) / np.linalg.norm(reference)
    # The fallback inherits the FP32 rounding of the saved T (about 1e-5 here).
    assert error < 5e-5, error
    worst = max(worst, error)
    # Chart-only saves: a process that ends after the save at layer 25 (T checkpoint at 13)
    # continues from it, for a full and a mirror-split sector; FP64 and FP32 T conversion.
    for sector in (1, 0):
        reference = run_block(folder / f"chart-save-ref-{sector}", sector, [48])
        saving = dict(chart, IITM_CHART_SAVE_EVERY="6")
        resumed = folder / f"chart-save-{sector}"
        run_block(resumed, sector, [13], "cuda", "midpoint", saving)
        cmd = [here / "iitm_hex_cuda", "6", "1.3116", "1.6495721976846451", "24", "48", "96", str(sector), "0",
               "cuda", resumed, "48", "midpoint"]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
        for name in ("IITM_FAST_LAYERS", "IITM_CUDA_CHART", "IITM_ORTHO_EVERY", "IITM_FULL_SECTORS"):
            env.pop(name, None)  # as run_block does
        env.update(saving, IITM_TEST_EXIT_AFTER_SAVE="25")
        ended = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert ended.returncode == 3, ended.returncode
        with (resumed / f"s{sector}p0.bin").open("rb") as f:
            f.readline()
            assert int(f.readline()) == 13, "the crashed process wrote a T checkpoint"
        log = folder / f"chart-save-{sector}.log"
        env.pop("IITM_TEST_EXIT_AFTER_SAVE")
        with log.open("w") as out:
            subprocess.run(cmd, env=env, check=True, stdout=out, stderr=subprocess.STDOUT)
        assert "chart-only save continues at layer 25" in log.read_text(), log.read_text()[-500:]
        assert not list(resumed.glob("*.chart*")), "finished block kept a chart file"
        with (resumed / f"s{sector}p0.bin").open("rb") as f:
            f.readline()
            assert int(f.readline()) == 48
            value = np.fromfile(f, np.complex128)
        error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
        assert error < 1e-5, (sector, error)
        worst = max(worst, error)
        fp32 = run_block(folder / f"chart-save-fp32-{sector}", sector, [48], "cuda", "midpoint",
                         dict(saving, IITM_CHART_FINISH="fp32"))
        error = np.linalg.norm(fp32 - reference) / np.linalg.norm(reference)
        assert error < 1e-5, (sector, "fp32", error)
        # The default converts the finished block in FP64, so the two must differ.
        default = run_block(folder / f"chart-save-fp64-{sector}", sector, [48], "cuda", "midpoint", saving)
        assert not np.array_equal(default, fp32), "IITM_CHART_FINISH had no effect"
    return worst


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        if sys.argv[1:] == ["--cuda"]:
            check_cuda_angles(folder)
            chart = check_cuda_chart(folder)
            print(f"CUDA angular recurrence, mirror, tiling and checkpoint checks passed; "
                  f"FP32 device chart error {chart:.2e}")
            sys.exit(0)
        quadrature_support(folder)
        reduced = reduced_shell_error(folder)
        mirror = mirror_error(folder)
        handoff = handoff_error(folder)
        compact = compact_error(folder)
        check_native_average(folder)
        check_accuracy_cli(folder)
        check_series_grid_choice(folder/"grid-selection")
        check_series_restart(folder)
        check_grouped_material(folder)
        check_midpoint_checkpoint(folder)
        check_standing_restart(folder)
        check_chart_selection(folder)
        stretch = check_long_real_stretch(folder)
        print(f"Real chart over 48 layers without checkpoints: {stretch:.2e}")
        print(
            f"Mirror and restart error {mirror:.3e}, mixed checkpoint error {handoff:.3e}, "
            f"compact average maximum difference {compact:.3e}, reduced shells {reduced:.3e}"
        )
        if not (max(mirror, handoff, compact, reduced) < 1e-12):
            raise SystemExit(1)
