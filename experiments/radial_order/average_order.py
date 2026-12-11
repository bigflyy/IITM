"""Contract radiating spherical modes from a completed native hexagonal T-matrix."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from average import average, check_native_order


def average_order(source, output, order, wavelength, threads, angles=None, *, resume_output=False):
    check_native_order(order, ROOT / "build/compact_so3")
    source = source.resolve()
    if order < 1:
        raise ValueError("Positive contraction order required")
    if angles is None:
        angles = np.arange(181.)
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=resume_output)
    total = retained = 0.
    common = None
    with tempfile.TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        for sector in range(4):
            for parity in (0, 1):
                name = f"s{sector}p{parity}.bin"
                path = source / name
                with path.open("rb") as stream:
                    header = stream.readline().split()
                    completed = stream.readline()
                    offset = stream.tell()
                if (len(header) != 10 or header[0] not in (b"IITMHEX2", b"IITMHEX3", b"IITMHEX4") or
                        (common is not None and common != header[:7]) or
                        int(completed) != int(header[5]) or
                        tuple(map(int, header[7:9])) != (sector, parity)):
                    raise ValueError(f"Incomplete or inconsistent source {path}")
                common = header[:7]
                full_order, size = int(header[4]), int(header[-1])
                if order > full_order or path.stat().st_size != offset + 16 * size**2:
                    raise ValueError(f"Invalid order or matrix size in {path}")
                if order == full_order:
                    (scratch / name).symlink_to(path)
                    continue
                # Count the modes in the file's order. A degree prefix is contiguous.
                keep = sum((l-sector)//6 - (-l-1-sector)//6 for l in range(1, order+1))
                if keep > size:
                    raise ValueError(f"Invalid native mode count in {path}")
                header[4], header[-1] = str(order).encode(), str(keep).encode()
                with (scratch / name).open("wb") as stream:
                    stream.write(b" ".join(header) + b"\n" + completed)
                    if not size:
                        continue
                    matrix = np.memmap(path, np.complex128, "r", offset=offset,
                                       shape=(size, size), order="F")
                    multiplicity = 2 if sector in (1, 2) else 1
                    for j in range(0, size, 32):
                        tile = matrix[:, j:j+32]
                        total += multiplicity * (np.sum(tile.real**2) + np.sum(tile.imag**2))
                        if j < keep:
                            kept = matrix[:keep, j:min(keep, j+32)]
                            retained += multiplicity * (np.sum(kept.real**2) + np.sum(kept.imag**2))
                            np.ascontiguousarray(kept.T).tofile(stream)
        average(scratch, wavelength, ROOT / "build/compact_so3", threads, angles)
        for filename in ("mueller.csv", "mueller.npz"):
            (scratch / filename).replace(output / filename)
    report = dict(contraction_order=order, source=str(source.resolve()),
                  omitted_power_fraction=(max(0., 1-retained/total) if total else 0.),
                  contraction_seconds=time.monotonic()-start)
    (output / "contraction.json").write_text(json.dumps(report, indent=2))
    return report

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with the eight complete native blocks")
    parser.add_argument("--order", type=int, required=True, help="Highest multipole in the contraction")
    parser.add_argument("--wavelength", type=float, required=True, help="Physical wavelength in micrometres")
    parser.add_argument("--angles", type=int, default=181, help="Number of uniformly spaced angles including 0 and 180 degrees")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the Mueller matrix and diagnostics")
    args = parser.parse_args(argv)
    if (args.angles < 2 or args.threads < 1 or not np.isfinite(args.wavelength)
            or args.wavelength <= 0):
        parser.error("Use positive threads and wavelength, and at least two angles")
    result = average_order(args.source, args.output, args.order, args.wavelength, args.threads,
                           np.linspace(0., 180., args.angles))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
