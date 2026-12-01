"""Integrate Table S2c from the 2015 baseline binary inventory or an existing design payload."""
import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1] / "sources/project"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path,
                        help="Baseline species directories (EA_AAER/x1), or design with payload/")
    parser.add_argument("output", type=Path, help="Directory for emission_scale.csv and validation.json")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output == source or source in output.parents:
        parser.error("Choose a separate output directory outside the raw input")
    audit = load(PROJECT / "ANALYSIS/manuscript_emission_scale_20261023/audit_emissions.py")
    output.mkdir(parents=True, exist_ok=True)
    audit.HERE = output
    if (source / "payload").is_dir():
        audit.DESIGN, audit.PAYLOAD = source, source / "payload"
        audit.main()
        return

    files = sorted(source.glob("*/*.bin"))
    if len(files) != 27:
        parser.error(f"Expected all 27 binary files in the 2015 baseline species directories under {source}")
    for path in files:
        if not path.is_file():
            parser.error(f"Cannot read {path}. Copy the target binary under this filename when relocating the inventory.")
    audit.DESIGN = PROJECT / "runs/design_20260911"
    prepare = load(audit.DESIGN / "prepare.py")
    # Both original grid definitions give this same 418-cell Gaussian mask in the emission file order.
    nodes, _ = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))[:, None]
    lon = -180 + np.arange(192) * 1.875
    mask = (lat >= 18.1) & (lat <= 54.9) & (lon >= 93.1) & (lon <= 134.9)
    with tempfile.TemporaryDirectory(dir=output) as stage:
        audit.PAYLOAD = Path(stage)
        emissions = audit.PAYLOAD / "emissions"
        emissions.mkdir()
        np.save(audit.PAYLOAD / "ea_mask.npy", mask)
        prepare.scale_case(source, emissions / "CTL", mask, {})
        for case, factors in (("BCSO2", {"BC": .7, "SO2": .4}), ("BC", {"BC": .7}), ("SO2", {"SO2": .4})):
            prepare.scale_case(emissions / "CTL", emissions / case, mask, factors)
        audit.main()
        report = json.loads((output / "validation.json").read_text())
        report["input_sha256"] = {str(Path(k).relative_to(stage)): v for k, v in report["input_sha256"].items()}
        report["ancillary_sha256"] = {Path(k).name: v for k, v in report["ancillary_sha256"].items()}
        report["baseline_directory"] = str(source)
        report["baseline_sha256"] = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        for name, digest in report["baseline_sha256"].items():
            if report["input_sha256"]["emissions/CTL/" + name] != digest:
                raise RuntimeError(f"Baseline input changed during extraction: {name}")
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
