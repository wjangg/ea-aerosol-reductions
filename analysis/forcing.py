"""Prepare the manuscript CO2 series, CEDS emission totals and RAMIP SST perturbation."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "sources/project/ANALYSIS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    co2 = commands.add_parser("co2", help="Global NOAA and CMIP7 annual CO2 series.")
    co2.add_argument("noaa", type=Path, help="NOAA global annual mean CSV.")
    co2.add_argument("cmip", type=Path, help="CMIP7 global annual CO2 NetCDF.")
    ceds = commands.add_parser("ceds", help="2000-2023 CEDS BC and SO2 totals.")
    ceds.add_argument("bc", type=Path, help="BC_em_anthro monthly NetCDF.")
    ceds.add_argument("so2", type=Path, help="SO2_em_anthro monthly NetCDF.")
    sst = commands.add_parser("sst", help="Eight-model monthly SST perturbation and regional means.")
    sst.add_argument("ramip", type=Path, help="RAMIP archive containing institute/model/experiment.")
    sst.add_argument("oisst", type=Path, help="Reference OISST daily NetCDF for the ocean mask.")
    sst.add_argument("control", type=Path, help="2015 control SST and ice climatology on the MIRAE grid.")
    for command in (co2, ceds, sst):
        command.add_argument("output", type=Path, help="Directory for the derived files.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "sst":
        sys.path.insert(0, str(SOURCES / "dsst"))
        import build_dsst_tos as ocean

        ocean.ROOT = args.ramip
        ocean.bd.OISST_REF = args.oisst
        ocean.bd.MESM = args.control
        ocean.OUT_DIR = args.output
        ocean.CSV_OUT = args.output / "dsst_metrics_tos.csv"
        ocean.PRODUCT = args.output / "dsst_product_tos.npz"
        # Each invocation computes the ensemble from the supplied archive.
        with TemporaryDirectory(dir=args.output) as cache:
            ocean.CACHE = cache
            ocean.main()
        return

    sys.path.insert(0, str(SOURCES / "input_validation_baseline"))
    import analyze as forcing
    import pandas as pd

    if args.command == "co2":
        noaa = forcing.read_noaa_co2(args.noaa)
        cmip = forcing.read_cmip7_co2(args.cmip)
        result = pd.concat([noaa.loc[noaa.year.between(2000, 2023)],
                            cmip.loc[cmip.year.between(2000, 2022)]], ignore_index=True)
        result.to_csv(args.output / "co2_timeseries.csv", index=False)
    else:
        monthly = [forcing._ceds_monthly(species, path=path)[0]
                   for species, path in (("BC", args.bc), ("SO2", args.so2))]
        forcing._emission_timeseries(pd.concat(monthly, ignore_index=True)).to_csv(
            args.output / "emissions_timeseries.csv", index=False)


if __name__ == "__main__":
    main()
