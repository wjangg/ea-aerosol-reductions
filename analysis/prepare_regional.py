"""Select regional JJA samples from the four original diagnostic outputs."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "analysis", type=Path, help="Parent of the original analysis directories"
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sources = {
        "climate": "research_reanalysis_20260921/03_climate_response/annual_series.csv",
        "chemistry": "research_reanalysis_20260921/02_chem_radiation/annual_series.csv",
        "evaporation": "evpr_moistening_20261103/annual_region_series.csv",
        "cloud_radiation": "feedback_followup_20261020/A3/annual_series.csv",
    }
    fields = ["experiment", "year", "metric", "region", "value"]
    with args.output.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fields, extrasaction="ignore")
        writer.writeheader()
        for kind, name in sources.items():
            with (args.analysis / name).open() as src:
                for row in csv.DictReader(src):
                    key = row["metric"]
                    row.setdefault("region", "ea_land")
                    if row.get("season", "JJA") != "JJA":
                        continue
                    if row["region"] != "ea_land" and not (
                        row["region"] == "global" and key.startswith("loading_")
                    ):
                        continue
                    if kind == "evaporation" and key != "evpr":
                        continue
                    if (kind == "cloud_radiation" and key == "all") or key in (
                        "swnet_total",
                        "lwnet_total",
                    ):
                        continue
                    writer.writerow(row)


if __name__ == "__main__":
    main()
