# MIRAE-ESM monthly output

Run these commands from the package directory. Replace the paths in the first three lines with your own locations.

```sh
model_raw=/path/to/model-output
baseline_2015=/path/to/EA_AAER/x1
output=/path/to/rebuilt
python -B analysis/mirae.py "$model_raw" "$output"
python -B analysis/prepare_emissions.py "$baseline_2015" "$output/inputs/figure_data/project/ANALYSIS/manuscript_emission_scale_20261023"
```

The model archive contains two files per month, `grims.YYYYMM.monthly.nc` and `ctm.bpch.YYYYMM0100`. Keep the 12 monthly pairs in their year directories for 2015-2034. The default locations under `model_raw` are `CTRLNS/YYYY/` for the manuscript control and `design_20260911/CASE/YYYY/` for `CO2`, `BCSO2`, `BC`, `SO2` and `BCSO2_SST`. Use `--case-dir BC=/path/to/BC`, for example, if a run's year directories are elsewhere. Repeat the option for each relocated run. If the BPCH and NetCDF files reside in separate year directories, give their locations with `--bpch-dir CASE=PATH` and `--netcdf-dir CASE=PATH`.

The published land mask comes from the legacy control file `CTRL/2015/grims.201501.monthly.nc`. Supply `--land-source /path/to/monthly.nc` if you store that file separately. The original analysis used `slimsk > 0.5` from this file, including its high-latitude mask values. The script checks the resulting mask against the published grid. The EA land region contains 274 grid cells.

The default command builds 120 atmospheric caches and 120 chemistry caches in `work/`. The BPCH reader checks the headers and record lengths throughout each monthly file and reads the 17 diagnostics used for loading, AOD, emissions and grid alignment. Its `selected_records_sha256` covers the grid header, variable header and data bytes for each of these records, in file order. The run IDs follow the manuscript experiment registry. The original full-file BPCH audit is available with `--full-audit`. It also hashes unused payloads and reports nonfinite or extreme values in those records. Both modes read the monthly NetCDF inputs and retain their full-file hashes in the chemistry caches.

To inspect one year, add `--case CTRLNS --year 2015`. This builds the selected caches. For separate runs, use `--stage atmosphere`, `--stage chemistry` and then `--stage products` with the same input locations and output directory. The products stage uses all six runs, including 360 summer BPCH files for aerosol radiative effects and 360 summer NetCDF files for clouds and evaporation. It also computes all-sky and clear-sky surface shortwave fluxes for the five experiments in the surface shortwave analysis used by Fig. S6 and Table S3d.

The figure and table inputs are `inputs/mirae_jja_maps.npz`, `inputs/regional_annual.csv`, `inputs/cloud_monthly.csv` and six files under `inputs/figure_data/project/ANALYSIS/`. The latter contain annual humidity decomposition, chemistry and radiation summaries, the climate response summary, surface shortwave contrasts and the five temperature and humidity response maps. The `work/diagnostics/` directory retains the annual series and other intermediate results.

For Table S2c, `baseline_2015` contains the 27 unperturbed 2015 Fortran binary files in species subdirectories. If the source inventory uses symbolic links, copy the target files under their original filenames. The code rebuilds the prescribed perturbations, checks the mask and integrates the emission fields. It also accepts the original design directory containing `payload/` and `run.sh`.
