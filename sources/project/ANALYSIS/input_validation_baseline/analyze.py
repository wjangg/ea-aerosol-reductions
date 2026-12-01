"""Read annual CO2 concentrations and integrate monthly CEDS emissions over the study regions."""
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date

EARTH_RADIUS_M = 6_371_000.0
EA_BOX = (20.0, 53.0, 95.0, 133.0)


def normalize_longitude(lon):
    """Return longitudes in [-180, 180)."""
    lon = np.asarray(lon, dtype=float)
    return (lon + 180.0) % 360.0 - 180.0


def _longitude_width_degrees(lon_bounds):
    bounds = np.asarray(lon_bounds, dtype=float)
    width = np.mod(bounds[:, 1] - bounds[:, 0], 360.0)
    full_circle = (width == 0.0) & (bounds[:, 1] != bounds[:, 0])
    return np.where(full_circle, 360.0, width)


def spherical_cell_area(lat_bounds, lon_bounds):
    """Area of every rectilinear latitude-longitude cell in square metres."""
    lat = np.deg2rad(np.asarray(lat_bounds, dtype=float))
    strip = np.abs(np.sin(lat[:, 1]) - np.sin(lat[:, 0]))
    width = np.deg2rad(_longitude_width_degrees(lon_bounds))
    return EARTH_RADIUS_M**2 * strip[:, None] * width[None, :]


def box_overlap_area(lat_bounds, lon_bounds, box=EA_BOX):
    """Cell area intersecting a non-dateline-crossing geographic box."""
    south, north, west, east = map(float, box)
    if south >= north or west >= east:
        raise ValueError("box bounds must increase and must not cross the dateline")

    lat_bounds = np.asarray(lat_bounds, dtype=float)
    lat_low = np.maximum(np.minimum(lat_bounds[:, 0], lat_bounds[:, 1]), south)
    lat_high = np.minimum(np.maximum(lat_bounds[:, 0], lat_bounds[:, 1]), north)
    lat_strip = np.maximum(
        0.0,
        np.sin(np.deg2rad(lat_high)) - np.sin(np.deg2rad(lat_low)),
    )

    lon_bounds = np.asarray(lon_bounds, dtype=float)
    width = _longitude_width_degrees(lon_bounds)
    center = normalize_longitude(lon_bounds[:, 0] + width / 2.0)
    cell_west = center - width / 2.0
    cell_east = center + width / 2.0
    lon_overlap = np.maximum(
        0.0, np.minimum(cell_east, east) - np.maximum(cell_west, west)
    )
    return EARTH_RADIUS_M**2 * lat_strip[:, None] * np.deg2rad(lon_overlap)[None, :]


def gaussian_lat_bounds(lat_centers):
    """Latitude bounds implied by Gaussian quadrature weights."""
    lat_centers = np.asarray(lat_centers, dtype=float)
    if lat_centers.ndim != 1 or lat_centers.size < 2:
        raise ValueError("at least two latitude centers are required")
    nodes, weights = np.polynomial.legendre.leggauss(lat_centers.size)
    expected = np.rad2deg(np.arcsin(nodes))
    ascending = lat_centers[0] < lat_centers[-1]
    target = expected if ascending else expected[::-1]
    if not np.allclose(lat_centers, target, atol=2e-6, rtol=0.0):
        raise ValueError("latitude centers are not the expected Gaussian grid")
    weights = weights if ascending else weights[::-1]
    edges_mu = [-1.0 if ascending else 1.0]
    direction = 1.0 if ascending else -1.0
    for weight in weights:
        edges_mu.append(edges_mu[-1] + direction * weight)
    edges_mu[-1] = 1.0 if ascending else -1.0
    edges = np.rad2deg(np.arcsin(np.clip(edges_mu, -1.0, 1.0)))
    return np.column_stack(
        (np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:]))
    )


def build_grims_mask(lat, lon, box=EA_BOX, inflate=1.9):
    """Reproduce the mask used by the current EA_AAER generator."""
    south, north, west, east = box
    lat = np.asarray(lat, dtype=float)
    lon = normalize_longitude(lon)
    return (
        (lat[:, None] >= south - inflate)
        & (lat[:, None] <= north + inflate)
        & (lon[None, :] >= west - inflate)
        & (lon[None, :] <= east + inflate)
    )


def mask_geographic_bounds(mask, lat_bounds, lon_bounds):
    """Cell-edge footprint of a contiguous rectangular model mask."""
    mask = np.asarray(mask, dtype=bool)
    lat_bounds = np.asarray(lat_bounds, dtype=float)
    lon_bounds = np.asarray(lon_bounds, dtype=float)
    if mask.shape != (lat_bounds.shape[0], lon_bounds.shape[0]) or not mask.any():
        raise ValueError("mask and coordinate bounds are inconsistent")
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    rectangle = np.zeros_like(mask)
    rectangle[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = True
    if not np.array_equal(mask, rectangle):
        raise ValueError("mask must be one contiguous rectangle")
    south = float(np.min(lat_bounds[rows, :]))
    north = float(np.max(lat_bounds[rows, :]))
    west = float(np.min(lon_bounds[cols, :]))
    east = float(np.max(lon_bounds[cols, :]))
    return south, north, west, east


def grims_geometry():
    """Return the model-registered T62 grid, cell areas, mask, and footprint."""
    # T62 Gaussian latitude centers in south-to-north disk order.
    nodes, _ = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))
    lon = -180.0 + np.arange(192, dtype=float) * 1.875
    lat_bounds = gaussian_lat_bounds(lat)
    lon_bounds = np.column_stack((lon - 0.9375, lon + 0.9375))
    area = spherical_cell_area(lat_bounds, lon_bounds)
    mask = build_grims_mask(lat, lon)
    if int(mask.sum()) != 418:
        raise ValueError(f"actual mask has {mask.sum()} cells, expected 418")
    footprint = mask_geographic_bounds(mask, lat_bounds, lon_bounds)
    return lat, lon, lat_bounds, lon_bounds, area, mask, footprint


def _ceds_monthly(species, *, path):
    """Stream one CEDS file and return native-grid totals, sectors, and maps."""
    monthly_rows = []
    sector_rows = []
    maps = {}
    metadata = []
    with Dataset(path) as ds:
        variable_name = f"{species}_em_anthro"
        variable = ds.variables[variable_name]
        expected_dims = ("time", "sector", "lat", "lon")
        if variable.dimensions != expected_dims:
            raise ValueError(f"{species} dimension order {variable.dimensions} != {expected_dims}")
        if variable.units != "kg m-2 s-1":
            raise ValueError(f"{species} units {variable.units}")
        if len(ds.dimensions["sector"]) != 8:
            raise ValueError(f"{species} sector count is not 8")
        time = ds.variables["time"]
        calendar_name = getattr(time, "calendar", "standard")
        if calendar_name != "365_day":
            raise ValueError(f"{species} calendar {calendar_name}")
        dates = num2date(time[:], time.units, calendar=calendar_name)
        time_bounds = np.asarray(ds.variables[time.bounds][:], dtype=float)
        seconds = np.diff(time_bounds, axis=1).ravel() * 86400.0
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        lat_bounds = np.asarray(ds.variables[ds.variables["lat"].bounds][:], dtype=float)
        lon_bounds = np.asarray(ds.variables[ds.variables["lon"].bounds][:], dtype=float)
        if not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
            raise ValueError(f"{species} coordinates are not south-to-north and west-to-east")
        global_area = spherical_cell_area(lat_bounds, lon_bounds)
        ea_area = box_overlap_area(lat_bounds, lon_bounds, EA_BOX)
        grims_footprint = grims_geometry()[-1]
        grims_mask_area = box_overlap_area(lat_bounds, lon_bounds, grims_footprint)
        outside_area = global_area - ea_area
        if not np.allclose(global_area, ea_area + outside_area, rtol=0, atol=1e-5):
            raise ValueError("CEDS regional areas do not close")
        region_areas = {
            "GLOBAL": global_area,
            "EA": ea_area,
            "OUTSIDE_EA": outside_area,
            "GRIMS_MASK": grims_mask_area,
        }
        sector_ids = [item.strip() for item in ds.variables["sector"].ids.split(";")]
        missing_count = 0

        for index, date in enumerate(dates):
            raw = variable[index, :, :, :]
            if np.ma.isMaskedArray(raw):
                missing_count += int(np.ma.count_masked(raw))
                flux = np.ma.filled(raw, np.nan).astype(float)
            else:
                flux = np.asarray(raw, dtype=float)
            if np.any(~np.isfinite(flux)) or np.any(np.abs(flux) >= 1e19):
                raise ValueError(f"missing CEDS flux in {species} {date.year}-{date.month:02d}")
            total_flux = flux.sum(axis=0)
            for region, region_area in region_areas.items():
                total_tg = float(np.sum(total_flux * region_area) * seconds[index] / 1e9)
                monthly_rows.append(
                    {
                        "species": species,
                        "year": int(date.year),
                        "month": int(date.month),
                        "region": region,
                        "total_Tg": total_tg,
                    }
                )
                for sector_index, sector_name in enumerate(sector_ids):
                    sector_rows.append(
                        {
                            "species": species,
                            "year": int(date.year),
                            "month": int(date.month),
                            "region": region,
                            "sector_id": sector_index,
                            "sector": sector_name.split(":", 1)[-1].strip(),
                            "total_Tg": float(
                                np.sum(flux[sector_index] * region_area)
                                * seconds[index]
                                / 1e9
                            ),
                        }
                    )
            if int(date.year) in (2011, 2015, 2023):
                key = (int(date.year), "ANNUAL")
                maps[key] = maps.get(key, 0.0) + total_flux * seconds[index] * 1000.0
                if int(date.month) in (6, 7, 8):
                    key = (int(date.year), "JJA")
                    maps[key] = maps.get(key, 0.0) + total_flux * seconds[index] * 1000.0

        attrs = {name: getattr(ds, name) for name in ds.ncattrs()}
        metadata.extend(
            [
                {"species": species, "check": "path", "value": str(path), "status": "PASS"},
                {"species": species, "check": "variable", "value": variable_name, "status": "PASS"},
                {"species": species, "check": "dimension_order", "value": ",".join(variable.dimensions), "status": "PASS"},
                {"species": species, "check": "units", "value": variable.units, "status": "PASS"},
                {"species": species, "check": "reporting_unit", "value": attrs.get("reporting_unit", ""), "status": "PASS"},
                {"species": species, "check": "calendar", "value": calendar_name, "status": "PASS"},
                {"species": species, "check": "time_range", "value": f"{dates[0].year}-{dates[0].month:02d}..{dates[-1].year}-{dates[-1].month:02d}", "status": "PASS"},
                {"species": species, "check": "coordinate_direction", "value": "lat south_to_north; lon west_to_east", "status": "PASS"},
                {"species": species, "check": "grims_mask_cell_edge_footprint", "value": ",".join(f"{value:.8f}" for value in grims_footprint), "status": "PASS"},
                {"species": species, "check": "sector_ids", "value": "; ".join(sector_ids), "status": "PASS"},
                {"species": species, "check": "missing_values", "value": missing_count, "status": "PASS" if missing_count == 0 else "FAIL"},
                {"species": species, "check": "time_interpretation", "value": attrs.get("data_usage_tips", ""), "status": "PASS"},
            ]
        )
    return (
        pd.DataFrame(monthly_rows),
        pd.DataFrame(sector_rows),
        metadata,
        {"lat": lat, "lon": lon, "maps": maps},
    )


def _emission_timeseries(monthly):
    rows = []
    for (species, year, region), group in monthly.groupby(["species", "year", "region"]):
        for period, months in (("ANNUAL", range(1, 13)), ("JJA", (6, 7, 8))):
            value = float(group.loc[group.month.isin(months), "total_Tg"].sum())
            rows.append(
                {
                    "species": species,
                    "year": int(year),
                    "period": period,
                    "region": region,
                    "total_Tg": value,
                }
            )
    result = pd.DataFrame(rows)
    baseline = (
        result[result.year == 2011]
        .set_index(["species", "period", "region"])["total_Tg"]
    )
    result["index_2011_eq_100"] = [
        100.0 * row.total_Tg / baseline.loc[(row.species, row.period, row.region)]
        for row in result.itertuples()
    ]
    return result


def read_noaa_co2(path):
    """Read NOAA global annual means while preserving reported uncertainty."""
    frame = pd.read_csv(path, comment="#")
    required = {"year", "mean", "unc"}
    if not required.issubset(frame.columns):
        raise ValueError(f"NOAA CO2 columns must include {sorted(required)}")
    result = frame[["year", "mean", "unc"]].copy()
    result["year"] = result.year.astype(int)
    result["source"] = "NOAA"
    result["unit"] = "ppm"
    return result


def read_cmip7_co2(path):
    """Read annual CMIP7 CO2 without extending its historical endpoint."""
    with Dataset(path) as ds:
        variable = ds.variables["co2"]
        time = ds.variables["time"]
        if variable.dimensions != ("time",) or variable.units != "ppm":
            raise ValueError("CMIP7 CO2 must be a one-dimensional ppm time series")
        calendar_name = getattr(time, "calendar", "standard")
        dates = num2date(time[:], time.units, calendar=calendar_name)
        values = np.asarray(variable[:], dtype=float)
        if np.any(~np.isfinite(values)):
            raise ValueError("CMIP7 CO2 contains missing values")
    return pd.DataFrame(
        {
            "year": [int(date.year) for date in dates],
            "mean": values,
            "unc": np.nan,
            "source": "CMIP7",
            "unit": "ppm",
        }
    )
