#!/bin/bash
# Default is read-only. --validate uses a private PBS-job-specific sandbox.
set -eu
PREP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PAYLOAD=$PREP/payload
CASE=${1:?Usage: bash run.sh CASE climate1\|climate2 --describe\|--check\|--run}
SITE=${2:?Specify climate1 or climate2}
MODE=${3:---describe}
case "$SITE" in climate1|climate2) . "$PREP/$SITE.env" ;; *) echo "Unknown site" >&2; exit 2 ;; esac
BASE_BIN=$PAYLOAD/bin_ctl
BIN=$BASE_BIN
BC_FACTOR=1.00
SO2_FACTOR=1.00
CO2_PPM=399.949
EMIS=CTL
SST_ANL_T0=$PAYLOAD/initial/sst_ctl.2015ns.monthly3d.nc
ICE_ANL_T0=$SST_ANL_T0
case "$CASE" in
    BCSO2) EMIS=BCSO2; BC_FACTOR=0.70; SO2_FACTOR=0.40 ;;
    CO2) BIN=$PAYLOAD/srcs_co2/bin; CO2_PPM=419.350 ;;
    BCSO2_SST) EMIS=BCSO2; BC_FACTOR=0.70; SO2_FACTOR=0.40
        SST_ANL_T0=$PAYLOAD/initial/sst_ramip.2015ns.monthly3d.nc ;;
    SO2) EMIS=SO2; SO2_FACTOR=0.40 ;;
    BC) EMIS=BC; BC_FACTOR=0.70 ;;
    *) echo "Unknown/new-run-prohibited case: $CASE" >&2; exit 2 ;;
esac
SSP126_DIR=$PAYLOAD/emissions/$EMIS
# Failed r1 work/archive/logs remain untouched. All production retries use r2.
EXECDIR=$PREP/work_r2/$CASE
OUTDIR=$ARCHIVE_ROOT/${CASE}_r2
VALIDATION=no
if [ "$MODE" = --validate ]; then
    case "${PBS_JOBID:-}" in ''|*[!A-Za-z0-9._-]*) echo "Invalid/missing PBS_JOBID" >&2; exit 2 ;; esac
    VALIDATION=yes
    EXECDIR=$PREP/validation/$PBS_JOBID/$CASE/work
    OUTDIR=$PREP/validation/$PBS_JOBID/$CASE/archive
fi
ETC=$PAYLOAD/etc
RUNSCR=$PAYLOAD/runscr
INITIAL_SIGMA=$PAYLOAD/initial/sig.anl.2015010100.ieee
INITIAL_SFC=$PAYLOAD/initial/sfc.anl.2015010100.ieee
SDATE=2015010100
SYEAR=2015
EYEAR=2034
case "$MODE" in --describe|--check|--run|--validate) ;; *) echo "Unknown mode" >&2; exit 2 ;; esac
printf '%s\n' "CASE=$CASE" "SITE=$SITE" "YEARS=$SYEAR-$EYEAR" "NPES=$NPES" "NCOL=$NCOL" \
    "BC_FACTOR=$BC_FACTOR" "SO2_FACTOR=$SO2_FACTOR" "CO2_PPM=$CO2_PPM" \
    "BIN=$BIN" "SSP126_DIR=$SSP126_DIR" "SST=$SST_ANL_T0" "ICE=$ICE_ANL_T0" \
    "EXECDIR=$EXECDIR" "OUTDIR=$OUTDIR"
[ "$MODE" = --describe ] && exit 0
. "$PREP/modules.sh"
python3 -c 'import numpy'
python3 "$PREP/prepare.py" --terrain "$PAYLOAD/initial"
[ -s "$PREP/PAYLOAD.sha256" ] || { echo "Unsealed preparation payload" >&2; exit 2; }
(cd "$PREP" && sha256sum --status -c PAYLOAD.sha256) || {
    echo "Prepared payload changed or incomplete; inspect before submitting." >&2; exit 2;
}
for path in "$PREP" "$LIB_CON" "$CHEM_DATA" "$ARCHIVE_ROOT"; do
    case "$path" in *[[:space:]]*|*\'*|*\|*|*\&*) echo "Unsupported path: $path" >&2; exit 2 ;; esac
done
# Existing CTL sfc0 reads these caches. Their absence may otherwise cause the
# legacy model to create files in shared LIB_CON; fail before any computation.
for name in vis1 nir1 vis2 nir2 vis3 nir3 vfrac igbp statsgo snwalbdo shdmax shdmin; do
    [ -s "$LIB_CON/T62_$name.nc" ] || { echo "Missing surface cache: $name" >&2; exit 2; }
done
for name in soiltype snow tg3 slptyp icetk glacier maxice; do
    [ -s "$LIB_CON/clim.$name.grib" ] || { echo "Missing surface climatology: $name" >&2; exit 2; }
done
[ "$((NPES % NCOL))" -eq 0 ] && [ "$NCOL" -lt 47 ] || exit 2
for file in "$BIN/fcst.x" "$BASE_BIN/chgr.x" "$BASE_BIN/sfc0.x" \
    "$ETC/maketim" "$ETC/date.x" "$INITIAL_SIGMA" "$INITIAL_SFC" \
    "$SST_ANL_T0" "$ICE_ANL_T0" "$PAYLOAD/initial/slmsk" \
    "$PAYLOAD/initial/oroggd" "$PAYLOAD/initial/mtnvar" "$PAYLOAD/initial/orogrd.smth" \
    "$LIB_CON/RRTMG_LW_DATA_DBL" "$LIB_CON/RRTMG_SW_DATA_DBL" \
    "$LIB_CON/clim.maskh.grib" "$LIB_CON/MACC.nc" "$LIB_CON/ozone_cams.nc" \
    "$LIB_CON/co2_gosat.nc" "$PAYLOAD/annual-driver.sh"; do
    [ -s "$file" ] && [ -r "$file" ] || { echo "Missing/unreadable: $file" >&2; exit 2; }
done
[ -d "$CHEM_DATA/CHEM_INPUTS" ] || { echo "Missing CHEM_DATA" >&2; exit 2; }
[ -d "$SSP126_DIR" ] || exit 2
for file in "$SSP126_DIR"/*/*.bin; do
    [ -r "$file" ] && [ "$(stat -c %s "$file")" -eq 866312 ] || exit 2
done
for binary in "$BIN/fcst.x" "$BASE_BIN/chgr.x" "$BASE_BIN/sfc0.x" "$ETC/date.x" "$ETC/maketim"; do
    [ -x "$binary" ] || exit 2
    deps=$(ldd "$binary" 2>&1) || { echo "$deps" >&2; exit 2; }
    case "$deps" in *"not found"*) echo "$deps" >&2; exit 2 ;; esac
done
# A copied baseline fcst.x is not an acceptable CO2 executable before its build.
if [ "$CASE" = CO2 ] && cmp -s "$BIN/fcst.x" "$BASE_BIN/fcst.x"; then
    echo "CO2 build not completed" >&2; exit 2
fi
[ ! -e "$EXECDIR" ] && [ ! -L "$EXECDIR" ] && [ ! -e "$OUTDIR" ] && [ ! -L "$OUTDIR" ] || {
    echo "Fresh-start refused: work/archive exists; no automatic restart or overwrite." >&2; exit 2;
}
echo "PRECHECK OK (no scheduler submission / no model execution)"
[ "$MODE" = --check ] && exit 0
# Only the explicit PBS job entry may cross this boundary.
[ -n "${PBS_JOBID:-}" ] && [ -r "${PBS_NODEFILE:-}" ] || {
    echo "--run requires a PBS allocation" >&2; exit 2;
}
[ "$(wc -l < "$PBS_NODEFILE")" -eq "$NPES" ] || {
    echo "PBS slot count does not equal NPES=$NPES" >&2; exit 2;
}
case "$(hostname -s)" in "$SITE"-*) ;; *) echo "Wrong cluster" >&2; exit 2 ;; esac
mkdir -p "$(dirname "$EXECDIR")" "$(dirname "$OUTDIR")"
mkdir "$EXECDIR"  # Atomic ownership: a concurrent duplicate cannot overwrite it.
mkdir "$OUTDIR"
python3 "$PREP/prepare.py" --terrain "$PAYLOAD/initial" "$EXECDIR"
sed "s|^Root data directory.*|Root data directory     : $CHEM_DATA|" \
    "$PAYLOAD/input.geos.template" > "$EXECDIR/input.geos"
set +eu  # Preserve legacy driver semantics: optional grep/archive inputs may be absent.
set -a
export PREP PAYLOAD CASE SITE NPES NCOL BASE_BIN BIN LIB_CON CHEM_DATA EXECDIR OUTDIR VALIDATION
export SSP126_DIR ETC RUNSCR INITIAL_SIGMA INITIAL_SFC SDATE SYEAR EYEAR
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
unset START_YEAR TAG_SUFFIX SST_OVR ICE_OVR
SMOKE=no
FCST_RESTART=no
INITIAL_SFC_FILE_TYPE=osu1
INPUT_RESOLUTION=t62k28
INTSFCX=24; INTOMLX=24; INTNCO=24
INTPFIX=24
SWHR_GBL=1; LWHR_GBL=1; NENS_STOCH=1
DEL_FLUX=yes; SIG_GRIB=no; DO_POST=no
SST_ANL=$SST_ANL_T0; ICE_ANL=$ICE_ANL_T0
SNO_ANL_T0=; SCV_ANL_T0=; SNO_ANL=; SCV_ANL=
isstgrb0=1; iicegrb0=1; isnogrb0=0; ism2grb0=0
isstgrb=1; iicegrb=1; isnogrb=0; ism2grb=0
export SST_ANL_T0 ICE_ANL_T0
. "$PAYLOAD/annual-driver.sh"
