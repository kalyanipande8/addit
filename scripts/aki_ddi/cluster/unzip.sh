#!/usr/bin/env bash
# Unzip a downloaded TriNetX archive into scratch, after checking there is room for it.
#
#   source scripts/aki_ddi/cluster/env.sh
#   bash scripts/aki_ddi/cluster/unzip.sh aki_research.zip
#
# The zip goes to the backed-up projects area; the unzipped CSVs go to scratch because they
# are reproducible from the zip and are far larger. TriNetX ships plain CSV, which compresses
# roughly 5-10x, so budget up to ~1 TB unzipped for the 104 GB AKI archive. That fits in the
# 20 TB scratch quota, but check before committing.
set -euo pipefail

ZIP_NAME="${1:?usage: unzip.sh <archive.zip>}"
ZIP="${AKI_DDI_ZIPS:?run: source scripts/aki_ddi/cluster/env.sh first}/${ZIP_NAME}"
DEST="${AKI_DDI_RAW:?}"

[ -f "$ZIP" ] || { echo "no such archive: $ZIP" >&2; exit 1; }

echo "testing archive integrity (a truncated download fails here, not three hours in) ..."
unzip -t "$ZIP" > /dev/null || { echo "ARCHIVE IS INCOMPLETE — resume the download" >&2; exit 1; }

UNCOMPRESSED=$(unzip -Zt "$ZIP" | awk '{print $3}')
echo "archive  : $(du -h "$ZIP" | cut -f1) compressed"
echo "expands  : ~$(numfmt --to=iec "${UNCOMPRESSED:-0}" 2>/dev/null || echo "${UNCOMPRESSED}") "
echo "dest     : $DEST"
echo "free     : $(df -h "$DEST" | awk 'NR==2 {print $4}')"
echo
read -r -p "proceed? [y/N] " ok
[ "$ok" = "y" ] || { echo "aborted"; exit 0; }

mkdir -p "$DEST"
unzip -n -d "$DEST" "$ZIP"     # -n: never clobber, so a re-run resumes rather than redoes

echo
echo "files extracted to $DEST:"
ls -lhS "$DEST" | head -20
echo
echo "next: sbatch scripts/aki_ddi/cluster/01_extract.slurm"
