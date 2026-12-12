#!/usr/bin/env bash
# Resumable download of a TriNetX dataset zip onto the cluster.
#
#   source scripts/aki_ddi/cluster/env.sh
#   tmux new -s dl
#   bash scripts/aki_ddi/cluster/download.sh aki_research.zip '<signed URL>'
#
# Run this inside tmux or screen. A 104 GB pull takes hours and an ssh disconnect would
# otherwise kill it.
#
# Getting the URL: the portal's Download button issues a short-lived signed URL, so the page
# address will not work. In the browser, open DevTools (F12) -> Network,
# click Download Dataset, find the request that starts transferring, right-click -> Copy ->
# Copy as cURL, then cancel the browser download. Pass the URL from that command here (quote
# it — signed URLs contain & and ? that the shell would otherwise interpret).
#
# Signed URLs commonly expire within the hour. That is survivable: -c resumes from the byte
# already on disk, so when a transfer dies mid-way, re-issue the download in the portal to get
# a fresh URL and run this script again with the SAME output filename.
#
# Run on the login node. Compute nodes on clinical clusters typically have no outbound
# internet, so a Slurm job would fail to reach the host.
set -euo pipefail

OUT_NAME="${1:?usage: download.sh <output-filename.zip> <url>}"
URL="${2:?usage: download.sh <output-filename.zip> <url>}"
DEST_DIR="${AKI_DDI_ZIPS:?run: source scripts/aki_ddi/cluster/env.sh first}"
DEST="${DEST_DIR}/${OUT_NAME}"

mkdir -p "$DEST_DIR"

echo "destination : $DEST"
if [ -f "$DEST" ]; then
    echo "existing    : $(du -h "$DEST" | cut -f1) — will resume from this offset"
fi
echo "free space  : $(df -h "$DEST_DIR" | awk 'NR==2 {print $4}')"
echo

# --tries=0        keep retrying rather than giving up on a transient drop
# -c               resume from whatever is already on disk
# --read-timeout   notice a stalled connection instead of hanging forever
wget -c --tries=0 --read-timeout=30 --waitretry=10 --progress=dot:giga \
     -O "$DEST" "$URL"

echo
echo "downloaded: $(du -h "$DEST" | cut -f1)"
echo "verify it is a complete archive before unzipping:"
echo "    unzip -t '$DEST'"
echo "then:"
echo "    bash scripts/aki_ddi/cluster/unzip.sh '$OUT_NAME'"
