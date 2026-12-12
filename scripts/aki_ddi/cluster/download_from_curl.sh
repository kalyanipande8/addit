#!/usr/bin/env bash
# Download a TriNetX dataset using a "Copy as cURL" command captured from the browser.
#
#   1. In the browser, capture the request (DevTools -> Network -> Copy as cURL (bash))
#   2. On the cluster:  nano ~/trinetx_curl.txt   and paste it, then save
#   3. source scripts/aki_ddi/cluster/env.sh
#      tmux new -s dl
#      bash scripts/aki_ddi/cluster/download_from_curl.sh ~/trinetx_curl.txt aki_research.zip
#
# Why not just pass the URL? The portal's download is authenticated. A pre-signed S3 link
# carries its credentials in the query string and works on its own, but some portals instead
# authenticate with session cookies or an Authorization header, which live in the request
# headers rather than the URL. "Copy as cURL" captures whichever of those applies, so this
# path works in both cases where a bare URL would 403.
#
# The captured command is rewritten rather than run as-is: the browser's version would stream
# to stdout with no resume and no progress. This strips the output/compression flags and adds
# resume (-C -), unlimited retries, and a real output path.
set -euo pipefail

CURL_FILE="${1:?usage: download_from_curl.sh <file-with-curl-command> <output-name.zip>}"
OUT_NAME="${2:?usage: download_from_curl.sh <file-with-curl-command> <output-name.zip>}"
DEST_DIR="${AKI_DDI_ZIPS:?run: source scripts/aki_ddi/cluster/env.sh first}"
DEST="${DEST_DIR}/${OUT_NAME}"

[ -f "$CURL_FILE" ] || { echo "no such file: $CURL_FILE" >&2; exit 1; }
mkdir -p "$DEST_DIR"

# Strip flags that would fight with resuming, and any existing output redirection.
CMD=$(tr -d '\n\\' < "$CURL_FILE" \
      | sed -E 's/--compressed//g; s/-o +[^ ]+//g; s/--output +[^ ]+//g; s/ -s / /g')

case "$CMD" in
    curl*) ;;
    *) echo "that file does not start with 'curl' — did you paste the right thing?" >&2; exit 1 ;;
esac

echo "destination : $DEST"
[ -f "$DEST" ] && echo "existing    : $(du -h "$DEST" | cut -f1) — resuming from here"
echo "free space  : $(df -h "$DEST_DIR" | awk 'NR==2 {print $4}')"
echo

# -C -                resume from wherever the local file ends
# --retry 100         signed URLs and long transfers drop; keep going
# --retry-all-errors  retry on HTTP errors too, not only network ones
# -L                  follow redirects (the portal usually redirects to storage)
eval "$CMD" -L -C - --retry 100 --retry-delay 10 --retry-all-errors \
     --progress-bar -o "'$DEST'"

echo
echo "downloaded: $(du -h "$DEST" | cut -f1)"
echo
echo "verify the archive is complete before unzipping:"
echo "    unzip -t '$DEST' | tail -2"
echo "if that reports errors, the transfer is truncated — re-run this script with a fresh"
echo "curl command and it will resume rather than restart."
