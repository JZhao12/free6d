#!/usr/bin/env bash
# Download the BlenderProc4BOP `train_pbr` split of the BOP'23 core datasets and extract
# it into datasets/bop23_challenge/datasets/<dataset>/train_pbr/, the layout read by
# src/dataloader/bop_pbr.py (PBR templates, `model.onboarding_config.rendering_type=pbr`).
#
# usage: bash src/scripts/download_train_pbr.sh [ycbv lmo tless tudl icbin hb itodd]
#   (no argument = all seven, in that order). LM-O uses the LM archive (lm_train_pbr.zip).
#
# Each archive (21-37 GB) is fetched from the Hugging Face mirror as 256 MB byte-range
# parts, $PARTS of them in parallel (one stream is capped at ~5 MB/s, the aggregate at
# ~11 MB/s); an interrupted run resumes at byte granularity. The parts are concatenated,
# checked with `unzip -t` and extracted in the background while the next archive downloads.
# Archives stay in datasets/bop23_challenge/datasets/tmp/ (delete them once the extraction
# is verified); the .ok / .<ds>.extracted markers make re-runs skip finished work.
set -euo pipefail
cd "$(dirname "$0")/../.."
DATASETS=("$@"); [[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=(ycbv lmo tless tudl icbin hb itodd)
ROOT=${ROOT_DIR:-./datasets/bop23_challenge}/datasets
TMP=$ROOT/tmp
PARTS=${PARTS:-8}
CHUNK=$((256 * 1024 * 1024))
MIRROR=https://huggingface.co/datasets/bop-benchmark
mkdir -p "$TMP" logs

repo_of() { case $1 in lmo) echo lm;; *) echo "$1";; esac; }

# fetch_part <url> <part file> <first byte> <last byte>: appends the missing tail of the
# range, so a killed transfer resumes where it stopped (no curl --retry: a retry inside
# curl would re-send bytes that were already appended). Verifies HTTP 206 Partial Content
# so an origin ignoring Range with 200 OK never appends the full archive into a part.
fetch_part() {
  local url=$1 out=$2 a=$3 b=$4 want=$(( $4 - $3 + 1 )) have try tmp hdr code rc got
  tmp="${out}.part.tmp"
  hdr="${out}.hdr.tmp"
  for try in $(seq 1 20); do
    have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if [[ $have -gt $want ]]; then
      echo "  [!] $(basename "$out") has $have > $want bytes, restarting it" >&2; rm -f "$out"; have=0
    fi
    if [[ $have -eq $want ]]; then
      rm -f "$tmp" "$hdr"
      echo "  [part] $(basename "$out") ok"
      return 0
    fi
    rm -f "$tmp" "$hdr"
    rc=0
    code=$(curl -sS -L --fail --speed-limit 20000 --speed-time 60 \
      --max-filesize $(( want + 1048576 )) \
      -D "$hdr" -o "$tmp" -w '%{http_code}' \
      -r "$(( a + have ))-$b" "$url") || rc=$?
    if [[ ( -z "$code" || "$code" == "000" ) && -f "$hdr" ]]; then
      code=$(tr -d '\r' < "$hdr" | awk '/^HTTP\//{c=$2} END{print c}')
    fi
    if [[ "$code" == "206" && -f "$tmp" ]]; then
      got=$(stat -c %s "$tmp" 2>/dev/null || echo 0)
      if [[ $got -gt 0 && $(( have + got )) -le $want ]]; then
        cat "$tmp" >> "$out"
        have=$(( have + got ))
      fi
    elif [[ "$code" != "206" ]]; then
      echo "  [!] $(basename "$out") expected HTTP 206, got '${code:-none}' (curl exit $rc)" >&2
      rc=1
    fi
    rm -f "$tmp" "$hdr"
    if [[ $rc -eq 0 && $have -eq $want ]]; then
      echo "  [part] $(basename "$out") ok"
      return 0
    fi
    echo "  [retry $try] $(basename "$out") at $have/$want" >&2
    sleep 20
  done
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  [[ $have -eq $want ]] || { echo "  [FAILED] $out: $have/$want bytes" >&2; return 1; }
}
export -f fetch_part

# verify_and_extract <dataset> <repo> <zip> <expected size> <parts dir>; runs in the background
verify_and_extract() {
  local ds=$1 repo=$2 zip=$3 size=$4 pdir=$5 dst x src n_scenes
  dst=$(dirname "$zip")/../$ds
  if [[ ! -f $zip.ok ]]; then
    cat "$pdir"/p[0-9][0-9][0-9][0-9][0-9] > "$zip"
    [[ $(stat -c %s "$zip") -eq $size ]] || { echo "ERROR: $zip is $(stat -c %s "$zip") bytes, expected $size" >&2; return 1; }
    unzip -tq "$zip" > /dev/null || { echo "ERROR: unzip -t failed on $zip" >&2; return 1; }
    rm -r "$pdir"; touch "$zip.ok"
    echo "== $ds: archive verified ($(du -h "$zip" | cut -f1), $(date '+%F %T'))"
  fi
  x=$(mktemp -d "$(dirname "$zip")/x_${ds}_XXXX")
  if ! unzip -q -o "$zip" -d "$x"; then
    rm -rf "$x"
    echo "ERROR: extraction of $zip failed" >&2
    return 1
  fi
  # BOP archives may wrap train_pbr/ in a top-level <dataset>/ or <repo>/ folder
  if [[ -d "$x/train_pbr" ]]; then
    src="$x/train_pbr"
  elif [[ -d "$x/$ds/train_pbr" ]]; then
    src="$x/$ds/train_pbr"
  elif [[ -d "$x/$repo/train_pbr" ]]; then
    src="$x/$repo/train_pbr"
  else
    rm -rf "$x"
    echo "ERROR: $zip did not contain a train_pbr/ directory" >&2
    return 1
  fi
  mkdir -p "$dst"
  if [[ ! -e "$dst/train_pbr" ]]; then
    mv "$src" "$dst/train_pbr"
  else
    find "$src" -mindepth 1 -maxdepth 1 -exec mv -t "$dst/train_pbr" {} + 2>/dev/null \
      || cp -a "$src"/. "$dst/train_pbr"/
  fi
  rm -rf "$x"
  touch "$zip.$ds.extracted"
  n_scenes=$(find "$dst/train_pbr" -mindepth 1 -maxdepth 1 -type d | wc -l)
  echo "== $ds: extracted to $dst/train_pbr ($n_scenes scenes, $(date '+%F %T'))"
}

pids=()
for ds in "${DATASETS[@]}"; do
  repo=$(repo_of "$ds"); f=${repo}_train_pbr.zip; zip=$TMP/$f; url=$MIRROR/$repo/resolve/main/$f
  [[ -f "$zip.$ds.extracted" ]] && { echo "== $ds: already extracted"; continue; }
  if [[ -f $zip.ok ]]; then
    size=$(stat -c %s "$zip"); pdir=""
  else
    size=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{print s}')
    [[ ${size:-0} -gt 1000000000 ]] || { echo "ERROR: cannot resolve $url (content-length '${size:-}')" >&2; exit 1; }
    n=$(( (size + CHUNK - 1) / CHUNK )); pdir=$TMP/parts_$repo; mkdir -p "$pdir"
    echo "== $ds: $f $(( size / 1048576 )) MB in $n parts, $PARTS parallel ($(date '+%F %T'))"
    for ((i = 0; i < n; i++)); do
      a=$(( i * CHUNK ))
      b=$(( a + CHUNK - 1 ))
      if (( b > size - 1 )); then b=$(( size - 1 )); fi
      printf '%s\0%s/p%05d\0%d\0%d\0' "$url" "$pdir" "$i" "$a" "$b"
    done | xargs -0 -r -P "$PARTS" -n 4 bash -c 'fetch_part "$@"' _
    echo "== $ds: all parts downloaded ($(date '+%F %T')), verifying and extracting in the background"
  fi
  verify_and_extract "$ds" "$repo" "$zip" "$size" "$pdir" > "logs/extract_$ds.log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
grep -h -E '^(==|ERROR)' logs/extract_*.log 2>/dev/null || true
echo "== download_train_pbr finished with status $status ($(date '+%F %T'))"
exit $status
