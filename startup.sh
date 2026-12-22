#!/bin/bash
set -eu
exec >>/tmp/glm.log 2>&1
deadline=__DEADLINE__
: "${CONTAINER_ID:?}" "${CONTAINER_API_KEY:?}"
api_key=$CONTAINER_API_KEY
unset CONTAINER_API_KEY
remove_machine() {
  while true; do
    printf 'header = "Authorization: Bearer %s"\n' "$api_key" | curl -fsS --max-time 20 -K - -X DELETE "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" || true
    sleep 20
  done
}
# Independent of the SSH tunnel and of the renter's computer.
(
  trap '' HUP
  while [ "$(date +%s)" -lt "$deadline" ]; do sleep 5; done
  remove_machine
) </dev/null &
have() { stat -c %s "$1" 2>/dev/null || echo 0; }
# One connection gave 10 MB/s where 16 gave 99, so files are fetched in parallel chunks.
export chunk=67108864
fetch() {
  local from=$(($1*chunk)) n=$chunk
  if [ $((from+n)) -gt "$size" ]; then n=$((size-from)); fi
  curl -fsSL --connect-timeout 30 --speed-limit 100000 --speed-time 30 -r "$from-$((from+n-1))" -o "$file.d/$1.tmp" "$base/$path" &&
    [ "$(have "$file.d/$1.tmp")" = "$n" ] &&
    dd if="$file.d/$1.tmp" of="$file.part" bs=1048576 seek=$(($1*64)) conv=notrunc status=none &&
    : > "$file.d/$1.ok"
  rm -f "$file.d/$1.tmp"
}
ready() { find "$file.d" -name '*.ok' | wc -l; }
# Finished chunks survive drops; give up after 10 rounds in a row without progress.
download() {
  export file=$1 size=$2 path=$3 base
  local total=$(((size+chunk-1)/chunk)) before now stuck=0 meter
  [ "$(have "$file")" != "$size" ] || return 0
  mkdir -p "$file.d"
  while true; do echo "$(date -u +%T) $((100*$(ready)/total))%"; sleep 15; done &
  meter=$!
  while [ "$stuck" -lt 10 ]; do
    before=$(ready)
    for ((i=0; i<total; i++)); do [ -e "$file.d/$i.ok" ] || echo "$i"; done | xargs -P 16 -I{} bash -c 'fetch {}' || true
    now=$(ready)
    [ "$now" -lt "$total" ] || break
    if [ "$now" -gt "$before" ]; then stuck=0; else stuck=$((stuck+1)); fi
    echo "$(date -u) $file: $now / $total chunks, retry"
    sleep 10
  done
  { kill "$meter" && wait "$meter"; } 2>/dev/null || true
  [ "$(ready)" -ge "$total" ] && [ "$(have "$file.part")" = "$size" ] || return 1
  mv "$file.part" "$file"
  rm -rf "$file.d"
}
export -f have fetch
mkdir -p /workspace/weights
cd /workspace/weights
base=__BASE__
files='__FILES__'
first=
while read -r size path; do
  file=${path##*/}
  first=${first:-$file}
  # Without this file the server rejects images, and OpenCode retries the same screenshot forever.
  case $file in mmproj*) mmproj=$file ;; esac
  echo "$(date -u) $file"
  if ! download "$file" "$size" "$path"; then
    echo "$(date -u) Download failed. Destroying this machine in 60 seconds."
    sleep 60
    remove_machine
  fi
done <<< "$files"
if [ "__ENGINE__" = strata ]; then
  # Strata keeps busy experts in video memory and the rest in RAM, so a 16 GB card is enough.
  ulimit -l unlimited 2>/dev/null || true
  package=strata-control-0.1.89-linux-x86_64.tar.gz
  echo "$(date -u) Installing Strata"
  curl -fsSL --retry 5 -o "/tmp/$package" "https://github.com/Niko1221/Strata/releases/download/v0.2.37/$package"
  echo "f76fff2b277b762dfcae1237a57a59d3e19999c2263652c3d63dec3be849d5c4  /tmp/$package" | sha256sum -c
  mkdir -p /opt/strata
  tar xzf "/tmp/$package" -C /opt/strata
  strata=$(find /opt/strata -path '*bin/strata' -type f | head -n 1)
  echo "$(date -u) Starting Strata"
  # The launcher downloads its engine, prepares the model and returns once the server answers.
  if "$strata" launch --family qwen4-35b-a3b --model UD-Q4_K_XL --model-path /workspace/weights --custom-label __ALIAS__ \
      --context __CONTEXT__ --vision on --parallel 1 --drafting mtp --access local --port __PORT__ --no-api-key --yes --no-tui; then
    echo "$(date -u) Strata is ready"
  else
    echo "$(date -u) Strata did not start. The machine is still paid for: destroy it or wait for the timer."
  fi
  exit
fi
# Vast.ai replaces LD_LIBRARY_PATH, and the server then cannot find its own libraries in /app.
export LD_LIBRARY_PATH="/app${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
serve() { /app/llama-server -m "$first" ${mmproj:+--mmproj "$mmproj"} --host 127.0.0.1 --port __PORT__ --fit on -c __CONTEXT__ -np 1 --alias __ALIAS__ "$@"; }
if [ "__ENGINE__" = mtp ]; then
  # The model drafts its own next tokens. If that does not start or fit, serve without it.
  serve --spec-type draft-mtp --spec-draft-n-max 2 && exit
  echo "$(date -u) Stopped with MTP. Starting without it."
fi
serve
