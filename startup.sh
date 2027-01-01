#!/bin/bash
set -eu
exec >>/tmp/uncensored.log 2>&1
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
      --context __CONTEXT__ --vision on --parallel __PARALLEL__ --drafting mtp --access local --port __PORT__ --no-api-key --yes --no-tui; then
    echo "$(date -u) Strata is ready"
  else
    echo "$(date -u) Strata did not start. The machine is still paid for: destroy it or wait for the timer."
  fi
  exit
fi
if [ "__ENGINE__" = basalt ]; then
  # Basalt runs only on Blackwell cards (RTX 50xx) and needs cuBLAS from CUDA 13, which this image lacks.
  ulimit -l unlimited 2>/dev/null || true
  echo "$(date -u) Installing Basalt"
  get() { curl -fsSL --retry 5 -o "/tmp/${1##*/}" "$1" && echo "$2  /tmp/${1##*/}" | sha256sum -c; }
  get https://github.com/jesdga95/basalt/releases/download/v0.10.0/basalt-v0.10.0-linux-x64.tar.gz 9770620da927d1cb6e6d3e0a5235f04f3cd12d49457ae837060ded0833251392
  get https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83
  mkdir -p /opt/basalt /opt/uv
  tar xzf /tmp/basalt-v0.10.0-linux-x64.tar.gz -C /opt/basalt --strip-components 1
  tar xzf /tmp/uv-x86_64-unknown-linux-gnu.tar.gz -C /opt/uv --strip-components 1
  cd /opt/basalt
  /opt/uv/uv sync --locked
  echo 'nvidia-cublas==13.8.2.12 --hash=sha256:21721774d8e7044debec3034ecc1a8cd22e173eb6dae5d7f5f8a014852382894' > /tmp/cublas.txt
  /opt/uv/uv pip install --no-deps --require-hashes -r /tmp/cublas.txt
  cublas=$(find .venv/ -name libcublas.so.13 | head -n 1)
  export LD_LIBRARY_PATH="$PWD/${cublas%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  bin/basalt doctor || true
  # The page answers before the model is loaded, so report readiness separately.
  (until curl -s -m 5 http://127.0.0.1:__PORT__/health | grep -Eq '"loaded": *true'; do sleep 2; done; echo "$(date -u) Basalt is ready") &
  waiter=$!
  echo "$(date -u) Starting Basalt"
  serve() { bin/basalt serve --model "/workspace/weights/$first" --alias __ALIAS__ --host 127.0.0.1 --port __PORT__ --gpu 0 --max-context __CONTEXT__ --max-running __PARALLEL__ --kv int8 --vision dynamic "$@"; }
  # Locking the n-gram table in RAM is faster but a container may forbid it.
  serve --ple-io ram || { echo "$(date -u) Stopped. Trying without the table in RAM."; serve --ple-io direct; } || true
  kill "$waiter" 2>/dev/null || true
  echo "$(date -u) Basalt stopped. The machine is still paid for: destroy it or wait for the timer."
  exit
fi
# Vast.ai replaces LD_LIBRARY_PATH, and the server then cannot find its own libraries in /app.
export LD_LIBRARY_PATH="/app${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
context_args=()
# Share the context across slots so one request can still use the full context when alone.
if [ __PARALLEL__ -gt 1 ]; then
  context_args+=(--kv-unified)
fi
serve() { /app/llama-server -m "$first" ${mmproj:+--mmproj "$mmproj"} --host 127.0.0.1 --port __PORT__ --fit on -c __CONTEXT__ -np __PARALLEL__ "${context_args[@]}" --alias __ALIAS__ "$@"; }
if [ "__ENGINE__" = mtp ]; then
  # The model drafts its own next tokens. If that does not start or fit, serve without it.
  serve --spec-type draft-mtp --spec-draft-n-max 2 && exit
  echo "$(date -u) Stopped with MTP. Starting without it."
fi
serve
