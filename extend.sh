#!/bin/bash
# Moves the deletion timer on the rented machine. main.py uploads it and runs it over SSH:
#   start DEADLINE   start a new timer next to the old one, print its pid
#   drop PID         stop every deletion timer except PID
#   timer DEADLINE   the timer itself
set -u
getenv() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | head -n 1; }
call() { printf 'header = "Authorization: Bearer %s"\n' "$api_key" | curl -sS --max-time 20 -K - "$@" "https://console.vast.ai/api/v0/instances/$id/"; }
# The first timer is a subshell of onstart.sh, the only one there that ignores HUP. Later ones run this file.
timers() {
  local p args ignored
  for p in /proc/[0-9]*; do
    args=$(tr '\0' ' ' 2>/dev/null < "$p/cmdline") || continue
    case $args in
      "bash /root/onstart.sh ")
        ignored=$(sed -n 's/^SigIgn:[[:space:]]*//p' "$p/status" 2>/dev/null)
        [ $((16#${ignored:-0} & 1)) = 1 ] && echo "${p#/proc/} onstart" ;;
      "bash /root/extend.sh timer "*) echo "${p#/proc/} extend" ;;
    esac
  done
}
case ${1:-} in
  timer)
    deadline=$2 id=$(getenv CONTAINER_ID) api_key=$(getenv CONTAINER_API_KEY)
    trap '' HUP
    while [ "$(date +%s)" -lt "$deadline" ]; do sleep 5; done
    while true; do call -f -X DELETE || true; sleep 20; done ;;
  start)
    id=$(getenv CONTAINER_ID) api_key=$(getenv CONTAINER_API_KEY)
    [ -n "$id" ] && [ -n "$api_key" ] || { echo 'no machine key'; exit 1; }
    code=$(call -o /dev/null -w '%{http_code}')
    [ "$code" = 200 ] || { echo "the machine key was refused: $code"; exit 1; }
    found=$(timers)
    [ -n "$found" ] || { echo 'the old timer was not found'; exit 1; }
    [ "$(grep -c onstart <<< "$found")" -le 1 ] || { echo 'the old timer is ambiguous'; exit 1; }
    setsid nohup bash /root/extend.sh timer "$2" > /tmp/uncensored-timer.log 2>&1 < /dev/null &
    new=$!
    sleep 2
    timers | grep -qx "$new extend" || { kill "$new" 2>/dev/null; echo 'the new timer did not start'; exit 1; }
    echo "timer $new" ;;
  drop)
    timers | grep -qx "$2 extend" || { echo 'the new timer is gone'; exit 1; }
    timers | while read -r pid _; do [ "$pid" = "$2" ] || kill "$pid"; done
    sleep 1
    [ "$(timers)" = "$2 extend" ] || { echo 'the old timer is still running'; exit 1; }
    echo dropped ;;
  *) exit 2 ;;
esac
exit
