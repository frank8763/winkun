#!/bin/bash
set -euo pipefail
entry="$1"
expected="$2"
invocation="$3"
deadline=$((SECONDS+12800))
while [ "$(systemctl --user show stage-t905-follow.service --property=ActiveState --value)" = active ]; do
    test "$(systemctl --user show stage-t905-follow.service --property=InvocationID --value)" = "$invocation"
    test "$SECONDS" -lt "$deadline"
    sleep 8
done
test "$(systemctl --user show stage-t905-follow.service --property=ActiveState --value)" = inactive
test "$(systemctl --user show stage-t905-follow.service --property=Result --value)" = success
test -f stage/runs/t817_direction_control/t906_author/LOCAL_READBACK.json
for role in register first cold design execute report; do
    test "$(sha256sum "$entry" | cut -d' ' -f1)" = "$expected"
    /home/linghu/miniconda3/envs/mk_mujoco/bin/python3 -B "$entry" "$role"
done
