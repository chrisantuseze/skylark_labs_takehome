#!/usr/bin/env bash
# Clone pinned third-party repos into third_party/ (see THIRD_PARTY.md).
set -euo pipefail
cd "$(dirname "$0")/../third_party" 2>/dev/null || { mkdir -p "$(dirname "$0")/../third_party"; cd "$(dirname "$0")/../third_party"; }
fetch() {  # url dir commit
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q --depth 1 origin "$3" && git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse --short HEAD)"
}
fetch https://github.com/unitreerobotics/unitree_ros.git           unitree_ros           743b282fe037feace1e4a4b7e3439fbbdb16c4b6
fetch https://github.com/unitreerobotics/xr_teleoperate.git        xr_teleoperate        7e5026e4732cf166bcd1210d7958a75575d5fc95
fetch https://github.com/unitreerobotics/brainco_hand_service.git  brainco_hand_service  d71996b6999edb2f838a3dca3d9621429a2ef966
fetch https://github.com/unitreerobotics/unitree_mujoco.git        unitree_mujoco        1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
fetch https://github.com/google-deepmind/mujoco_menagerie.git      mujoco_menagerie      c78175e250ba36b0c131b8886bdce64eb77bb22a
