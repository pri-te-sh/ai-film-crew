#!/bin/bash
# Colab: installs Blender once, inside this project's own folder.
cd "$(dirname "$0")/.."; T0=$SECONDS; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo "cpus $(nproc)"; free -g | head -2
(apt-get update -qq && apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1) > apt.log 2>&1 && echo "apt ok" || { echo "apt FAILED"; tail -5 apt.log; } &
F=blender-5.2.3-linux-x64.tar.xz; SHA=78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec
if [ ! -x blender/blender ]; then
for U in https://download.blender.org https://mirror.clarkson.edu/blender https://mirrors.ocf.berkeley.edu/blender; do curl -fsSL --max-time 180 -o $F $U/release/Blender5.2/$F && break; done
echo "$SHA  $F" | sha256sum -c - || exit 1
mkdir -p blender && tar -xf $F -C blender --strip-components=1; fi
wait; echo "blender ready $((SECONDS-T0)) s"
