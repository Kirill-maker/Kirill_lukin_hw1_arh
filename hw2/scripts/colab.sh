#!/usr/bin/env bash
set -euo pipefail

apt-get update -qq
apt-get install -y -qq ocl-icd-opencl-dev opencl-headers opencl-clhpp-headers \
  clinfo cmake ninja-build > /dev/null

if [ ! -f /etc/OpenCL/vendors/nvidia.icd ]; then
  LIB=$(find /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu -name 'libnvidia-opencl.so.1' 2> /dev/null | head -n1)
  if [ -z "${LIB}" ]; then
    echo "libnvidia-opencl.so.1 не найдена: включите GPU в настройках среды" >&2
    exit 1
  fi
  mkdir -p /etc/OpenCL/vendors
  echo "${LIB}" > /etc/OpenCL/vendors/nvidia.icd
fi
clinfo -l

export HW2_GPU_VENDOR=nvidia
bash "$(dirname "$0")/run_all.sh" colab_nvidia
