root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root/external/Xiaomi-Robotics-1/xr1:$root/xr1${PYTHONPATH:+:$PYTHONPATH}"
