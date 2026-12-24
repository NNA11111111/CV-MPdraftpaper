#!/usr/bin/env bash
# Tải 17 checkpoint (khoảng 32 MB) vào du_lieu/checkpoint.
# Cách dùng: NGUON=<địa chỉ thư mục chứa checkpoint> bash kiem_chung/tai_checkpoint.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D="${1:-du_lieu/checkpoint}"; mkdir -p "$D"
B="${NGUON:?Hãy đặt biến NGUON là địa chỉ thư mục chứa checkpoint}"
tai() { curl -sfL --retry 3 -o "$D/$1.pth" "$B/$2/best.pth" && echo "đã tải $1"; }
for s in 100 101 102; do
  tai "CleanAux_s$s" "notebook_18/s$s/C_FULL_crop15"
  tai "WBST_s$s"     "notebook_18/s$s/P3_SF_FULL_crop15"
done
for s in 100 101 102 105; do
  tai "MAST_s$s" "notebook_18/s$s/R7_SC_FULL_crop15"
  tai "CE_s$s"   "notebook_21/s$s/CE_CLEAN_FULL_crop15"
done
for s in 100 101 105; do
  tai "NoGate_s$s" "notebook_22/s$s/runs/R7_SC_NOGATE_FULL_crop15"
done
