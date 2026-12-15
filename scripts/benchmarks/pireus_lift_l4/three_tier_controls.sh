#!/usr/bin/env bash
# Negative controls on scratch copies of the first Q20 module.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(cd "${1:?supply a three-tier build directory}" && pwd)
(cd "$dir" && sha256sum -c "$here/three_tier.sha256")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
ln -s "$dir/tiers-native-normal.ptx" .
for word in 10 11 14; do
  module=tiers-pure-normal.ptx
  cp "$dir/$module" "$module"
  case $word in
    10) sed -i '/st.global.s64 \[%in+80\]/i\    @%reject add.s64 %b0, %b0, 2;\n    @%reject st.global.s64 [%out+32], %b0;' "$module" ;;
    11) sed -i '/@%reject mov.b64 %weight, %saved5;/d' "$module" ;;
    14) sed -i '/audit_tiers:/a\    @%reject add.s64 %session, %session, 1;\n    @%reject st.global.s64 [%out+56], %session;' "$module" ;;
  esac
  if "$dir/events" --three-tier < "$dir/reference.bin" > check.log; then
    echo "Missed fault in word $word" >&2
    exit 1
  else
    rc=$?
  fi
  test "$rc" = 9
  grep -Fx "CPU_DIFF window lane word 96 0 $word" check.log
done
echo CONTROLS_PASS
