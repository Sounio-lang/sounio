# Shared acquisition of L1 and L2. The caller sets root and uses fresh scratch.
build_l2() {
    local dir=$1 model=$root/bootstrap/model src=$root/bootstrap/roots/sporos
    local memory=${MSIZE:-268435456}
    install -m 700 "$root/bootstrap/roots/a/seed-a" "$dir/seed-a" || return 1
    "$dir/seed-a" < "$src/l1-0.hex" > "$dir/l1-0.spb" || return 1
    "$model/sporos_vm" "$dir/l1-0.spb" "$memory" < "$src/l1.sexp" > "$dir/l1.spb" || return 1
    "$model/spr1_check" < "$dir/l1.spb" || return 1
    "$model/sporos_vm" "$dir/l1.spb" "$memory" < "$src/l1.sexp" > "$dir/rebuilt.spb" || return 1
    cmp "$dir/l1.spb" "$dir/rebuilt.spb" || return 1
    "$model/sporos_vm" "$dir/l1.spb" "$memory" < "$src/l2.sexp" > "$dir/l2.spb" || return 1
    "$model/spr1_check" < "$dir/l2.spb"
}
