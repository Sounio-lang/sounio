#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
dir=tests/compiler/linear_refill
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LEAN_PATH="$tmp"
source scripts/lib/resolve_souc.sh
sounio_require_souc
case ${1:-} in
--kernel)
    "${LEAN_BIN:-lean}" -DwarningAsError=true -o "$tmp/BorrowSlots.olean" formal/BorrowSlots.lean | tee "$tmp/slots-audit"
    [[ $(grep -c "^'BorrowSlots\." "$tmp/slots-audit") == 4 ]]
    if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/slots-audit"; then exit 1; fi
    {
        sed -n '/^pub struct Name {/,/^}/p; /^pub fn name_eq(/,/^}/p; /^pub fn empty_name(/,/^}/p' self-hosted/parser/ast.sio
        sed '/^use parser::ast/d' self-hosted/check/borrow.sio
        cat "$dir/slot_storage.sio"
    } >"$tmp/slots.sio"
    "$SOUC_BIN" build "$tmp/slots.sio" -o "$tmp/slots"
    printf 'import BorrowSlots\n#eval BorrowSlots.rows\n' >"$tmp/slots-ref.lean"
    "${LEAN_BIN:-lean}" "$tmp/slots-ref.lean" >"$tmp/slots.expected"
    [[ $(wc -l <"$tmp/slots.expected") == 300 ]]
    echo BORROW_SLOTS_OK >>"$tmp/slots.expected"
    timeout 10 "$tmp/slots" >"$tmp/slots.out"
    diff -u "$tmp/slots.expected" "$tmp/slots.out"
    if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
        "$SOUC_BIN" build "$tmp/slots.sio" --target aarch64-linux -o "$tmp/slots.arm"
        timeout 10 qemu-aarch64 "$tmp/slots.arm" >"$tmp/slots.arm.out"
        diff -u "$tmp/slots.expected" "$tmp/slots.arm.out"
    fi
    echo BORROW_SLOTS_OK
    (cd formal
     "${LEAN_BIN:-lean}" -DwarningAsError=true -o "$tmp/LinearRefill.olean" LinearRefill.lean | tee "$tmp/audit"
     [[ $(grep -c "^'LinearRefill\." "$tmp/audit") == 55 ]]
     if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
     echo 'import LinearRefill' >"$tmp/option.lean"
     echo '#eval (List.range 65).forM fun i => IO.println (LinearRefill.optionRow i)' >>"$tmp/option.lean"
     "${LEAN_BIN:-lean}" "$tmp/option.lean" >"$tmp/option"
     [[ $(wc -l <"$tmp/option") == 65 ]]
     diff -u "../$dir/optionrows.expected" "$tmp/option"
     echo 'import LinearRefill' >"$tmp/table.lean"
     echo '#eval (List.range 256).forM fun i => IO.println (LinearRefill.row i)' >>"$tmp/table.lean"
     echo '#eval (List.range 512).forM fun i => IO.println (LinearRefill.exitRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 1024).forM fun i => IO.println (LinearRefill.matchRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 108).forM fun i => IO.println (LinearRefill.productRow i)' >>"$tmp/table.lean"
     echo '#eval LinearRefill.resultRows' >>"$tmp/table.lean"
     echo '#eval (List.range 120).forM fun i => IO.println (LinearRefill.viewRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 60).forM fun i => IO.println (LinearRefill.tupleRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 72).forM fun i => IO.println (LinearRefill.receiverRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 96).forM fun i => IO.println (LinearRefill.readRow i)' >>"$tmp/table.lean"
     echo '#eval (List.range 243).forM fun i => IO.println (LinearRefill.replayRow i)' >>"$tmp/table.lean"
     "${LEAN_BIN:-lean}" "$tmp/table.lean" >"$tmp/table"
     echo 'import LinearRefill' >"$tmp/forwards.lean"
     echo '#eval (List.range 288).forM fun i => IO.println (LinearRefill.forwardRow i)' >>"$tmp/forwards.lean"
     echo '#eval (List.range 256).forM fun i => IO.println (LinearRefill.callbackRow i)' >>"$tmp/forwards.lean"
     echo '#eval (List.range 864).forM fun i => IO.println (LinearRefill.birthRow i)' >>"$tmp/forwards.lean"
     "${LEAN_BIN:-lean}" "$tmp/forwards.lean" >"$tmp/expected"
     [[ $(wc -l <"$tmp/expected") == 1408 ]]
     echo 'projections ok' >>"$tmp/expected")
    [[ $(wc -l <"$tmp/table") == 2660 ]]
    # Compile the borrow module and the parser/checker name helpers verbatim.
    {
        sed -n '/^pub fn ast_once_temp(/,/^}/p; /^pub struct Name {/,/^}/p; /^pub fn name_eq_lit(/,/^}/p; /^pub fn name_eq(/,/^}/p; /^pub fn empty_name(/,/^}/p; /^pub fn make_name(/,/^}/p; /^pub fn ast_tuple_index(/,/^}/p' self-hosted/parser/ast.sio self-hosted/parser/projections.sio
        sed -n '/^fn tplet_index_name(/,/^}/p; /^fn tplet_temp_name(/,/^}/p' self-hosted/parser/stmts.sio
        sed -n '/^fn checker_name_is_destructure_temp(/,/^}/p; /^fn checker_product_field_matches(/,/^}/p' self-hosted/check/check.sio
        sed '/^use parser::ast/d' self-hosted/check/borrow.sio
        sed -n -E '/^fn (lower_name_tuple_index|lower_pack_result_kinds|lower_unpack_result_kind)\(/,/^}/p' self-hosted/ir/lower.sio
        cat "$dir/kernel.sio"
    } >"$tmp/check.sio"
    "$SOUC_BIN" build "$tmp/check.sio" -o "$tmp/check"
    timeout 10 "$tmp/check" >"$tmp/native"
    diff -u "$tmp/table" "$tmp/native"
    if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
        "$SOUC_BIN" build "$tmp/check.sio" --target aarch64-linux -o "$tmp/arm"
        timeout 10 qemu-aarch64 "$tmp/arm" >"$tmp/qemu"
        diff -u "$tmp/table" "$tmp/qemu"
    fi
    # Exercise the actual split emitter, type tables, fixed point and
    # projection checker on constructed ASTs, independently of bootstrap.
    {
        sed -n '/^pub struct Span {/,/^}/p' self-hosted/lexer/span.sio
        awk '/^pub (struct|enum) / { printing=1 } printing { print } /^}|^pub struct NodeId / { printing=0 }' self-hosted/parser/ast.sio
        sed -n '/^pub fn empty_path(/,/^}/p; /^pub fn name_eq_lit(/,/^}/p; /^pub fn name_eq(/,/^}/p; /^pub fn empty_name(/,/^}/p; /^pub fn make_name(/,/^}/p; /^pub fn ast_tuple_index(/,/^}/p' self-hosted/parser/ast.sio self-hosted/parser/projections.sio
        sed -n '/^pub fn mk_expr(/,/^}/p' self-hosted/parser/parser.sio
        sed -n '/^fn empty_pattern(/,/^}/p' self-hosted/parser/patterns.sio
        sed -n '/^var TPLET_PENDING:/,/^impl Parser {/ { /^impl Parser {/!p; }' self-hosted/parser/stmts.sio
        sed -n '/^fn checker_name_is_destructure_temp(/,/^}/p; /^fn checker_product_field_matches(/,/^}/p; /^fn checker_split_count(/,/^}/p' self-hosted/check/check.sio
        sed -n '/^let VISIBILITY_PRIVATE:/p; /^pub fn visibility_private(/,/^}/p' self-hosted/parser/ast.sio
        sed -n -E '/^pub (enum TypeKind|struct TypeEntry|struct TypeEntryList) \{/,/^}/p; /^pub fn (ty_fn|ty_ref|ty_ref_with_idx|ty_ref_mut|ty_ref_mut_with_idx|ty_error|empty_type_entry|ty_unknown|ty_i64|ty_unit|ty_named|ty_tuple)\(/,/^}/p' self-hosted/check/types.sio
        sed -n -E '/^pub struct (EnumTable|EnumInfo|VariantInfo|VariantInfoList|FieldInfo|FieldInfoList|StructInfo|StructTable|FnParamInfo|FnParamList|FnSig|FnSigTable|FnSigChunk) \{/,/^}/p; /^(pub )?fn (fn_sig_table_alloc|fn_sig_chunk_alloc|fn_sig_table_chunk_for|fn_sig_table_add|fn_sig_table_find_method|fn_sig_table_find_method_semantic|enum_table_alloc|enum_table_find|enum_table_get|enum_table_add|empty_enum_info|struct_table_alloc|struct_table_add|struct_table_find|empty_struct_info|fn_sig_table_get|empty_fn_sig)\(/,/^}/p' self-hosted/check/defs.sio
        sed '/^use parser::ast/d' self-hosted/check/borrow.sio
        echo 'impl Span {'
        sed -n '/^    pub fn dummy(/,/^    }/p' self-hosted/lexer/span.sio
        echo '}'
        sed -n '/^pub fn dummy_type_expr(/,/^}/p' self-hosted/parser/parser.sio
        sed -n '/^struct S3bOrigin {/,/^}/p; /^var S3B_ORIGIN_HEAD:/p' self-hosted/check/check.sio
        sed -n -E '/^fn (checker_product_fallback|checker_product_covered|checker_opposite_tests|checker_read_callable|checker_merge_callable_ids|checker_record_back|checker_replay_covered|checker_finish_loop|checker_current_callable|checker_replace_callable|checker_record_exit|checker_fn_sig_has_effect|checker_fn_sig_effects_compatible|checker_join_callable|checker_callback_loses_owner|s3b_origin_record|s3b_origin_find|s3b_find_template_method|checker_template_receiver_id|expr_opt_get|checker_direct_receiver|checker_receiver_loan_name|checker_explicit_loan_name|checker_release_receiver|checker_declared_receiver|checker_receiver_action|checker_tuple_projection|checker_deref_action|checker_borrowed_container|checker_payload_view|call_ref_inner_or_self|checker_variant_transfer|checker_standard_sum_type|checker_variant_mode|checker_owned_mode|checker_product_transfer|checker_propagate_product_modes)\(/,/^}/p' self-hosted/check/check.sio
        sed -n -E '/^pub struct (StructLayoutEntry|StructLayoutTable|StructFieldEntry) \{/,/^}/p; /^pub fn (ir_empty_name|ir_name_eq|empty_struct_field_entry|empty_struct_layout_entry|empty_struct_layout_table)\(/,/^}/p; /^pub let IR_NAME_POOL_MAX:/,/^pub fn ir_name_id_eq\(/ { /^pub fn ir_name_id_eq\(/!p; }' self-hosted/ir/ir.sio
        sed -n -E '/^fn (lower_opt_payload_struct_base|lower_resolve_result_kind|lower_struct_layout_index_of|lower_pack_result_kinds|lower_unpack_result_kind)\(/ { p; /}$/! { :next; n; p; /^}/!b next; } }' self-hosted/ir/lower.sio
        sed -n -E '/^pub var GLOBAL_CONST_NAME_(HASHES|COUNT):/p; /^pub fn (ast_name_hash|ast_is_global_const_name)\(/,/^}/p' self-hosted/parser/ast.sio
        sed -n -E '/^fn (checker_standard_sum_missing|checker_copy_string_list_to_name|checker_copy_string_list_tail_to_name)\(/,/^}/p' self-hosted/check/check.sio
        sed -n '/^pub fn ast_forwards_callback_once(/,/^}/p; /^pub fn ast_once_/,/^}/p; /^pub fn ast_callback_index(/,/^}/p; /^pub fn ast_callback_arguments(/,/^}/p' self-hosted/parser/projections.sio
        sed -n '/^struct CallbackScope {/,/^}/p; /^fn pattern_list_count(/,/^}/p; /^fn checker_invokes_callback_once(/,/^}/p; /^fn checker_once_/,/^}/p' self-hosted/check/check.sio
        sed -n '/^pub struct IrRegList {/,/^}/p' self-hosted/ir/ir.sio
        sed -n -E '/^var LOWER_HOF_TRANSPARENT_/p; /^var LOWER_HOF_ORDER:/p; /^fn (fo_name_hash|ir_reg_list_prepend|lower_hof_plan|lower_hof_same_order|lower_hof_ordered_regs|lower_hof_transparent_known|lower_hof_transparent_note|lower_fn_def_is_transparent_hof_ast|captured_fn_is_transparent_hof)\(/,/^}/p' self-hosted/ir/lower.sio
        sed -n -E '/^(pub )?fn (compat_invariant_name_prefix|compat_invariant_rank|compat_invariant_same_frame|int_width_family|int_widths_compatible|compat_epsilon_subsumes|types_compatible|types_compatible_inner|tuple_types_compatible|is_error_or_unknown)\(/,/^}/p' self-hosted/check/compat.sio
        sed -n -E '/^pub fn (is_seq_type|wide_float_format_identity_compatible)\(/,/^}/p' self-hosted/check/types.sio
        sed -n -E '/^var KF_(SET|COUNT|ZERO):/p; /^pub fn (kf_released|knight_ks_effective)\(/,/^}/p' self-hosted/check/noise_sets.sio
        sed -n -E '/^const (PROVENANCE_KIND_|VALIDITY_KIND_)/p; /^pub struct (Provenance|Validity|KnowledgeMeta) \{/,/^}/p; /^pub fn (knowledge_meta_from_ty|knowledge_meta_default|knowledge_meta_validity|knowledge_meta_provenance|provenance_subsumes|provenance_is_trusted|provenance_new|validity_subsumes|validity_from_type_entry|validity_always|validity_unsatisfiable|validity_duration|validity_until|validity_while_pred)\(/,/^}/p' self-hosted/check/epistemic.sio
        sed -n -E '/^pub struct FnParamListHandle \{/,/^}/p; /^fn (fn_param_list_handle|fn_param_list_handle_get|checker_types_compatible_table_deep|checker_fn_sig_params_compatible_table_deep|checker_fn_types_structurally_compatible_table|checker_store_callable)\(/,/^}/p' self-hosted/check/check.sio
        sed -n '/^pub fn empty_fn_param_info(/,/^}/p' self-hosted/check/defs.sio
        cat "$dir/projections.sio"
    } >"$tmp/projections.sio"
    "$SOUC_BIN" build "$tmp/projections.sio" -o "$tmp/projections"
    timeout 10 "$tmp/projections" >"$tmp/host-ast"
    diff -u "$tmp/expected" "$tmp/host-ast"
    if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
        "$SOUC_BIN" build "$tmp/projections.sio" --target aarch64-linux -o "$tmp/projections.arm"
        timeout 10 qemu-aarch64 "$tmp/projections.arm" >"$tmp/arm-ast"
        diff -u "$tmp/expected" "$tmp/arm-ast"
        bash scripts/ci/arm64_indirect_gate.sh
    fi
    echo LINEAR_REFILL_KERNEL_OK
    ;;
--language|--language-arm64)
    build_flags=()
    runner=()
    arch=native
    if [[ $1 == --language-arm64 ]]; then
        arch=aarch64-linux
        build_flags=(--target "$arch")
        runner=(qemu-aarch64)
    fi
    # An explicit borrow of a projected linear field must not acquire
    # another reference layer through the automatic read view.
    for name in status transport;do
        src="tests/run-pass/phonon_factor_$name.sio"
        "$SOUC_BIN" build "$src" "${build_flags[@]}" -o "$tmp/$name" >"$tmp/log" 2>&1 ||
            { cat "$tmp/log" >&2; exit 1; }
        timeout 60 "${runner[@]}" "$tmp/$name" >"$tmp/$name.stdout"
        grep -Fx "PHONON_FACTOR_${name^^}_PASS" "$tmp/$name.stdout"
    done
    positives=0
    negatives=0
    failures=0
    cases=0
    accept() {
        local src=$1 expected=$2 actual
        positives=$((positives+1))
        cases=$((cases+1))
        if "$SOUC_BIN" build "$src" "${build_flags[@]}" -o "$tmp/out$cases" >"$tmp/log" 2>&1 &&
           actual=$(timeout 10 "${runner[@]}" "$tmp/out$cases") && [[ $actual == "$expected" ]]; then
            echo "PASS $src"
        else
            echo "FAIL $src expected '$expected', got '${actual:-no output}'" >&2
            cat "$tmp/log" >&2
            failures=$((failures+1))
        fi
    }
    reject() {
        negatives=$((negatives+1))
        local src=$1 code=$2 allowed=${3:-$2} note=${4:-} rc=0
        cases=$((cases+1))
        "$SOUC_BIN" build "$src" "${build_flags[@]}" -o "$tmp/out$cases" >"$tmp/log" 2>&1 || rc=$?
        if (( rc > 0 && rc < 126 )) && [[ ! -e "$tmp/out$cases" ]] &&
           grep -Fq "error[$code]" "$tmp/log" &&
           { [[ -z $note ]] || grep -Fq "$note" "$tmp/log"; } &&
           ! grep -E 'error\[E[0-9]+\]' "$tmp/log" | grep -Ev "error\[($allowed)\]" >/dev/null; then
            echo "PASS $src $code"
        else
            echo "FAIL $src expected $code and no executable, compiler status $rc" >&2
            cat "$tmp/log" >&2
            failures=$((failures+1))
        fi
    }
    accept "$dir/nested.sio" '10 11 12 13'
    accept "$dir/payload.sio" 42
    accept "$dir/pair.sio" '13 26'
    accept "$dir/exits.sio" '42 43'
    {
        head -2 "$dir/exits.sio"
        echo 'fn choose(first: bool) -> i64 with Mut {'
        echo '    let evidence = Evidence { serial: 42 }'
        for ((i=0;i<19;i++));do echo 'if first {';done
        echo 'consume(evidence)'
        for ((i=0;i<19;i++));do echo '} else { consume(evidence) + 1 }';done
        echo '}'
        sed -n '/^fn main/,$p' "$dir/exits.sio"
    } >"$tmp/deep.sio"
    accept "$tmp/deep.sio" '42 43'
    reject "$dir/divergent.sio" E040
    reject "$dir/lost.sio" E040
    reject "$dir/guard.sio" E039
    sed "s/while i < 3 {/loop {/" "$dir/continue.sio" >"$tmp/loop.sio"
    reject "$tmp/loop.sio" E039
    for kind in break continue; do
        reject "$dir/$kind.sio" E039
        sed 's/while i < 3 {/for j in 0..3 {/' "$dir/$kind.sio" >"$tmp/for-$kind.sio"
        reject "$tmp/for-$kind.sio" E039
        sed "s/{ continue }/{ $kind }/" "$dir/local.sio" >"$tmp/local-$kind.sio"
        reject "$tmp/local-$kind.sio" E040
    done
    accept "$dir/match.sio" '42 43 44'
    accept "$dir/match_bool.sio" "42 43 43"
    accept "$dir/match_read.sio" '42 43 44'
    accept "$dir/match_break.sio" '42 43 44'
    accept "$dir/match_affine.sio" 7
    reject "$dir/match_drop.sio" E040
    reject "$dir/match_wild.sio" E040
    reject "$dir/match_miss.sio" E040
    # The guard must be rejected even if its failed path also reports
    # a surviving strict binding at function exit.
    reject "$dir/match_guard.sio" E039 'E039|E040'
    for kind in tuple record split recordsplit; do
        accept "$dir/$kind.sio" 49
    done
    accept "$dir/nested_product.sio" 52
    reject "$dir/temp.sio" E039
    reject "$dir/tuplereuse.sio" E039
    for kind in recordomit skip recordskip packetdrop projection; do
        reject "$dir/$kind.sio" E040
    done
    sed 's/let x = match.*/let x = 0/' "$dir/tuple.sio" >"$tmp/drop.sio"
    reject "$tmp/drop.sio" E040
    sed 's/let x = match.*/let x = match packet { _ => 0 }/' "$dir/tuple.sio" >"$tmp/wild.sio"
    reject "$tmp/wild.sio" E040
    sed 's/^linear struct/affine struct/' "$tmp/drop.sio" >"$tmp/affine_drop.sio"
    accept "$tmp/affine_drop.sio" 0
    sed 's/^linear struct/affine struct/' "$dir/tuplereuse.sio" >"$tmp/affine_reuse.sio"
    reject "$tmp/affine_reuse.sio" E268
    accept "$dir/enum.sio" 42
    accept "$dir/enumnamed.sio" 49
    accept "$dir/option.sio" 42
    accept "$dir/result.sio" 42
    accept "$dir/result_err.sio" 42
    accept "$dir/result_both.sio" '42 19'
    accept "$dir/result_scalar.sio" '42 19'
    for kind in enumreuse opalias optionreuse; do
        reject "$dir/$kind.sio" E039
    done
    for kind in enumdrop enumomit enumtag enumwild optiondrop; do
        reject "$dir/$kind.sio" E040
    done
    reject "$dir/enumaff.sio" E268
    reject "$dir/optionmiss.sio" E280
    reject "$dir/refmiss.sio" E280
    for kind in refread refexplicit readenum readrecord readoption readtuple; do
        accept "$dir/$kind.sio" 4242
    done
    for kind in refmove refmut refnested; do
        reject "$dir/$kind.sio" E038
    done
    for kind in refenum refrecord refoption reftuple; do
        reject "$dir/$kind.sio" E009
    done
    accept "$dir/readtag.sio" 742
    reject "$dir/badtupleidx.sio" E047
    reject "$dir/badtuplename.sio" E047
    for kind in method methodchain; do
        accept "$dir/$kind.sio" 42
    done
    for kind in methodread methodborrow methodmut methodvia methodderef; do
        accept "$dir/$kind.sio" 4242
    done
    for kind in methodreuse methodafter methodnestedreuse; do
        reject "$dir/$kind.sio" E039
    done
    for kind in methodref methodupgrade methoddereftake; do
        reject "$dir/$kind.sio" E038
    done
    reject "$dir/methodalias.sio" E038 'E038|E040'
    reject "$dir/methodtemp.sio" E040
    reject "$dir/methodaffine.sio" E268
    reject "$dir/methodimmutable.sio" E003
    for kind in once directcb fnarg forwardlit freecb forwardreturn; do
        accept "$dir/$kind.sio" 42
    done
    accept "$dir/forward.sio" 49
    accept "$dir/forwardchain.sio" 79
    accept "$dir/forwardorder.sio" 115
    accept "$dir/forwardtransform.sio" 128
    accept "$dir/forwardlocals.sio" 128
    accept "$dir/forwardtuple.sio" 128
    accept "$dir/forwardrecord.sio" 128
    accept "$dir/forwardmatch.sio" 128
    accept "$dir/forwardsum.sio" 115
    reject "$dir/forwardsumowner.sio" E009 "E009|E478" "a closure with linear captures"
    grep -Fq "error[E478]" "$tmp/log"
    reject "$dir/forwardmatchskip.sio" E009 E009 "a closure with linear captures"
    reject "$dir/forwardrecordskip.sio" E009 E009 "a closure with linear captures"
    reject "$dir/forwardtupleduplicate.sio" E009 E009 "a closure with linear captures"
    reject "$dir/forwardlocalsunused.sio" E009 E009 "a closure with linear captures"
    accept "$dir/forwardbranch.sio" 113
    accept "$dir/calleealias.sio" 79
    accept "$dir/calleechoice.sio" 4920
    accept "$dir/guardforward.sio" 4920
    accept "$dir/matchticket.sio" 842
    sed '/print_int(via/a\    print_int(read(selector))' "$dir/matchticket.sio" >"$tmp/replayticket.sio"
    reject "$tmp/replayticket.sio" E039
    accept "$dir/forwardfield.sio" 77
    sed "s/relay(f,b.control) + take_pair(b.group)/relay(f,b.group.left) + take(b.control) + take(b.group.right)/" "$dir/forwardfield.sio" >"$tmp/stalefield.sio"
    reject "$tmp/stalefield.sio" E039
    for kind in twice lostcb forwardtwice forwardlittwice forwardreplace; do
        reject "$dir/$kind.sio" E009 E009 "a closure with linear captures"
    done
    reject "$dir/fnargreuse.sio" E039
    reject "$dir/forwardreuse.sio" E039
    accept "$dir/selectfn.sio" 42
    accept "$dir/selectlive.sio" 171742421742
    accept "$dir/matchlive.sio" 171742421742
    accept "$dir/stackcall.sio" 4542
    accept "$dir/retplain.sio" 4243
    accept "$dir/repl.sio" 421717
    accept "$dir/replboth.sio" 421717
    accept "$dir/cbdom.sio" 42171717
    accept "$dir/cblater.sio" 424342
    accept "$dir/cbearlier.sio" 424342
    accept "$dir/cbnestedfresh.sio" 4342444344
    reject "$dir/cbnestedstale.sio" E039
    accept "$dir/cbdomarms.sio" 42171717
    accept "$dir/cbexitwrite.sio" 421717
    for kind in cbbackread cbpartial cbzero cbbackexit cbcarrybreak; do
        reject "$dir/$kind.sio" E039
    done
    accept "$dir/replann.sio" 421717
    accept "$dir/replalias.sio" 42421717
    reject "$dir/replaliasbad.sio" E039
    reject "$dir/retobsann.sio" E008
    for kind in replbad replif replmatch; do
        reject "$dir/$kind.sio" E039
    done
    # Rejection keeps the old callback, whose owner is then consumed.
    reject "$dir/repllinear.sio" E002 'E002|E039' 'error[E039]'
    reject "$dir/replisolated.sio" E002
    accept "$dir/readoptzero.sio" 42099
    accept "$dir/readoptinline.sio" 42994299
    accept "$dir/optionrows.sio" "$(cat "$dir/optionrows.expected")"
    accept "$dir/matchloan.sio" 4242
    reject "$dir/matchalias.sio" E038
    reject "$dir/matchescape.sio" E038
    accept "$dir/methodmutborrow.sio" 4242
    for kind in retobs retobsenv retobsexp; do
        reject "$dir/$kind.sio" E008
    done
    accept "$dir/matchfn.sio" 42
    reject "$dir/selectread.sio" E039
    reject "$dir/matchread.sio" E039
    accept "$dir/cbread.sio" 4242
    accept "$dir/cbrepeat.sio" 424242
    accept "$dir/cbfresh.sio" 421717
    accept "$dir/cbunrelated.sio" 174242
    for kind in cbafter cbrefill cbargs cbmethod cbpair cbforward; do
        reject "$dir/$kind.sio" E039
    done
    reject "$dir/cbaffine.sio" E268
    accept "$dir/cbflow.sio" 42174242
    accept "$dir/cblocal.sio" 424344
    accept "$dir/cbbreak.sio" 4243
    accept "$dir/cbstable.sio" 424242
    for kind in cbjoin cbloop cbcontinue cbbreakafter cbwhile; do
        reject "$dir/$kind.sio" E039
    done
    # Move existing controls past the old inline boundary without changing
    # their obligations. The original short programs still run above.
    awk 'BEGIN { for (i=0;i<256;i++) print "    let padding" i " = " i }' >"$tmp/padding"
    for test in cbflow cbwhile cbaffine cbjoin cbstable cbfresh methodalias matchalias; do
        sed "/^fn main()/r $tmp/padding" "$dir/$test.sio" >"$tmp/wide_$test.sio"
    done
    accept "$tmp/wide_cbflow.sio" 42174242
    accept "$tmp/wide_cbstable.sio" 424242
    accept "$tmp/wide_cbfresh.sio" 421717
    reject "$tmp/wide_cbwhile.sio" E039
    reject "$tmp/wide_cbjoin.sio" E039
    reject "$tmp/wide_cbaffine.sio" E268
    reject "$tmp/wide_methodalias.sio" E038 'E038|E040'
    reject "$tmp/wide_matchalias.sio" E038
    accept tests/run-pass/affine_track_capacity.sio ''
    sed '/if spend(a128)/i\    let first = spend(a128)' tests/run-pass/affine_track_capacity.sio >"$tmp/double.sio"
    reject "$tmp/double.sio" E268
    reject tests/compile-fail/projected_path_capacity.sio E275
    sed -E 's/a{190}/a/g;s/b{190}/b/g' tests/compile-fail/projected_path_capacity.sio >"$tmp/short_path.sio"
    accept "$tmp/short_path.sio" ''
    awk 'BEGIN { for (i=0;i<256;i++) print "    let obj" i " = " (i==0 ? "obj" : "obj" (i-1)) }' >"$tmp/aliases"
    sed -e "/let obj = Choice/r $tmp/aliases" -e 's/let saved = obj/let saved = obj255/' "$dir/forwardstored.sio" >"$tmp/long_chain.sio"
    accept "$tmp/long_chain.sio" 4920
    echo "linear refill cases=$cases failures=$failures target=$arch positive=$positives negative=$negatives"
    [[ $cases == 200 && $positives == 93 && $negatives == 107 && $failures == 0 ]]
    echo LINEAR_REFILL_LANGUAGE_OK
    ;;
*) exit 2 ;;
esac
