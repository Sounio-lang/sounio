# Generic SC hand derivations

Each row checks one complete module, including its unused items.

| Witness | Derivation |
|---|---|
| G0_forward_num | Lit supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_forward_knight | Knight supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_forward_gauss | Gauss supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_forward_pair | Lit and Pair supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_forward_discard | Lit and Drop supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_forward_unknown | Opaque supplies the annotated type. Abstract uses Var, so Apply substitutes that type verbatim. |
| G0_first | Proj selects the first field under Abstract; Apply substitutes b=num and c=the quantity type. |
| G0_second | Proj selects the second field under Abstract; Apply substitutes b=num and c=the quantity type. |
| G0_swap | Proj twice then Pair reverses the fields under Abstract; Apply substitutes b=num and c=the quantity type. |
| G0_nested | Var and inner Apply return b. Outer Apply replaces b by num. |
| G0_shared | Knight and Let bind q2 once. Both Apply results forward q2. Sub gives +1,−1 on q2, so Require releases. |
| G0_residues | Mul joins q2 into K and adds its residue to both sets. Apply supplies paths [1] and [2]. Pair preserves both. |
| G0_fresh_refusal | Mul creates distinct residues; Apply substitutes distinct paths. Sub joins nonempty K with unknown forms, so Require fails. |
| G0_bound_ok | Impl registers num. Apply checks Evidence for Mark before substitution. |
| G0_bound_absent | No impl matches the quantity. Apply checks Evidence for Mark before substitution. |
| G0_bound_pair | The num impl does not cover pairs. Apply checks Evidence for Mark before substitution. |
| G0_both | Apply obtains Mark from Impl and checks Other separately. Both dictionaries exist. |
| G0_missing | Apply obtains Mark from Impl and checks Other separately. Other evidence is absent. |
| G0_later_argument | Apply checks c even though Var only forwards b. Evidence for the pair fails. |
| G0_rigid_evidence | Abstract checks unused bad. Inner Apply requires Mark, absent from b’s binder. |
| G0_discard_precise | Var and Apply preserve the operand. Precise admits discarded. |
| G0_discard_exact | Var and Apply preserve the operand. Exact refuses the retained discard trace. |
| G0_missing_reason | Var and Apply preserve the operand. Drop requires a reason. |
| G0_empty_reason | Var and Apply preserve the operand. Drop rejects empty reason. |
| G0_trunc_source | Var and Apply preserve the operand. Truncate sees known nonempty A. |
| G0_trunc_method | Var and Apply preserve the operand. Truncate accepts the declared method. |
| G0_trunc_bad | Var and Apply preserve the operand. Truncate cannot resolve bogus. |
| G0_trunc_unknown | Var and Apply preserve the operand. Truncate schedules a runtime term check. |
| G0_reused_noise | Var and Apply preserve the operand. Independent addition sees q1 in both A sets. |
| G0_runtime_mix | Var and Apply preserve the operand. Runtime scalar mixing fails at the explicit surface boundary. |
| G1_view_omitted | Impl checks the result. Abstract and Method export the declared approximation; Apply retains it. |
| G1_view_NoK | Gauss has empty K. NoK hides A and exports empty K with the known empty raw form, which Apply preserves. |
| G1_view_Exact | Impl checks the result. Opaque has unknown sets, violating Exact before Abstract. |
| G1_omitted_require | Method hides A and hides K. require tests K or a released form. |
| G1_omitted_requireExact | Method hides A and hides K. requireExact tests both sets for emptiness. |
| G1_NoK_require | Method hides A and advertises empty K. require tests K or a released form. |
| G1_NoK_requireExact | Method hides A and advertises empty K. requireExact tests both sets for emptiness. |
| G1_exact_require | Impl forwards empty sets by Var. Method at abstract t exports two empty sets and []. require succeeds in the unused template. Lit types the entry. |
| G1_exact_requireExact | Impl forwards empty sets by Var. Method at abstract t exports two empty sets and []. requireExact succeeds in the unused template. Lit types the entry. |
| G1_dishonest | Knight introduces q2 in K. Impl fails NoK even though no user calls it. |
| G1_released_dishonest | Sub cancels coefficients for Require but retains q2 in K. Impl fails NoK. |
| G1_cancel_instance | Impl forwards q2 at this receiver. Method twice exposes two unknown forms, Sub retains none and Require refuses in Abstract. Inlining x twice would release q2. |
| G1_conditional_known | Impl on num proves K empty via Gauss. Method has visible num input, chooses NoK, and Require passes. |
| G1_conditional_rigid | Impl on num satisfies the conditional. Method sees rigid Self in Abstract, freezes omitted; Require lacks a guarantee. |
| G1_conditional_bad | Impl sees num as input so empty K is mandatory. Knight violates it. |
| G1_sealed_concrete | Var meets the ordinary signature exactly. Method seals the tracked result, forgetting both sets and the form. |
| G0_form_order | Apply forwards q2. Sub appends its negation; set union deduplicates q2, while the raw form retains both entries. |
| G1_two_methods | Gauss proves NoK for one, giving unknown A, empty K and the empty list. The omitted contract on two hides both sets and its form. Pair and Apply preserve the views in order. |
| G1_NoK_release | NoK contributes [] to Add. Sub leaves K={q2} with raw list [q2:1,q2:-1]. Quantity release sums to zero, so Require gives num. The former unknown form would propagate through Add and Sub and refuse E314. |
