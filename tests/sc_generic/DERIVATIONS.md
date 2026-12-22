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
| G1_cancel_instance | Var at top is tracked. Two omitted holes in Abstract hide both forms. Sub retains unknown K and form, so Require fails E314 even though the concrete quantity would cancel if inlined. |
| G1_conditional_known | Impl on num proves K empty via Gauss. Method has visible num input, chooses NoK, and Require passes. |
| G1_conditional_rigid | Impl on num satisfies the conditional. Method sees rigid Self in Abstract, freezes omitted; Require lacks a guarantee. |
| G1_conditional_bad | Impl sees num as input so empty K is mandatory. Knight violates it. |
| G1_sealed_concrete | Knight exactly meets the fixed ordinary signature at the representative. Closed Method seals its known K and singleton form to top. G1_self_result_some_knowledge exercises the separate Self-result rule. |
| G0_form_order | Apply forwards q2. Sub appends its negation; set union deduplicates q2, while the raw form retains both entries. |
| G1_two_methods | Gauss proves NoK for one, giving unknown A, empty K and the empty list. The omitted contract on two hides both sets and its form. Pair and Apply preserve the views in order. |
| G1_NoK_release | NoK contributes [] to Add. Sub leaves K={q2} with raw list [q2:1,q2:-1]. Quantity release sums to zero, so Require gives num. The former unknown form would propagate through Add and Sub and refuse E314. |
| G1_one_dictionary | Each Apply obtains Read evidence from the same Knowledge head for a different closed type. Both dispatches widen to top and Lit gives num at each. |
| G1_product_empty | Independently match q1 and q2. At the top pair Add is tracked. At the conditional pair Add joins two empty K sets. Both actual K sets are empty, so enter at the second representative and export NoK, including []. |
| G1_product_live | The same dictionary passes both declaration checks. The Knight leaf has nonempty K, selecting top entry and the omitted view for the whole pair. |
| G1_product_require | Both leaves provide empty-K evidence. Add proves empty result K at the conditional representative. Require admits the exported NoK. |
| G1_closed_binary_mismatch | Closed dispatch requires both Self occurrences to equal the q1 annotation. The q2 operand fails equality before entry. |
| G1_refuse_top_NoK | Var at the top representative has unknown K. It meets tracked shape but fails unconditional NoK during declaration. |
| G1_refuse_top_require | At declaration x is tracked with unknown K and no form. Require lacks both admission premises and reports E314 before run. |
| G1_self_result_some_knowledge | At top entry Add joins unknown sets and retains an unknown form. Its top tracked type meets the Self result by reflexivity. Closed dispatch at the q2 Knight type seals the result to top. |
| G1_refuse_closed_head | A closed tracked annotation in a head is E315 at declaration even when no earlier impl exists. |
| G1_duplicate_head | The pair heads and reason strings are identical. The second (Read,head) registration is refused. |
| G1_residual_trunc | Truncate on top retains x’s type and its runtime guard. The omitted view is top. Static entry succeeds; the preserved zero-coefficient term would trip E350 at runtime. |
| G1_widen_apply | The q1 operand widens to top before binding x. The explicit Apply operand equals the top parameter in the checked body; Lit and the ordinary signature give num. |
| G1_widen_fixed_result | Binding x at top makes Var exactly equal the fixed ordinary result. Sealing that annotation again yields top. |
| G1_second_check_fails | At top Apply matches exactly and returns Gauss. At the second representative x has empty K rather than unknown K. Apply fails operand equality inside the required second check, so Impl refuses here. |
| G1_pair_head | The closed pair matches the head leaf by leaf, including the reason. Only its tracked leaf widens. Both projections select it, proving empty K at the second representative. All three actual leaves qualify, so Method exports NoK. |
| G1_conditional_mixed_rigid | The second Self operand is rigid. Independent matching at Knowledge requires a visibly tracked operand there, so Method has no derivation in Abstract. |
| G1_product_rigid_condition | Dispatch has binder evidence and matches the pair exactly. Its rigid second leaf gives no empty-K evidence. The frozen omitted result fails Require. |
| G1_fixed_input_leaf | At both representatives snd selects the fixed Knight type. The second check types, and the fixed nonempty K makes the conditional obligation vacuous. The actual input has the same fixed leaf, so Method exports the omitted view. |
| G1_self_result_gauss | Gauss gives K[{q1};{};[]], strictly below top at the Self leaf. Method accepts a Knight operand and seals the result to top. |
| G1_self_result_wrong_shape | Lit gives num, which is incomparable with the tracked top at the Self position. Impl fails E315 before run. |
| G1_self_result_num_exact | The head num substitutes num for Self. Gauss yields a tracked type, so exact result equality fails at the impl (E315). |
| G1_self_result_pair_head | Self expands to a pair. Gauss refines tracked top in the first field. Proj in the second field preserves the exact discard reason. Closed dispatch seals the first field and retains D("sample"). |
| G1_self_result_fixed_leaf | Let binds both fields to the same Gauss type. It is strictly below top in the Self field, but the explicitly written K[?;?;?] requires equality in the other field. Impl fails E315 there. |
| G1_precise_mul_gauss | Mul is tracked at top. At the conditional representative both K sets are empty, so its residue can enter only A and the result K is empty. Abstract obtains the method from Mul and empty-K evidence for both T leaves from Precise. NoK passes Require. At Apply, the Knowledge head matches and the Gauss type has empty K. |
| G1_precise_mul_unbound | Removing only Precise leaves the Mul dictionary available. Neither T leaf proves empty K at Abstract, so Method freezes omitted and Require fails E314 before the Gauss application. |
| G1_precise_mul_live | Abstract checks against both bounds. At Apply the Knight type matches the Mul head, but its K contains q2. Evidence for Precise fails E315 before the operand. |
| G1_precise_mul_unknown | Mul matches the tracked argument. Unknown K fails the structural Precise check at Apply. |
| G1_precise_mul_view | Each T leaf supplies Precise evidence, so the conditional hole exports NoK. The Gauss argument satisfies both bounds. The caller prints unknown A, empty K and the known empty form. |
| G0_precise_pair | Require types under the binder, but (num,num) has no scalar Precise evidence. Apply fails before the pair can reach Require. |
| G0_precise_num | Binder evidence admits Require. The closed num type satisfies Precise and uses the numeric Require premise. |
| G0_precise_discard | Drop gives exactly the annotated discard trace. Precise accepts D("sample"); precise admission at the scalar boundary yields the center as num. |
| G0_precise_gauss | Gauss matches the annotated tracked type. Known empty K suffices for Precise and discharges the tracked Require premise despite nonempty A. |
| G0_precise_forbid_impl | Precise is already in scope and accepts num structurally. Impl refuses any attempt to register a dictionary for the built-in, even an empty one. |
| G0_precise_exact | Abstract sees a rigid Precise scalar, which may carry aleatory sources or a discard trace. RequireExact fails E230 before the num call. |
| G0_precise_parameters | Projection recovers T and U. Each nested Apply obtains Precise from its respective binder and returns num. The outer Apply checks num and D separately. Pair constructs the two results. |
| G0_precise_released | The two quantity coefficients cancel for Require, but Sub retains q2 in K. Apply therefore refuses the explicit type argument at Precise evidence. |
| G0_precise_forward_missing | Inner Apply checks the explicit rigid T. Its binder supplies no Precise evidence. Abstract fails before the outer num instance. |
| G1_precise_seal | The ordinary Self result permits Knight at its Knowledge leaf. Method exports seal(T); the promise about T does not apply to this opaque result. Require has no guarantee and refuses at Abstract. |
| G1_precise_wildcard | Method with explicit Knowledge dispatch needs two visibly tracked operands. Even with Precise and Mul in the binder each operand is rigid T. Method fails its input match before any Widen. |
| G0_inverted_knight | The sole declaration is globally consistent, but the local Knight premise fails because 2 > 0, giving E314. |
| G0_large_coefficient_live | Scaling twice gives q2 coefficient 2^32 × 2^32 = 2^64. Its normalized coefficient is nonzero and K contains q2, so Require refuses E314. |
| G0_large_coefficient_cancel | Let shares q2. Sub contributes +2^64 and −2^64 for that releasing identity, giving exactly zero after normalization. Require returns num. |
| G0_runtime_mix_nums | Both Lit operands are num. runtimeMix requires a tracked first operand, so the shape fails E315. |
| G0_runtime_mix_tracked | Gauss types both operands as tracked. The second operand must be num, so runtimeMix refuses E315. |
| G1_exact_sealed | Rigid dispatch obtains Read from T and exports seal(T). RequireExact has no exactness evidence for that sealed result and refuses E230 while checking the unused template. |
| G0_unknown_k_known_form | Unknown K admits q2 in the parameter form. Sub retains Unknown K and concatenates q2:+1 and q2:−1. Their shared quantity releases under Require, so the template checks and Lit gives num at run. |
| G1_permuted_methods | The impl supplies both names once. By name, Lit meets one and Gauss meets two with empty K. Dispatch at num exports the NoK view with unknown A and empty raw form. |
| G1_duplicate_method | The impl has the declared number of entries, but repeats one and omits two. Its method set fails at registration with E315. |
