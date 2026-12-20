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
