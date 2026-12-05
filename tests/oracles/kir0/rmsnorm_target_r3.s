// rmsnorm_target_r3.s -- gfx1201 program for cuda_rmsnorm (block 32, wave32), written by hand
// from the PTX kernel (stdlib/llm/ptx_kernels_sm80.sio on feat/llm-backend-v2) before the kir
// lowering existed: independent twin of self-hosted/gpu/kir/kir0_gfx1201.sio on rmsnorm.kir.
// kernarg (64 B): x w out ng dim eps bf16 dmy, each u64. s[0:1] kernarg ptr, ttmp9 workgroup id x, v0 tid.
// div/sqrt: the sequences llc 19 emits for gfx1201 fdiv/sqrt under f32 flush.
// r1 (2026-12-02): NaN canonicalisation to 0x7FC00000 before each store (the det@0 contract
// chosen after review); nothing else changed. The ng/dim high-word exits are the kir
// `requires ... < 0x100000000`.
// r2 (2026-12-02, review of #3793): `requires dim < 0x40000000` (32-bit byte offsets and the
// index increment cannot wrap below 2^30), so dim also exits when its low word is >= 2^30.
// r3 (2026-12-03, silicon jobs 34064 and 34066): the workgroup id is ttmp9, not s2. On gfx12
// the ids are architected (TTMP9 = X; LLVM 19 reads ttmp9 for llvm.amdgcn.workgroup.id.x);
// s2 held no row index, every row exited before the map and nothing was written. r1 and r2
// shared the error with the lowering: the twin was written from the same wrong assumption.
// Assembled by: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj; .text as
// little-endian dwords = rmsnorm_target_r3.words (LLVM 19.1.7 and 20.1.2 agree).
	s_load_b512 s[4:19], s[0:1], 0x0
	s_wait_kmcnt 0x0
	s_cmp_lg_u32 s11, 0
	s_cbranch_scc1 .Lexit
	s_cmp_lg_u32 s13, 0
	s_cbranch_scc1 .Lexit
	s_cmp_ge_u32 s12, 0x40000000
	s_cbranch_scc1 .Lexit
	s_cmp_ge_u32 ttmp9, s10
	s_cbranch_scc1 .Lexit
	s_cmp_eq_u32 s12, 0
	s_cbranch_scc1 .Lexit
	s_mul_i32 s20, ttmp9, s12
	s_mul_hi_u32 s21, ttmp9, s12
	s_lshl_b64 s[20:21], s[20:21], 2
	s_add_co_u32 s22, s4, s20
	s_add_co_ci_u32 s23, s5, s21
	s_add_co_u32 s24, s8, s20
	s_add_co_ci_u32 s25, s9, s21
	s_mov_b32 s26, exec_lo
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v1, v0
.Lsq:
	v_cmpx_gt_u32_e64 s12, v1
	s_cbranch_execz .Lsqdone
	v_lshlrev_b32_e32 v3, 2, v1
	global_load_b32 v4, v3, s[22:23]
	v_add_nc_u32_e32 v1, 32, v1
	s_wait_loadcnt 0x0
	v_fmac_f32_e32 v2, v4, v4
	s_branch .Lsq
.Lsqdone:
	s_mov_b32 exec_lo, s26
	v_xor_b32_e32 v5, 16, v0
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v6, v5, v2
	s_wait_dscnt 0x0
	v_add_f32_e32 v2, v2, v6
	v_xor_b32_e32 v5, 8, v0
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v6, v5, v2
	s_wait_dscnt 0x0
	v_add_f32_e32 v2, v2, v6
	v_xor_b32_e32 v5, 4, v0
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v6, v5, v2
	s_wait_dscnt 0x0
	v_add_f32_e32 v2, v2, v6
	v_xor_b32_e32 v5, 2, v0
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v6, v5, v2
	s_wait_dscnt 0x0
	v_add_f32_e32 v2, v2, v6
	v_xor_b32_e32 v5, 1, v0
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v6, v5, v2
	s_wait_dscnt 0x0
	v_add_f32_e32 v2, v2, v6
	v_cvt_f32_u32_e32 v7, s12
// v8 = div.rn.ftz(v2, v7)
	v_div_scale_f32 v12, null, v7, v7, v2
	v_div_scale_f32 v14, vcc_lo, v2, v7, v2
	v_rcp_f32_e32 v13, v12
	s_denorm_mode 15
	v_fma_f32 v15, -v12, v13, 1.0
	v_fmac_f32_e32 v13, v15, v13
	v_mul_f32_e32 v15, v14, v13
	v_fma_f32 v16, -v12, v15, v14
	v_fmac_f32_e32 v15, v16, v13
	v_fma_f32 v12, -v12, v15, v14
	s_denorm_mode 12
	v_div_fmas_f32 v12, v12, v13, v15
	v_div_fixup_f32 v8, v12, v7, v2
// v9 = add.rn.ftz(v8, eps)
	v_add_f32_e32 v9, s14, v8
// v10 = sqrt.rn.ftz(v9)
	v_mul_f32_e32 v12, 0x4f800000, v9
	v_cmp_gt_f32_e32 vcc_lo, 0xf800000, v9
	v_cndmask_b32_e32 v9, v9, v12, vcc_lo
	v_rsq_f32_e32 v12, v9
	v_mul_f32_e32 v13, v9, v12
	v_mul_f32_e32 v12, 0.5, v12
	v_fma_f32 v14, -v12, v13, 0.5
	v_fmac_f32_e32 v13, v13, v14
	v_fmac_f32_e32 v12, v12, v14
	v_fma_f32 v15, -v13, v13, v9
	v_fmac_f32_e32 v13, v15, v12
	v_mul_f32_e32 v12, 0x37800000, v13
	v_cndmask_b32_e32 v12, v13, v12, vcc_lo
	v_cmp_class_f32_e64 vcc_lo, v9, 0x260
	v_cndmask_b32_e32 v10, v12, v9, vcc_lo
// v11 = div.rn.ftz(1.0, v10)
	v_div_scale_f32 v12, null, v10, v10, 1.0
	v_div_scale_f32 v14, vcc_lo, 1.0, v10, 1.0
	v_rcp_f32_e32 v13, v12
	s_denorm_mode 15
	v_fma_f32 v15, -v12, v13, 1.0
	v_fmac_f32_e32 v13, v15, v13
	v_mul_f32_e32 v15, v14, v13
	v_fma_f32 v16, -v12, v15, v14
	v_fmac_f32_e32 v15, v16, v13
	v_fma_f32 v12, -v12, v15, v14
	s_denorm_mode 12
	v_div_fmas_f32 v12, v12, v13, v15
	v_div_fixup_f32 v11, v12, v10, 1.0
	v_mov_b32_e32 v1, v0
	s_cmp_lg_u64 s[16:17], 0
	s_cbranch_scc1 .Lbf
.Lf32:
	v_cmpx_gt_u32_e64 s12, v1
	s_cbranch_execz .Lexit
	v_lshlrev_b32_e32 v3, 2, v1
	global_load_b32 v4, v3, s[22:23]
	global_load_b32 v5, v3, s[6:7]
	v_add_nc_u32_e32 v1, 32, v1
	s_wait_loadcnt 0x0
	v_mul_f32_e32 v4, v4, v11
	v_mul_f32_e32 v4, v4, v5
	v_cmp_class_f32_e64 vcc_lo, v4, 0x3fc
	v_cndmask_b32_e32 v4, 0x7fc00000, v4, vcc_lo
	global_store_b32 v3, v4, s[24:25]
	s_branch .Lf32
.Lbf:
	v_cmpx_gt_u32_e64 s12, v1
	s_cbranch_execz .Lexit
	v_lshlrev_b32_e32 v3, 2, v1
	v_lshlrev_b32_e32 v6, 1, v1
	global_load_b32 v4, v3, s[22:23]
	global_load_u16 v5, v6, s[6:7]
	v_add_nc_u32_e32 v1, 32, v1
	s_wait_loadcnt 0x0
	v_lshlrev_b32_e32 v5, 16, v5
	v_mul_f32_e32 v4, v4, v11
	v_mul_f32_e32 v4, v4, v5
	v_cmp_class_f32_e64 vcc_lo, v4, 0x3fc
	v_cndmask_b32_e32 v4, 0x7fc00000, v4, vcc_lo
	global_store_b32 v3, v4, s[24:25]
	s_branch .Lbf
.Lexit:
	s_endpgm
