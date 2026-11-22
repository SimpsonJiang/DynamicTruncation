
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties


@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=108, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_clamp_min_div_gt_lerp_lift_fresh_new_zeros_pow_rsub_scalar_tensor_sqrt_sub_sum_where_417', 'mutated_arg_names': ['in_out_ptr0', 'in_ptr5', 'in_ptr6', 'in_ptr7', 'out_ptr1', 'out_ptr2', 'out_ptr3'], 'optimize_mem': False, 'no_x_dim': False, 'num_load': 10, 'num_reduction': 2, 'backend_hash': '130800FE89D416845E5C6E6D70A4820164CC6172A6637BA8BF9945009F0F1237', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 14136, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_clamp_min_div_gt_lerp_lift_fresh_new_zeros_pow_rsub_scalar_tensor_sqrt_sub_sum_where_417(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 57
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([XBLOCK, R0_BLOCK], True, tl.int1)
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 57*r0_1), xmask, other=0.0)
    tmp5 = tl.load(in_ptr1 + (x0 + 57*r0_1), xmask, other=0.0)
    tmp10 = tl.load(in_ptr2 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, 1])
    tmp14 = tl.load(in_ptr3 + (0))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, 1])
    tmp27 = tl.load(in_ptr4 + (0))
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK, 1])
    tmp30 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None]
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None]
    tmp12 = tl.full([1, 1], 0.0, tl.float64)
    tmp13 = tmp11 > tmp12
    tmp16 = tl.full([1, 1], 0, tl.int64)
    tmp17 = tmp15 > tmp16
    tmp18 = tl.full([1, 1], 0.99, tl.float64)
    tmp19 = tl.where(tmp17, tmp18, tmp12)
    tmp20 = tl.full([1, 1], 1.0, tl.float64)
    tmp21 = tmp20 - tmp19
    tmp22 = tl_math.abs(tmp21)
    tmp23 = tl.full([1, 1], 0.5, tl.float64)
    tmp24 = tmp22 >= tmp23
    tmp25 = tmp21 - tmp20
    tmp26 = tl.where(tmp24, tmp25, tmp21)
    tmp29 = (tmp4 / tmp28)
    tmp31 = tmp29 - tmp30
    tmp32 = tmp26 * tmp31
    tmp33 = tl.where(tmp24, tmp29, tmp30)
    tmp34 = tmp32 + tmp33
    tmp35 = tl.where(tmp13, tmp34, tmp30)
    tmp36 = (tmp9 / tmp28)
    tmp38 = tmp36 - tmp37
    tmp39 = tmp26 * tmp38
    tmp40 = tl.where(tmp24, tmp36, tmp37)
    tmp41 = tmp39 + tmp40
    tmp42 = tl.where(tmp13, tmp41, tmp37)
    tmp43 = x0
    tmp44 = tl.full([1, 1], 3, tl.int64)
    tmp45 = tmp43 >= tmp44
    tmp46 = tl.full([1, 1], 7, tl.int64)
    tmp47 = tmp43 < tmp46
    tmp48 = tmp45 & tmp47
    tmp49 = tl.load(in_ptr2 + (0))
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK, 1])
    tmp51 = tl.where(tmp48, tmp50, 0.0)
    tmp52 = tl.full([1, 1], 0.0, tl.float64)
    tmp53 = tmp51 > tmp52
    tmp54 = tmp35 * tmp35
    tmp55 = tmp42 - tmp54
    tmp56 = triton_helpers.maximum(tmp55, tmp52)
    tmp57 = libdevice.sqrt(tmp56)
    tmp58 = tl.full([1, 1], 0.001, tl.float64)
    tmp59 = triton_helpers.maximum(tmp57, tmp58)
    tmp60 = tl.load(in_ptr7 + (x0), tmp48 & xmask, eviction_policy='evict_last', other=0.0)
    tmp61 = tl.where(tmp53, tmp59, tmp60)
    tmp62 = tl.full([1, 1], 1.0, tl.float64)
    tmp63 = tl.where(tmp53, tmp62, tmp61)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp48, tmp63, tmp64)
    tmp66 = tmp35 * tmp35
    tmp67 = tmp42 - tmp66
    tmp68 = triton_helpers.maximum(tmp67, tmp12)
    tmp69 = libdevice.sqrt(tmp68)
    tmp70 = tl.full([1, 1], 0.001, tl.float64)
    tmp71 = triton_helpers.maximum(tmp69, tmp70)
    tmp73 = tl.where(tmp13, tmp71, tmp72)
    tmp74 = tl.where(tmp48, tmp65, tmp73)
    tmp75 = tl.where(tmp53, tmp52, tmp35)
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp48, tmp75, tmp76)
    tmp78 = tl.where(tmp48, tmp77, tmp35)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp35, xmask)
    tl.store(out_ptr0 + (x0), tmp74, xmask)
    tl.store(out_ptr1 + (x0), tmp78, xmask)
    tl.store(out_ptr2 + (x0), tmp42, xmask)
    tl.store(out_ptr3 + (x0), tmp74, xmask)
