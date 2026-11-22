
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties


@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=108, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_cat_clamp_min_div_gt_lerp_lift_fresh_new_zeros_pow_rsub_scalar_tensor_sqrt_sub_sum_where_424', 'mutated_arg_names': ['in_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'num_load': 7, 'num_reduction': 2, 'backend_hash': '130800FE89D416845E5C6E6D70A4820164CC6172A6637BA8BF9945009F0F1237', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 1680, 'r0_': 1920}}
)
@triton.jit
def triton_per_fused_cat_clamp_min_div_gt_lerp_lift_fresh_new_zeros_pow_rsub_scalar_tensor_sqrt_sub_sum_where_424(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr2, out_ptr3, out_ptr5, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 15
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 8*x0), xmask, other=0.0)
    tmp5 = tl.load(in_ptr1 + (r0_1 + 8*x0), xmask, other=0.0)
    tmp10 = tl.load(in_ptr2 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, 1])
    tmp14 = tl.load(in_ptr3 + (0))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, 1])
    tmp29 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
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
    tmp27 = triton_helpers.maximum(tmp11, tmp20)
    tmp28 = (tmp9 / tmp27)
    tmp30 = tmp28 - tmp29
    tmp31 = tmp26 * tmp30
    tmp32 = tl.where(tmp24, tmp28, tmp29)
    tmp33 = tmp31 + tmp32
    tmp34 = tl.where(tmp13, tmp33, tmp29)
    tmp35 = (tmp4 / tmp27)
    tmp37 = tmp35 - tmp36
    tmp38 = tmp26 * tmp37
    tmp39 = tl.where(tmp24, tmp35, tmp36)
    tmp40 = tmp38 + tmp39
    tmp41 = tl.where(tmp13, tmp40, tmp36)
    tmp42 = tmp41 * tmp41
    tmp43 = tmp34 - tmp42
    tmp44 = triton_helpers.maximum(tmp43, tmp12)
    tmp45 = libdevice.sqrt(tmp44)
    tmp46 = tl.full([1, 1], 0.001, tl.float64)
    tmp47 = triton_helpers.maximum(tmp45, tmp46)
    tmp49 = tl.where(tmp13, tmp47, tmp48)
    tl.store(out_ptr2 + (x0), tmp43, xmask)
    tl.store(out_ptr3 + (x0), tmp41, xmask)
    tl.store(out_ptr5 + (x0), tmp49, xmask)
    tl.store(out_ptr6 + (x0), tmp34, xmask)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
