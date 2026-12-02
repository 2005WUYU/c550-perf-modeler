"""Hardware-calibrated service model for hoisted-operand register-SIMT wave matrix contractions."""

from math import ceil, log2

from .matrix_issue import _load_rate
from .memory_model import lookup_hbm_active_wave_bw_gbs


def simt_contraction_service(program, strategy, occupancy, profile):
    """Estimate memory, global-load issue, and wave-reduction service for register-SIMT contraction."""
    m = int(program["m"])
    n = int(program["n"])
    k = int(program["k"])
    elem_b = float(program["elem_bytes"])
    out_elem_b = float(program["out_elem_bytes"])
    n_tile = int(strategy.tile_dict()[program["n_axis"]])
    blk = int(strategy.block_threads)

    q = profile.quota
    mem_p = profile.memory
    units = profile.compute.units
    vfma = units["vfma_f32"]
    valu = units["valu_f32"]
    ialu = units["ialu_u32"]
    shfl = units["shfl"]

    wave = q.wave_size
    clk = q.active_clock_mhz_burst
    vec_elems = max(1, 16 // max(1, int(round(elem_b))))
    grid = max(1, ceil(n / max(1, n_tile)))
    waves_cta = max(1, blk // wave)

    # Probe points max out at 1664 waves; beyond that, fall back to peak read-only streaming rate.
    wave_bw_pts = (profile.supplement or {}).get("hbm_active_wave_bw", {}).get("points") or ()
    max_probe_waves = float(wave_bw_pts[-1][0]) if wave_bw_pts else 0.0
    max_probe_bw = float(wave_bw_pts[-1][1]) if wave_bw_pts else mem_p.hbm_peak_bw_read_only_vec4_gbs

    ldg16_pts = ((profile.compute.matrix_load_issue or {}).get("requests_per_us", {})
                 .get("ldg", {}).get("16"))
    eta_vfma_ialu = profile.compute.co_issue_eta_same_wave.get("vfma_f32__ialu_u32", 0.231)
    eta_cg = profile.compute.co_issue_eta_same_wave.get("cvt__global_load", 0.333)
    shfl_hop_us = (shfl.true_latency_ticks + valu.true_latency_ticks) / clk
    entry_us = profile.native_activity_envelope(blk, grid)["estimate_us"]

    act_cu = min(grid, q.cu_count)
    act_cu_frac = act_cu / float(q.cu_count)
    max_b = ceil(grid / q.cu_count)
    imbal = 1.0 + 0.30 * (max_b / (grid / max(1, act_cu)) - 1.0)
    hbm_b = float(n * k * elem_b + m * k * elem_b + m * n * out_elem_b)

    best = None
    for subwave_lanes in (32, 64):
        subwaves = blk // subwave_lanes
        if subwaves <= 0 or n_tile < subwaves or n_tile % subwaves != 0:
            continue
        n_per_sw = n_tile // subwaves
        if n_per_sw > 4:
            continue

        regs = max(26, m * n_per_sw + m * vec_elems + vec_elems + 16)
        bcu = max(
            1,
            min(
                q.max_blocks_per_cu,
                q.max_threads_per_cu // blk,
                q.registers_per_cu // (blk * regs),
            ),
        )
        n_conc = min(grid, q.cu_count * bcu)
        eff_waves = n_conc * waves_cta

        if wave_bw_pts and eff_waves < max_probe_waves:
            eff_bw = lookup_hbm_active_wave_bw_gbs(profile, eff_waves) or max_probe_bw
        elif wave_bw_pts:
            eff_bw = max_probe_bw
        else:
            eff_bw = mem_p.hbm_peak_bw_read_only_vec4_gbs

        t_hbm = (hbm_b / (max(1.0, eff_bw) * 1e9)) * 1e6 * imbal + mem_p.hbm_zero_load_latency_ns / 1000.0

        l2_b = float(n * k * elem_b + grid * subwaves * m * k * elem_b)
        t_l2 = (
            (l2_b / (max(1.0, mem_p.l2_hot_read_bw_gbs * act_cu_frac) * 1e9)) * 1e6 * imbal
            + mem_p.l2_hit_latency_ns / 1000.0
        )

        k_iters = ceil(k / (subwave_lanes * vec_elems))
        # Disjoint B rows per subwave inside a wave issue separate memory requests when subwave_lanes < wave.
        wave_reqs_per_cta = k_iters * (waves_cta * m + subwaves * n_per_sw)
        total_wave_reqs = grid * wave_reqs_per_cta
        if ldg16_pts:
            active_w_per_cu = min(float(bcu * waves_cta), waves_cta * grid / float(max(1, act_cu)))
            chip_rate, _ = _load_rate(ldg16_pts, active_w_per_cu)
            t_ldg = (
                (total_wave_reqs / (max(1e-6, chip_rate) * act_cu_frac)) * imbal
                + mem_p.l2_hit_latency_ns / 1000.0
            )
        else:
            t_ldg = 0.0

        t_mem = max(t_hbm, t_l2, t_ldg)

        t_fma = (2.0 * m * n * k) / (vfma.peak_rate_tops_burst * act_cu_frac * 1e12) * 1e6 * imbal
        # A-operand unpack is hoisted outside the N_per_subwave loop per subwave.
        t_unpack = (n * k + (grid * subwaves) * m * k) / (ialu.peak_rate_tops_burst * act_cu_frac * 1e12) * 1e6 * imbal
        t_alu = max(t_fma, t_unpack) + (1.0 - eta_vfma_ialu) * min(t_fma, t_unpack)
        t_loop = max(t_mem, t_alu) + (1.0 - eta_cg) * min(t_mem, t_alu)

        hops = int(round(log2(subwave_lanes)))
        t_shfl_lat = m * n_per_sw * hops * shfl_hop_us
        t_shfl_thr = (
            (grid * subwaves * m * n_per_sw * hops * subwave_lanes)
            / (shfl.peak_rate_tops_burst * act_cu_frac * 1e12)
            * 1e6
            * imbal
        )
        t_shfl = max(t_shfl_lat, t_shfl_thr)
        t_comp = t_alu + t_shfl

        body_us = entry_us + t_loop + t_shfl
        cand = {
            "primitive": "simt_contraction",
            "m": m,
            "n": n,
            "k": k,
            "n_tile": n_tile,
            "block_threads": blk,
            "subwave_lanes": subwave_lanes,
            "subwaves": subwaves,
            "n_per_subwave": n_per_sw,
            "effective_grid_blocks": grid,
            "active_waves_chip": eff_waves,
            "effective_bw_gbs": eff_bw,
            "hbm_service_us": t_hbm,
            "l2_service_us": t_l2,
            "ldg_issue_service_us": t_ldg,
            "memory_service_us": t_mem,
            "compute_service_us": t_comp,
            "shfl_epilogue_us": t_shfl,
            "read_bytes": float(n * k * elem_b + m * k * elem_b),
            "write_bytes": float(m * n * out_elem_b),
            "empty_kernel_body_us": entry_us,
            "in_kernel_service_us": body_us - entry_us,
            "body_us": body_us,
        }
        if best is None or cand["body_us"] < best["body_us"]:
            best = cand
    return best
