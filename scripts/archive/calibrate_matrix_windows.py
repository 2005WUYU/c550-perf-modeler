"""Extract hardware rates from independent C550 BSM and MMA operand probes."""
import hashlib
import json
from statistics import median
from pathlib import Path

DATA=Path("build/operator_evidence")
ROUNDS=Path("build/operator_rounds")
PROFILE=Path("profiles/c550_operator_profile.json")


def provenance(key):
    source=DATA / f"{key}-98213-raw.json.gz"
    return {"source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest()}


def calibration():
    rows=json.loads((ROUNDS/'bsm-windows-98213.json').read_bytes())["rates"]
    single={ (r["configuration"]["threads"]//64,r["configuration"]["width"]):r["paths"] for r in rows if r["configuration"]["grid"]==1}
    # With 48 BF16 rows these independently chosen endpoint layouts issue 3 and 12 active wave loads.
    service={}
    for waves in (1,4,8):
        service[str(waves)]={"empty_wait_ns_per_panel": round(median(
            single[waves, width]["waits_only"]["slope_ns"] for width in (32, 64, 128)), 6)}
        for schedule in ("serial","paired"):
            a,b=(single[waves,k][schedule]["slope_ns"] for k in (32,128))
            slope=(b-a)/(12-3)
            service[str(waves)][schedule]={"setup_ns":round(a-3*slope,6),"ns_per_wave_request":round(slope,6)}
    rows=json.loads((ROUNDS/'mma-operand-98213.json').read_bytes())["rates"]
    anchor=next(r for r in rows if r["configuration"]==dict(threads=512,owners=8,grid=1,width=128,xor=False))
    # 2 LD64, four 16-row phases, each with 16 distinct words in its busiest bank
    # for this unpermuted row stride. Eight waves repeatedly issue the same pair.
    period=anchor["paths"]["lds_only"]["slope_ns"]/(2*4*16*8)
    return {
        "bsm_panel_windows":{**provenance("bsm-windows"),"scope":"One hot CTA. Two operand panels, same wait count; per-panel setup plus active 16B wave loads. 1/2 outstanding windows, layouts with 3/12 requests for calibration, six requests for validation.",
                             "by_cta_waves":service},
        "mma_shared_operand_issue":{**provenance("mma-operand"),"scope":"Native staged wave64 BF16 16x16x16 fragment layout. Effective 16-row issue phases across 32 word banks, normalized by one saturated 8-owner probe. This is an issue rate, not the latency of a dependent MMA.",
                                    "bank_count":32,"bank_word_bytes":4,"row_phase_lanes":16,
                                    "ns_per_bank_round":round(period,9)}}


def validation(params):
    from score_matrix_primitives import score
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from perf_modeler.core.matrix_issue import _mma_shared_bank_rounds
    for trial in ("bsm-windows","mma-operand"):
        result=score(DATA,trial)
        profiles=[]
        for g in result["rates"]:
            c=g["configuration"]
            if trial=="bsm-windows":
                q=(48*c["width"]//8)//64
                tested=params["bsm_panel_windows"]["by_cta_waves"][str(c["threads"]//64)]
                for name in ("serial","paired"):
                    measured=g["paths"][name]["slope_ns"]
                    predicted=tested[name]["setup_ns"] + q*tested[name]["ns_per_wave_request"]
                    role="fit" if c["grid"]==1 and c["width"]!=64 else "heldout"
                    profiles.append(dict(**c,path=name,scope=role,observed_ns=measured,predicted_ns=predicted,
                                         error_pct=100*(predicted/measured-1)))
            else:
                measured=g["paths"]["lds_only"]["slope_ns"]
                bank=_mma_shared_bank_rounds(c["width"],c["xor"],32,4,16)
                predicted=c["owners"]*bank*params["mma_shared_operand_issue"]["ns_per_bank_round"]
                anchor=(c["grid"],c["threads"],c["owners"],c["width"],c["xor"])==(1,512,8,128,False)
                profiles.append(dict(**c,scope="fit" if anchor else "heldout",estimated_bank_rounds=bank,path="lds_only",
                                     observed_ns=measured,predicted_ns=predicted,error_pct=100*(predicted/measured-1)))
        checks=[r for r in profiles if r["scope"]=="heldout"]
        temporal=[abs(z["heldout_pred_minus_actual_us"]) for g in result["rates"] for z in g["paths"].values()]
        result["profile_calibration"]={"train_and_holdout":profiles,"cohort_wape_pct":
            100*sum(abs(r["predicted_ns"]-r["observed_ns"]) for r in checks)/sum(r["observed_ns"] for r in checks),
            "endpoint_time_holdout_abs_error_us_median_max":[median(temporal),max(temporal)]}
        if trial=="bsm-windows":
            width_hold=[r["error_pct"] for r in checks if r["width"]==64]
            result["description"]=(f"固定两个面板和两次同步，改变第二个面板的发起位置。18 组均观察到成对发起更快。"
                f"用单 CTA 的 3/12 条读指令负载标定，留出的 6 条负载误差为 {min(width_hold):+.1f}% 至 {max(width_hold):+.1f}%。"
                f"60 步留出整核误差中位 {median(temporal):.3f} µs。")
        else:
            result["description"]=("独立 BF16 MMA 共享片段读取。单 CTA 八个 owner 在 K64 布局时，无 XOR 和有 XOR 的纯共享读斜率分别为 "
                                   "745.74、91.83 ns/步。用一个饱和锚点标定 bank 发射服务，保留全部 47 个其他配置及未参与校准的 61 步。")
            result["notes"].append("bank 模型按 16 个 lane 的操作数行组和 32 个 4B bank 计算最繁忙 bank 的不同字数。此等效服务量描述稳定发射。单 wave、低争用和循环未展开时，端到端时长还包括地址和等待。")
        (ROUNDS/(result["round_id"]+".json")).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    payload=json.loads(PROFILE.read_bytes())
    params=calibration()
    payload["compute"]["matrix_load_issue"].update(params)
    validation(params)
    PROFILE.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
