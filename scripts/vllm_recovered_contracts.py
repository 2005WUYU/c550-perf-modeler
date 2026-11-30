"""Recover routable contracts or a device transfer, without passing native timings to the model."""

from perf_modeler.operator_entry import evaluate_source
from scripts.vllm_host_transfer import forecast_transfer, transfer_spec


def price_recovered(raw, profile, host_memory=None):
    if host_memory:
        spec = transfer_spec(raw, host_memory)
        if spec is None:
            return None
        return {
            **forecast_transfer(spec, profile),
            "endpoint_domain_source": "categorical transfer metadata",
        }
    from scripts.vllm_fused_contracts import lower_fused

    contract = lower_fused(raw)
    if contract:
        report = evaluate_source(**contract, profile=profile, include_kernel_spec=True)
        return {**report, "contract": contract}
    return None
