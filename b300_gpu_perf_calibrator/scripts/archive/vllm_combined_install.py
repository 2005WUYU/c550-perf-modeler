"""Install all three measured operator families in the isolated vLLM worker."""

import vllm_rms_install
import vllm_kv_install
import vllm_expert_install


def install(worker):
    return (
        vllm_rms_install.install(worker),
        vllm_kv_install.install(worker),
        vllm_expert_install.install(worker),
    )
