"""Physical diagnostics have separate template codes from arithmetic algorithms."""
from functools import partial
import argparse
from c550_gemm_pipeline_benchmark import DIAGNOSTIC, main
from c550_gemm_pipeline_residual import render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-full-panel", action="store_true")
    fast = parser.parse_args().fast_full_panel
    diagnostic_names = DIAGNOSTIC | {
        name + "_paired" for name in ("address_and_wait", "real_copy", "real_shared_feed")
    }
    main(partial(render, diagnostic_base=10, fast_full_panel=fast), diagnostic_names)
