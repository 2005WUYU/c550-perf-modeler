"""Hardware profile fitting layer bridging raw GPU microbenchmark JSON to Phase-2 modeler."""

__all__ = ["build_hardware_profile_from_calibrator_json"]


def __getattr__(name: str):
    if name == "build_hardware_profile_from_calibrator_json":
        from .h200_profile_fitter import build_hardware_profile_from_calibrator_json

        return build_hardware_profile_from_calibrator_json
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
