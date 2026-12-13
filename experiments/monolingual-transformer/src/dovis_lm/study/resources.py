"""Budget scenarios with separately identified measured RTX 2080 Ti anchors."""

from ..profiles import PROFILES


OBSERVED = [
    {"job": 67, "profile": "10m", "input": "synthetic", "precision": "fp16", "context": 512,
     "batch": 1, "accum": 16, "tokens_per_second": 60036.1577, "peak_allocated_bytes": 304774144,
     "peak_reserved_bytes": 352321536, "scaler_overflows": 0,
     "report_sha256": "9425ba5e81c0c13bce1b4c46ce81fb00a2706fbcca07ac2417e51b96526bff50",
     "throughput_scope": "measured benchmark window"},
    {"job": 71, "profile": "10m", "input": "Korean pilot", "precision": "fp32", "context": 256,
     "batch": 1, "accum": 4, "train_tokens": 131072, "tokens_per_second": 30161.1465,
     "update_seconds": 4.3457234,
     "report_sha256": "77421dae11400fa939dcc0605596328fe401ad3789a71273b596be499c3dfb7b",
     "throughput_scope": "optimizer loop only"},
]


def estimate(context=256, batch=1, tokens_per_parameter=20, retained=5):
    if any(type(value) is not int or value <= 0 for value in (context, batch, tokens_per_parameter, retained)):
        raise ValueError("Resource scenario dimensions must be positive integers")
    profiles = {}
    for name, profile in PROFILES.items():
        p = profile.parameters
        tokens = tokens_per_parameter * p
        # 4-byte parameters, gradients and two Adam moment tensors; optimizer foreach disabled.
        persistent = 16 * p
        # Generous saved-state/temporary scenario including materialized dense attention scores.
        activation = 4 * batch * (profile.layers * (context * (16 * profile.hidden + 6 * profile.mlp)
                     + 2 * profile.heads * context**2) + 3 * context * profile.vocabulary)
        # Leading 6PD term plus the O(S) per-token dense causal attention scenario.
        flops = tokens * (6 * p + 12 * profile.layers * profile.hidden * context)
        profiles[name] = {"parameters": p, "tokens": tokens, "min_steps_per_accum4":
                          (tokens + batch * context * 4 - 1) // (batch * context * 4),
                          "flops": flops, "theoretical_hours": {str(tflops): flops / (tflops * 10**12 * 3600)
                                                              for tflops in (2, 5, 10)},
                          "modeled_working_bytes": persistent + activation,
                          "planning_vram_bytes_including_1gib_headroom": persistent + activation + 2**30,
                          "fp32_weights_bytes": 4 * p, "fp32_adam_checkpoint_bytes": 12 * p,
                          "retained_checkpoint_bytes": retained * 12 * p, "token_ids_bytes": 2 * tokens}
    return {"measured_rtx_2080_ti": OBSERVED, "estimates": profiles,
            "assumptions": {"context": context, "microbatch": batch, "tokens_per_parameter": tokens_per_parameter,
                "retained_checkpoints": retained, "precision": "FP32", "devices_per_model": 1,
                "gpu_capacity_bytes_measured": 11347623936,
                "timing_excludes": "input preparation, evaluation, checkpoint writes and scheduling",
                "storage_excludes": "raw archive, audit index, serialization overhead and logs"}}
