"""NVIDIA Dynamo v1.8 Disaggregated LLM Serving Lab.

Hardware-calibrated discrete-event simulator and orchestration toolkit covering:
- Compute & HBM roofline models (H100, H200, A100, B200) validated via PyTorch
- Global radix-tree KV-cache-aware smart router
- NIXL zero-copy KV transfer plane (Sequential vs Layer-Wise Pipelined + Multi-tier offload)
- Disaggregated vs Monolithic serving engine & Dynamic SLA-driven P:D Planner
"""

from .hardware import (
    GPU_SPECS,
    MODEL_SPECS,
    GPUSpec,
    ModelSpec,
    PyTorchRooflineCalibrator,
    RooflineModel,
)
from .nixl import (
    INTERCONNECT_PROFILES,
    InterconnectProfile,
    MultiTierKVOffloadManager,
    NIXLTransferModel,
    TransferMode,
)
from .planner import DynamicSLAPlanner, SLAConfig
from .router import (
    GlobalRadixKVIndex,
    KVAwareRadixRouter,
    LeastLoadedRouter,
    RoundRobinRouter,
)
from .simulator import (
    ClusterConfig,
    ClusterSimulator,
    ServingMode,
    SimulationMetrics,
    WorkerSpec,
)
from .workload import (
    Request,
    generate_agentic_rag_workload,
    generate_shifting_burst_workload,
    generate_steady_workload,
)

__all__ = [
    "GPU_SPECS",
    "MODEL_SPECS",
    "GPUSpec",
    "ModelSpec",
    "PyTorchRooflineCalibrator",
    "RooflineModel",
    "INTERCONNECT_PROFILES",
    "InterconnectProfile",
    "MultiTierKVOffloadManager",
    "NIXLTransferModel",
    "TransferMode",
    "DynamicSLAPlanner",
    "SLAConfig",
    "GlobalRadixKVIndex",
    "KVAwareRadixRouter",
    "LeastLoadedRouter",
    "RoundRobinRouter",
    "ClusterConfig",
    "ClusterSimulator",
    "ServingMode",
    "SimulationMetrics",
    "WorkerSpec",
    "Request",
    "generate_agentic_rag_workload",
    "generate_shifting_burst_workload",
    "generate_steady_workload",
]
