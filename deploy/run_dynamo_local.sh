#!/usr/bin/env bash
# Local launcher for NVIDIA Dynamo v1.8 Disaggregated Serving (or calibrated lab simulation).
#
# Usage:
#   ./deploy/run_dynamo_local.sh --sim              # Run calibrated simulator benchmark suite
#   ./deploy/run_dynamo_local.sh --live-gpu         # Launch real 2P+2D Dynamo v1.8 workers on 4x GPUs

set -euo pipefail

MODE="${1:---sim}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-32B-Instruct-FP8}"
HTTP_PORT="${HTTP_PORT:-8000}"

if [[ "${MODE}" == "--sim" ]]; then
  echo "[dynamo-lab] Running hardware-calibrated NVIDIA Dynamo v1.8 simulation suite..."
  OMP_NUM_THREADS=1 python3 scripts/run_experiments.py
  exit 0
fi

if [[ "${MODE}" != "--live-gpu" ]]; then
  echo "Usage: $0 [--sim | --live-gpu]" >&2
  exit 1
fi

echo "[dynamo-lab] Starting NVIDIA Dynamo v1.8 local disaggregated deployment (2P + 2D)..."
echo "  Model:     ${MODEL_ID}"
echo "  Frontend:  http://0.0.0.0:${HTTP_PORT} (KV-Aware Radix Router)"
echo "  Transport: NIXL Layer-Wise Pipelined NVLink/RDMA"

# 1. Start control-plane NATS (KV event bus) & etcd (service discovery)
if ! pgrep -x nats-server >/dev/null 2>&1; then
  nats-server -js -p 4222 >/tmp/dynamo-nats.log 2>&1 &
fi
if ! pgrep -x etcd >/dev/null 2>&1; then
  etcd --listen-client-urls http://127.0.0.1:2379 --advertise-client-urls http://127.0.0.1:2379 \
    >/tmp/dynamo-etcd.log 2>&1 &
fi
sleep 2

# 2. Launch 2 Prefill workers on GPUs 0,1 with NIXL kv_producer + KV event publishing
CUDA_VISIBLE_DEVICES=0 python3 -m dynamo.vllm \
  --model "${MODEL_ID}" --is-prefill-worker --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","layer_pipelined":true}' \
  >/tmp/dynamo-prefill-0.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python3 -m dynamo.vllm \
  --model "${MODEL_ID}" --is-prefill-worker --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","layer_pipelined":true}' \
  >/tmp/dynamo-prefill-1.log 2>&1 &

# 3. Launch 2 Decode workers on GPUs 2,3 with NIXL kv_consumer
CUDA_VISIBLE_DEVICES=2 python3 -m dynamo.vllm \
  --model "${MODEL_ID}" --is-decode-worker \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","layer_pipelined":true}' \
  >/tmp/dynamo-decode-0.log 2>&1 &

CUDA_VISIBLE_DEVICES=3 python3 -m dynamo.vllm \
  --model "${MODEL_ID}" --is-decode-worker \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","layer_pipelined":true}' \
  >/tmp/dynamo-decode-1.log 2>&1 &

# 4. Start KV-Aware Frontend Router + SLA Planner
python3 -m dynamo.planner.sla \
  --ttft-p95-slo-ms 450 --itl-p95-slo-ms 35 --eval-interval-s 4 \
  >/tmp/dynamo-planner.log 2>&1 &

exec python3 -m dynamo.frontend \
  --http-port "${HTTP_PORT}" \
  --router-mode kv \
  --kv-overlap-score-weight 1.0 \
  --kv-active-load-weight 0.85 \
  --kv-block-size 16
