# Decision matrix: where to host an open-weight agent backbone

Numbers are rules of thumb for planning. Confirm against the model card and your own benchmark (notebook 09) before buying hardware.

**Memory estimate:** `weights ≈ params(B) × bytes/param`, where BF16/FP16 = 2.0, FP8/INT8 = 1.0, 4-bit (AWQ/GPTQ/GGUF Q4) ≈ 0.55. Add 15–30% for runtime overhead, plus KV cache, which grows with context length × concurrent requests. Agents resend long histories, so budget KV cache generously. For **MoE** models, memory follows *total* parameters while speed follows *active* parameters.

## 1. Model size → hosting target

| Size class | Example open-weight models | Weights: Q4 / FP8 / BF16 | Recommended target | Typical engine | Agent suitability |
|---|---|---|---|---|---|
| **≤4B** | Qwen2.5-3B, Llama-3.2-3B, Phi-4-mini | ~2 / 4 / 7 GB | **Local / edge**: laptop CPU or iGPU, phone, small SBC | Ollama, llama.cpp | Routing, classification, extraction, simple single-tool calls. Unreliable at multi-step planning |
| **7–9B** | Qwen2.5-7B, Llama-3.1-8B | ~5 / 8 / 16 GB | **Local** (8–16 GB GPU, Apple Silicon 16 GB+) for dev; **single GPU (16–24 GB) or serverless GPU** for production | Ollama → vLLM | Good default for tool use with clear schemas. The course default |
| **12–14B** | Qwen2.5-14B, Phi-4, Mistral-Nemo-12B | ~8 / 14 / 28 GB | **Single GPU, 24 GB** (Q4/FP8) or 48 GB (BF16); serverless GPU | vLLM, SGLang | Noticeably better planning and instruction following than 7B |
| **24–32B** | Qwen2.5-32B, Gemma-3-27B, Mistral-Small-24B | ~18 / 33 / 64 GB | **Single 48–80 GB GPU** (FP8), or 24 GB at Q4 with short context | vLLM | Strong open-weight agents on one GPU |
| **70–72B** | Llama-3.3-70B, Qwen2.5-72B | ~40 / 72 / 140 GB | **Multi-GPU node**: 2×80 GB (FP8, tensor parallel 2), 4×24 GB (4-bit), or 1×80 GB at 4-bit with limited context. Or a **dedicated open-weight API** | vLLM with `--tensor-parallel-size` | Complex multi-step work; costly to self-host at low utilization |
| **100B+ dense/MoE** | gpt-oss-120b (MoE, ~5B active, ships 4-bit weights ~60 GB: one 80 GB GPU), Qwen3-235B-A22B, Llama-4-Scout, DeepSeek-V3/R1 (671B, ~37B active) | 60 GB to ~700 GB | **Multi-GPU inference cluster**: 4–8×80 GB per replica for the 200B class; 8×H200-class or multi-node for 671B. Or **dedicated/hosted API** | vLLM or SGLang with TP/PP/EP; NIM/TRT-LLM | Frontier-class open weights. Operating them is a team-level commitment |

### Choosing among the four target types

| Target | Choose when | Avoid when | Cost shape | Ops burden |
|---|---|---|---|---|
| **Local / edge** | Privacy or offline needs, prototyping, ≤9B models, one user per device | Many concurrent users, models above ~14B | Hardware you already own | Low |
| **Single GPU / serverless GPU** | 7–32B models; spiky or moderate traffic; want pay-per-use (serverless) or steady load (dedicated GPU) | Cold-start-intolerant traffic on scale-to-zero; models that don't fit in one GPU | Serverless: per-second, wins at low utilization. Dedicated: per-hour, wins at sustained high utilization | Low (serverless) to medium |
| **Multi-GPU inference cluster** | 70B+ models, strict data residency, sustained high volume, need to fine-tune/customise | Small team, low or unpredictable volume | High fixed cost; cheapest per token only when kept busy | High: drivers, interconnect, scheduling, upgrades |
| **Dedicated open-weight API** (Together, Fireworks, Groq, DeepInfra, vendor endpoints, cloud model catalogues) | Large models without GPU ops; fast start; burst traffic | Data cannot leave your boundary; very high steady volume where self-hosting is cheaper | Per-token (shared) or per-GPU-hour (dedicated endpoint) | Lowest. Check data retention and region terms |

**Break-even test:** compute `GPU $/hour ÷ (tokens/hour you actually sustain)` using your own benchmark and compare with the API's per-token price. Self-hosting wins only when utilization stays high.

**Decision shortcuts**
1. Data may not leave your network → local, single-GPU, or cluster. Not a shared API.
2. Prototype or unknown traffic → local Ollama, then a hosted API or serverless GPU.
3. Need 70B+ quality and have no GPU team → dedicated API.
4. Steady traffic and 7–32B is good enough on your eval (notebook 06) → one or two GPUs with vLLM.
5. Always try the **smallest model that passes your eval**, then route hard steps to a larger one.

## 2. Production deployment infrastructure

| Concern | Dev / prototype | Small production | Scaled production | Notes |
|---|---|---|---|---|
| **Serving engine** | Ollama / llama.cpp | vLLM (single node) | vLLM or SGLang, TP/PP across GPUs; KServe/Ray Serve/llm-d for orchestration | Enable continuous batching (default) and prefix caching. Set the right `--tool-call-parser` for tool use |
| **Model storage** | Local cache | Persistent volume with weights | Shared model registry/object store with a pre-warmed volume or image | Pin exact model **revision**. Cold start is minutes |
| **State & checkpoints** | SQLite file (`SqliteCheckpointer`) | Postgres | Postgres/Redis, per-thread keys, TTL and retention policy | API pods stay stateless. LangGraph offers Postgres savers |
| **Tool sandboxing** | Subprocess + rlimits (`run_python`) | Hardened container: no network, read-only FS, dropped caps, pid/mem limits | gVisor/Kata/Firecracker, or hosted sandboxes (E2B, Modal); egress allow-lists | Treat tool output as untrusted. Never put secrets in the sandbox |
| **Observability** | `traces.jsonl` + pandas | OpenTelemetry → Phoenix or Langfuse | Same plus Prometheus/Grafana for vLLM metrics, alerting, sampled online evals | Redact PII. Alert on queue depth, p95 TTFT, stop-reason mix, tool error rate |
| **Loop guardrails** | `Guardrails` defaults | Per-endpoint step/token/time caps; tool allow-lists; approvals for writes | Plus per-user rate limits, spend caps at the gateway, circuit breakers on tool failures | Enforce in code, not only in prompts |
| **Autoscaling** | None | Fixed replicas, manual | API: HPA on CPU/RPS. Model servers: KEDA on `vllm:num_requests_waiting`, min 1 warm replica, slow scale-down | See `deploy/k8s/`. GPU nodes scale slowly, so keep headroom |
| **Gateway & auth** | None | API key, rate limit | OIDC, per-tenant quotas, request logging, model routing (LiteLLM or similar) | Single OpenAI-compatible interface lets you swap backends |
| **Release safety** | Manual | Eval suite in CI | Shadow traffic, canary, rollback to the previous model revision | Any change to model, prompt or tool is a release |

## 3. Reference stacks

| Stage | Stack |
|---|---|
| Learn | Ollama + Qwen2.5-7B + notebooks 00–06 |
| Prototype to share | Same code, hosted open-weight API (`LLM_BASE_URL`, `LLM_API_KEY`) |
| Production, one GPU | `deploy/docker-compose.yml`: vLLM + FastAPI + Phoenix |
| Production, scaled | `deploy/k8s/`: vLLM Deployment + KEDA, stateless API + HPA, Postgres, Prometheus |
