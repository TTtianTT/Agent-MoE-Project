# Agent-MoE

Agent-MoE is a modular MVP for automated agentic architecture search with a sparse Mixture-of-Experts router, a non-routed Plan A memory subsystem, and a configurable LLM/tool runtime.

## Features

- Noisy Top-K router over reasoning and tool experts
- Plan A memory with bounded episodic storage, summary compression, and cache layers
- Local `sentence-transformers` state embeddings with on-disk caching
- Unified LLM wrapper with configurable `gpt-5-mini` default and deterministic mock fallback
- Minimal offline supervised router training and async evaluation for GSM8K and HotpotQA

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` if you want live LLM calls. Without it, the engine falls back to deterministic mock completions.

## Usage

```bash
python -m agent_moe.cli run --query "What is 17 + 25?"
python -m agent_moe.cli eval --limit 5
python -m agent_moe.cli train-offline --datasets gsm8k --limit 20 --save-router .agent_moe/router.pt
```

Default configuration lives in `agent_moe/configs/default.yaml`.
