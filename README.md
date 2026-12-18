# modelmatrix

A local-first LLM inference, evaluation, and performance engineering platform designed to investigate model execution, memory management, and inference optimization across resource-constrained and accelerated computing environments.

## Features

- **Model Evaluation:** Dataset-driven evaluation, accuracy measurement, and reproducible experiment tracking.
- **Local Inference:** Configurable streaming and non-streaming generation through Ollama.
- **Performance Benchmarking:** Latency, throughput, time to first content chunk, and tail latency measurements.
- **Controlled Experiments:** Model scaling, weight quantization, context length, prompt caching, and CPU/GPU memory placement comparisons.
- **Experiment Reporting:** Versioned JSON artifacts, statistical summaries, and comparative Markdown reports.
- **Automated Testing:** Unit tests covering evaluation, inference, benchmarking, and configuration handling.

## Getting Started

**Requirements:** Python 3.12+, Ollama, and at least one locally installed generative model.

```bash
python -m pip install -e .
```

Run model evaluation:

```bash
python -m modelmatrix.cli.inference_runner --model gemma3:4b
```

Run inference benchmarks:

```bash
python -m modelmatrix.cli.benchmark_runner --model gemma3:4b --repetitions 5
```

Run tests:

```bash
python -m pytest -q
```

## Development Roadmap

- [x] Evaluation engine and dataset management
- [x] Reproducible experiment tracking
- [x] Local inference integration
- [x] Statistical performance benchmarking
- [x] Controlled model and configuration experiments
- [ ] Inference serving, concurrency, and load testing
- [ ] Native C++20 and CUDA components
- [ ] Contiguous and paged KV-cache implementations
- [ ] Custom attention kernels and GPU profiling
- [ ] Inference runtime optimization
- [ ] Distributed inference and speculative decoding
- [ ] Production integration and observability

## Technology Stack

**Current:** Python, HTTPX, Ollama, pytest

**Planned:** C++20, CUDA, CMake, PyTorch, Docker, NVIDIA Nsight

## Project Status

Under active development, with an emphasis on correctness, reproducibility, controlled experimentation, and measurable inference performance improvements.
