# modelmatrix

A local-first LLM inference, evaluation, and performance engineering platform designed to investigate model execution, memory management, and inference optimization across resource-constrained and accelerated computing environments.


## Features

- **Model Evaluation:** Dataset-driven evaluation, accuracy measurement, and reproducible experiment tracking.
- **Local Inference:** Configurable streaming and non-streaming generation through Ollama.
- **Performance Benchmarking:** Latency, throughput, time to first content chunk, and tail latency measurements.
- **Controlled Experiments:** Model scaling, weight quantization, context length, prompt caching, and CPU/GPU memory placement comparisons.
- **Inference Serving:** HTTP-based inference API with request validation, admission control, and backend error handling.
- **Concurrent Load Testing:** System-level benchmarking of throughput, latency, reliability, and serving capacity.
- **Experiment Reporting:** Versioned JSON artifacts, statistical summaries, and comparative Markdown reports.
- **Deployment and Testing:** Unified CLI, Docker packaging, and automated cross-platform testing through GitHub Actions.


## Getting Started

**Requirements:** Python 3.12+, Ollama, and at least one locally installed generative model.

```bash
python -m pip install -e .
```

Display available commands:

```bash
modelmatrix --help

# python -m modelmatrix.cli.main --help
# python src/modelmatrix/cli/main.py --help
```

### Model Evaluation

```bash
modelmatrix evaluate --model gemma3:4b

# python -m modelmatrix.cli.inference_runner --model gemma3:4b
# python src/modelmatrix/cli/inference_runner.py --model gemma3:4b
```

### Performance Benchmarking

```bash
modelmatrix benchmark --model gemma3:4b --repetitions 5

# python -m modelmatrix.cli.benchmark_runner --model gemma3:4b --repetitions 5
# python src/modelmatrix/cli/benchmark_runner.py --model gemma3:4b --repetitions 5
```

### Benchmark Comparisons

```bash
modelmatrix compare --help

# python -m modelmatrix.cli.comparison_runner --help
# python src/modelmatrix/cli/comparison_runner.py --help
```

### Inference Serving

```bash
modelmatrix serve --model gemma3:4b --max-inflight 4

# python -m modelmatrix.cli.server_runner --model gemma3:4b --max-inflight 4
# python src/modelmatrix/cli/server_runner.py --model gemma3:4b --max-inflight 4
```

The inference server exposes the following endpoints:

- `GET /health` — Server liveness.
- `POST /generate` — Text generation.
- `GET /docs` — Interactive API documentation.

### Concurrent Load Testing

With the inference server running:

```bash
modelmatrix loadtest --requests 20 --concurrency 4

# python -m modelmatrix.serve.loadtest --requests 20 --concurrency 4
# python src/modelmatrix/serve/loadtest.py --requests 20 --concurrency 4
```

### Docker

Build and run the inference-serving application:

```bash
docker build -t modelmatrix:0.1.0 .
docker images modelmatrix
docker run --rm --name modelmatrix -p 127.0.0.1:8000:8000 modelmatrix:0.1.0 --model gemma3:4b
```

Ollama continues running on the host and provides the underlying inference runtime.

### Testing

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```


## Development Roadmap

- [x] Evaluation engine and dataset management
- [x] Reproducible experiment tracking
- [x] Local inference integration
- [x] Statistical performance benchmarking
- [x] Controlled model and configuration experiments
- [x] Inference serving, concurrency, and load testing
- [ ] Native C++20 and CUDA components
- [ ] Contiguous and paged KV-cache implementations
- [ ] Custom attention kernels and GPU profiling
- [ ] Inference runtime optimization
- [ ] Distributed inference and speculative decoding
- [ ] Production integration and observability


## Technology Stack

**Current:** Python, C++20, CUDA, CMake, HTTPX, Ollama, FastAPI, Pydantic, Uvicorn, pytest, CTest, Docker, GitHub Actions

**Planned:** PyTorch, NVIDIA Nsight, vLLM, llama.cpp


## Project Status

**Version:** v0.1.0

Under active development, with an emphasis on correctness, reproducibility, controlled experimentation, and measurable inference performance improvements.


## Author

Developed and maintained by Abhay Sharma.


## License

MIT © 2026 Abhay Sharma.
