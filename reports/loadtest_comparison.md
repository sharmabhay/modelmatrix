Evaluate the effects of concurrent inference requests on latency, throughput, reliability, and resource utilization under hardware-constrained conditions.

## Experimental Environment

- OS: Windows
- GPU: NVIDIA GeForce GTX 1650 Ti
- VRAM: 4 GB
- RAM: 15.4 GB
- Backend: Ollama
- Model: qwen3.5:2b-q4_K_M


## Configuration

- Requested context length: 2048 tokens
- Maximum completion tokens: 64
- Temperature: 0.0
- Thinking: Disabled
- Server capacity: 4 concurrent requests
- Warmup requests: 2
- Measured requests per experiment: 20
- Client concurrency: 1, 2, 4, 8


## Results

|    Run ID    | Concurrency | Success Rate | Median Latency (s) | P95 Latency (s) | Successful Requests/s | Completion Tokens/s | Failures | HTTP 503 |
|--------------|-------------|--------------|--------------------|-----------------|-----------------------|---------------------|----------|----------|
| b5cc8f9cdec1 |      1      |    100.0%    |        1.15        |      1.16       |          0.87         |        46.84        |     0    |     0    |
| ff2b113b994f |      2      |    100.0%    |        1.58        |      1.63       |          1.23         |        66.53        |     0    |     0    |
| c0e77ce0ab8a |      4      |    100.0%    |        3.16        |      3.17       |          1.23         |        66.54        |     0    |     0    |
| 18764a7f9545 |      8      |     20.0%    |        2.40        |       N/A       |          1.12         |        60.22        |    16    |    16    |


## Observations

### Latency

- Median latency increased from 1.15s to 1.58s between concurrency 1 and 2.
- Increasing concurrency to 4 doubled median latency to 3.16s without meaningful throughput improvement.
- P95 latency was unavailable at concurrency 8 due to insufficient successful requests.

### Throughput

- Concurrency 2 improved aggregate token throughput by 42.0% compared with sequential inference.
- Throughput plateaued at approximately 66.5 tokens/s between concurrency 2 and 4, indicating backend saturation under the tested workload.

### Reliability and Admission Control

- Maintained a 100% success rate at concurrency levels 1, 2, and 4.
- At concurrency 8, admission control rejected 80% of requests with HTTP 503 responses, preventing excessive backend load.

### Resource Utilization
- Increasing concurrency beyond 2 provided negligible throughput gains despite increasing request latency.
- Further GPU profiling is required to identify the underlying compute, memory bandwidth, or scheduling bottleneck.


## Limitations

- Single local inference backend.
- Resource-constrained GPU.
- Closed-loop workload generation.
- Repeated prompts may benefit from prompt caching.
- Limited sample size for tail latency estimation.


## Conclusion

Concurrency 2 achieved the best balance between latency, throughput, and reliability on the NVIDIA GeForce GTX 1650 Ti under the tested workload, delivering a 42.0% throughput improvement over sequential inference without request failures.
