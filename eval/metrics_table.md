| Provider | Model | Prompt | Keyword recall | Citation acc. | Refusals | Judge correct. (1-5) | Judge grounded. (1-5) | Out-of-scope refused | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| hf | Qwen/Qwen2.5-0.5B-Instruct | v1 | 65% | 3% | 7% | 4.85 | 4.96 | 100% | 11.9s |
| hf | Qwen/Qwen2.5-0.5B-Instruct | v2 | 67% | 13% | 0% | 4.93 | 4.96 | 90% | 10.6s |
| mock | mock-extractive | v1 | 42% | 100% | 0% | 4.92 | 4.83 | 90% | 0.1s |
| mock | mock-extractive | v2 | 42% | 100% | 0% | 4.92 | 4.83 | 90% | 0.0s |
| azure | — | — | not run | not run | not run | not run | not run | not run | not run |
| bedrock | — | — | not run | not run | not run | not run | not run | not run | not run |
| ollama | — | — | not run | not run | not run | not run | not run | not run | not run |
