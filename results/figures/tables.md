# Final results (program-level token latency; mean over seeds)

## E1: program-level token latency (s/token), 2x straggler

### LATS (HotpotQA)

| rate | router | avg | P95 | P99 | seeds |
|---|---|---|---|---|---|
| 0.1 | EFT | 0.0134 | 0.0135 | 0.0136 | 2 |
| 0.1 | LEAST | 0.0147 | 0.0156 | 0.0158 | 2 |
| 0.1 | AGENTIX | 0.0148 | 0.0163 | 0.0191 | 2 |
| 0.1 | LLMD | 0.0153 | 0.0189 | 0.0195 | 2 |
| 0.1 | RR | 0.0164 | 0.0170 | 0.0172 | 2 |
| 0.2 | EFT | 0.0136 | 0.0137 | 0.0137 | 2 |
| 0.2 | LEAST | 0.0150 | 0.0161 | 0.0169 | 2 |
| 0.2 | AGENTIX | 0.0151 | 0.0189 | 0.0195 | 2 |
| 0.2 | LLMD | 0.0153 | 0.0176 | 0.0190 | 2 |
| 0.2 | RR | 0.0166 | 0.0173 | 0.0174 | 2 |
| 0.4 | EFT | 0.0137 | 0.0138 | 0.0138 | 2 |
| 0.4 | LEAST | 0.0150 | 0.0159 | 0.0165 | 2 |
| 0.4 | AGENTIX | 0.0152 | 0.0171 | 0.0198 | 2 |
| 0.4 | LLMD | 0.0153 | 0.0165 | 0.0172 | 2 |
| 0.4 | RR | 0.0166 | 0.0175 | 0.0177 | 2 |
| 0.8 | EFT | 0.0137 | 0.0138 | 0.0139 | 2 |
| 0.8 | LEAST | 0.0150 | 0.0160 | 0.0164 | 2 |
| 0.8 | AGENTIX | 0.0151 | 0.0169 | 0.0200 | 2 |
| 0.8 | LLMD | 0.0153 | 0.0167 | 0.0172 | 2 |
| 0.8 | RR | 0.0167 | 0.0176 | 0.0179 | 2 |

### ShareGPT

| rate | router | avg | P95 | P99 | seeds |
|---|---|---|---|---|---|
| 1 | EFT | 0.0130 | 0.0140 | 0.0154 | 2 |
| 1 | LEAST | 0.0144 | 0.0242 | 0.0251 | 2 |
| 1 | AGENTIX | 0.0144 | 0.0247 | 0.0256 | 2 |
| 1 | LLMD | 0.0150 | 0.0257 | 0.0268 | 2 |
| 1 | RR | 0.0165 | 0.0272 | 0.0306 | 2 |
| 2 | EFT | 0.0141 | 0.0155 | 0.0165 | 2 |
| 2 | LEAST | 0.0157 | 0.0263 | 0.0290 | 2 |
| 2 | AGENTIX | 0.0156 | 0.0261 | 0.0277 | 2 |
| 2 | LLMD | 0.0171 | 0.0282 | 0.0302 | 2 |
| 2 | RR | 0.0178 | 0.0316 | 0.0341 | 2 |
| 4 | EFT | 0.0149 | 0.0166 | 0.0176 | 2 |
| 4 | LEAST | 0.0162 | 0.0266 | 0.0279 | 2 |
| 4 | AGENTIX | 0.0163 | 0.0266 | 0.0281 | 2 |
| 4 | LLMD | 0.0176 | 0.0296 | 0.0307 | 2 |
| 4 | RR | 0.0187 | 0.0317 | 0.0376 | 2 |
| 8 | EFT | 0.0154 | 0.0166 | 0.0171 | 2 |
| 8 | LEAST | 0.0168 | 0.0277 | 0.0288 | 2 |
| 8 | AGENTIX | 0.0169 | 0.0277 | 0.0288 | 2 |
| 8 | LLMD | 0.0175 | 0.0299 | 0.0310 | 2 |
| 8 | RR | 0.0190 | 0.0347 | 0.0372 | 2 |

## E2: EFT improvement over LEAST vs straggler slowdown

Improvement = (LEAST - EFT) / LEAST; positive means EFT is faster.

| workload | slowdown | avg | P95 | P99 |
|---|---|---|---|---|
| LATS (HotpotQA) | 1x | -0.3% | -0.2% | -0.1% |
| LATS (HotpotQA) | 1.5x | +5.1% | +7.6% | +7.4% |
| LATS (HotpotQA) | 2x | +9.5% | +15.1% | +18.6% |
| LATS (HotpotQA) | 3x | +12.7% | +19.7% | +23.1% |
| ShareGPT | 1x | +0.7% | +0.8% | +1.8% |
| ShareGPT | 1.5x | +3.2% | +23.2% | +22.3% |
| ShareGPT | 2x | +10.4% | +41.0% | +43.1% |
| ShareGPT | 3x | +17.4% | +59.4% | +60.8% |

## E3: EFT with no / predicted / oracle output lengths (s/token)

| workload | rate | length info | avg | P95 | P99 |
|---|---|---|---|---|---|
| LATS (HotpotQA) | 0.2 | no length info | 0.0136 | 0.0137 | 0.0137 |
| LATS (HotpotQA) | 0.2 | predicted lengths | 0.0136 | 0.0137 | 0.0137 |
| LATS (HotpotQA) | 0.2 | oracle lengths | 0.0136 | 0.0137 | 0.0137 |
| LATS (HotpotQA) | 0.8 | no length info | 0.0137 | 0.0138 | 0.0139 |
| LATS (HotpotQA) | 0.8 | predicted lengths | 0.0137 | 0.0138 | 0.0139 |
| LATS (HotpotQA) | 0.8 | oracle lengths | 0.0137 | 0.0138 | 0.0139 |
| ShareGPT | 1 | no length info | 0.0130 | 0.0140 | 0.0154 |
| ShareGPT | 1 | predicted lengths | 0.0130 | 0.0139 | 0.0157 |
| ShareGPT | 1 | oracle lengths | 0.0130 | 0.0140 | 0.0155 |
| ShareGPT | 2 | no length info | 0.0141 | 0.0155 | 0.0165 |
| ShareGPT | 2 | predicted lengths | 0.0140 | 0.0155 | 0.0165 |
| ShareGPT | 2 | oracle lengths | 0.0141 | 0.0157 | 0.0168 |
| ShareGPT | 4 | no length info | 0.0149 | 0.0166 | 0.0176 |
| ShareGPT | 4 | predicted lengths | 0.0149 | 0.0163 | 0.0172 |
| ShareGPT | 4 | oracle lengths | 0.0149 | 0.0162 | 0.0172 |
| ShareGPT | 8 | no length info | 0.0154 | 0.0166 | 0.0171 |
| ShareGPT | 8 | predicted lengths | 0.0153 | 0.0166 | 0.0171 |
| ShareGPT | 8 | oracle lengths | 0.0153 | 0.0165 | 0.0171 |

## Ablation: EFT cost model, v1 vs v2 (E1, 2x straggler, s/token)

| workload | rate | router | avg | P95 | P99 |
|---|---|---|---|---|---|
| LATS (HotpotQA) | 0.1 | EFT v2 (calibrated, batching-aware) | 0.0134 | 0.0135 | 0.0136 |
| LATS (HotpotQA) | 0.1 | EFT v1 (placeholder rates, FIFO wait) | 0.0139 | 0.0144 | 0.0144 |
| LATS (HotpotQA) | 0.1 | LEAST | 0.0147 | 0.0156 | 0.0158 |
| LATS (HotpotQA) | 0.2 | EFT v2 (calibrated, batching-aware) | 0.0136 | 0.0137 | 0.0137 |
| LATS (HotpotQA) | 0.2 | EFT v1 (placeholder rates, FIFO wait) | 0.0142 | 0.0145 | 0.0147 |
| LATS (HotpotQA) | 0.2 | LEAST | 0.0150 | 0.0161 | 0.0169 |
| LATS (HotpotQA) | 0.4 | EFT v2 (calibrated, batching-aware) | 0.0137 | 0.0138 | 0.0138 |
| LATS (HotpotQA) | 0.4 | EFT v1 (placeholder rates, FIFO wait) | 0.0143 | 0.0148 | 0.0148 |
| LATS (HotpotQA) | 0.4 | LEAST | 0.0150 | 0.0159 | 0.0165 |
| LATS (HotpotQA) | 0.8 | EFT v2 (calibrated, batching-aware) | 0.0137 | 0.0138 | 0.0139 |
| LATS (HotpotQA) | 0.8 | EFT v1 (placeholder rates, FIFO wait) | 0.0143 | 0.0149 | 0.0149 |
| LATS (HotpotQA) | 0.8 | LEAST | 0.0150 | 0.0160 | 0.0164 |
| ShareGPT | 1 | EFT v2 (calibrated, batching-aware) | 0.0130 | 0.0140 | 0.0154 |
| ShareGPT | 1 | EFT v1 (placeholder rates, FIFO wait) | 0.0147 | 0.0221 | 0.0252 |
| ShareGPT | 1 | LEAST | 0.0144 | 0.0242 | 0.0251 |
| ShareGPT | 2 | EFT v2 (calibrated, batching-aware) | 0.0141 | 0.0155 | 0.0165 |
| ShareGPT | 2 | EFT v1 (placeholder rates, FIFO wait) | 0.0157 | 0.0232 | 0.0267 |
| ShareGPT | 2 | LEAST | 0.0157 | 0.0263 | 0.0290 |
| ShareGPT | 4 | EFT v2 (calibrated, batching-aware) | 0.0149 | 0.0166 | 0.0176 |
| ShareGPT | 4 | EFT v1 (placeholder rates, FIFO wait) | 0.0166 | 0.0247 | 0.0281 |
| ShareGPT | 4 | LEAST | 0.0162 | 0.0266 | 0.0279 |
| ShareGPT | 8 | EFT v2 (calibrated, batching-aware) | 0.0154 | 0.0166 | 0.0171 |
| ShareGPT | 8 | EFT v1 (placeholder rates, FIFO wait) | 0.0171 | 0.0244 | 0.0300 |
| ShareGPT | 8 | LEAST | 0.0168 | 0.0277 | 0.0288 |

## E4: high concurrency, mixed output lengths (2x straggler, s/token)

conc = calls in flight across the cluster (time-averaged); peak = maximum.

| workload | rate | router | avg | P95 | P99 | conc | peak |
|---|---|---|---|---|---|---|---|
| ShareGPT | 16 | LEAST | 0.0173 | 0.0286 | 0.0327 | 40.1 | 140 |
| ShareGPT | 16 | EFT, no length info | 0.0157 | 0.0164 | 0.0180 | 40.9 | 140 |
| ShareGPT | 16 | EFT, predicted lengths | 0.0157 | 0.0163 | 0.0180 | 41.0 | 140 |
| ShareGPT | 16 | EFT, true lengths | 0.0157 | 0.0164 | 0.0179 | 41.2 | 140 |
| ShareGPT | 32 | LEAST | 0.0176 | 0.0285 | 0.0313 | 37.0 | 146 |
| ShareGPT | 32 | EFT, no length info | 0.0161 | 0.0174 | 0.0189 | 41.7 | 146 |
| ShareGPT | 32 | EFT, predicted lengths | 0.0161 | 0.0173 | 0.0186 | 42.1 | 146 |
| ShareGPT | 32 | EFT, true lengths | 0.0161 | 0.0178 | 0.0195 | 42.0 | 146 |
| ShareGPT | 64 | LEAST | 0.0175 | 0.0283 | 0.0302 | 36.4 | 148 |
| ShareGPT | 64 | EFT, no length info | 0.0164 | 0.0179 | 0.0228 | 42.3 | 148 |
| ShareGPT | 64 | EFT, predicted lengths | 0.0164 | 0.0187 | 0.0230 | 42.8 | 148 |
| ShareGPT | 64 | EFT, true lengths | 0.0164 | 0.0187 | 0.0230 | 42.7 | 148 |
| Mixed (LATS + ShareGPT) | 16 | LEAST | 0.0182 | 0.0311 | 0.0325 | 32.0 | 156 |
| Mixed (LATS + ShareGPT) | 16 | EFT, no length info | 0.0170 | 0.0184 | 0.0199 | 33.0 | 156 |
| Mixed (LATS + ShareGPT) | 16 | EFT, predicted lengths | 0.0170 | 0.0184 | 0.0202 | 33.1 | 156 |
| Mixed (LATS + ShareGPT) | 16 | EFT, true lengths | 0.0169 | 0.0186 | 0.0197 | 32.9 | 156 |
| Mixed (LATS + ShareGPT) | 32 | LEAST | 0.0186 | 0.0311 | 0.0319 | 32.7 | 164 |
| Mixed (LATS + ShareGPT) | 32 | EFT, no length info | 0.0175 | 0.0190 | 0.0202 | 33.6 | 164 |
| Mixed (LATS + ShareGPT) | 32 | EFT, predicted lengths | 0.0175 | 0.0189 | 0.0211 | 33.6 | 164 |
| Mixed (LATS + ShareGPT) | 32 | EFT, true lengths | 0.0175 | 0.0189 | 0.0208 | 33.6 | 164 |
| Mixed (LATS + ShareGPT) | 64 | LEAST | 0.0189 | 0.0315 | 0.0358 | 33.5 | 167 |
| Mixed (LATS + ShareGPT) | 64 | EFT, no length info | 0.0179 | 0.0200 | 0.0231 | 34.0 | 168 |
| Mixed (LATS + ShareGPT) | 64 | EFT, predicted lengths | 0.0180 | 0.0201 | 0.0247 | 33.9 | 168 |
| Mixed (LATS + ShareGPT) | 64 | EFT, true lengths | 0.0179 | 0.0200 | 0.0237 | 34.0 | 167 |

