# PredictX – Automated Testing & Scenario Evaluation Report

Generated: 2026-12-01 06:42 UTC

## 1. Ten Industrial Fault & Edge-Case Scenarios

| # | Scenario | Machine | Failure | Prob | RUL (Days) | Health | Tier | Priority | Top Recommendation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | High Temperature | M101 | Yes | 55.0% | 42.2 | 58.6 | Warning | Critical | Check lubrication oil level/viscosity and inspect heat exchanger cooling flow. |
| 2 | High Vibration | M102 | Yes | 94.0% | 42.0 | 41.3 | Critical | Critical | Inspect bearings, check shaft alignment, and perform rotor balancing. |
| 3 | Missing Sensor Values | M103 | No | 0.0% | 74.4 | 100.0 | Excellent | Low | Continue routine condition monitoring and scheduled preventive inspection. |
| 4 | Sensor Drift | M104 | Yes | 99.5% | 14.6 | 27.7 | Critical | High | Inspect bearings and verify mounting bolt torque. |
| 5 | Critical Failure | M104 | Yes | 100.0% | 3.2 | 0.0 | Critical | Critical | Inspect bearings, check shaft alignment, and perform rotor balancing. |
| 6 | Healthy Machine | M108 | No | 0.0% | 92.3 | 100.0 | Excellent | Low | Continue routine condition monitoring and scheduled preventive inspection. |
| 7 | False Alarm | M105 | No | 0.0% | 83.7 | 100.0 | Excellent | Low | Continue routine condition monitoring and scheduled preventive inspection. |
| 8 | Multiple Sensor Faults | M109 | Yes | 100.0% | 4.3 | 0.0 | Critical | Critical | Inspect bearings, check shaft alignment, and perform rotor balancing. |
| 9 | Low RPM | M106 | No | 0.0% | 59.1 | 95.2 | Excellent | Critical | Inspect motor windings, VFD inverter output, and drive belt tension. |
| 10 | Pressure Drop | M103 | No | 34.0% | 60.0 | 78.9 | Good | Critical | Inspect hydraulic system for line leaks, seal wear, and relief valve failure. |

## 2. RAG AI Assistant Grounding Tests

- **Grounded Manual Question (`What causes high vibration?`)**: Found = `True`
- **Out-of-Scope Question (`What is the current Bitcoin market capitalization?`)**: Response = `I couldn't find this information in the uploaded manuals.`