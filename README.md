\# MLP Acceleration on Xtensa LX6 via TIE



9.21x speedup on a two-layer MLP neural network using custom hardware

instructions written in TIE (Tensilica Instruction Extension) on the

Cadence Xtensa LX6 processor.



HW/SW Co-Design Lab - TU Dresden, Vodafone Chair, SS 2026

Supervisor: Shaown Mojumder



\---



\## Results



| Stage | Project | Description | Cycles | Speedup |

|-------|---------|-------------|--------|---------|

| A | mlp\_baseline | Pure C, -O0 | 552,087 | 1.00x |

| B | mlp\_MAC\_fusion | Scalar MLP\_MAC TIE instruction | 512,015 | 1.08x |

| C | mlp\_SIMD | 16-lane SIMD MLP\_MAC16 + VR\_mlp regfile | 88,972 | 6.20x |

| D | mlp\_dualDMEM | Dual DMEM memory banking + SIMD | 60,054 | 9.19x |

| E | mlp\_RELU\_QUANT | Fused ReLU + quantize instruction | 59,919 | 9.21x |



\---



\## Network
---



\## TIE Instructions



| Instruction | Purpose | Gates |

|-------------|---------|-------|

| MLP\_MAC | Scalar int8 x int8 MAC fusion | 2,325 |

| MLP\_MAC16 | 16-lane SIMD MAC | 9,278 |

| VR\_mlp regfile | 128-bit 16-entry register file | 16,609 |

| MLP\_RELU\_QUANT | Fused branchless ReLU + quantize | 146 |

| Total TIE overhead | | 30,691 gates (20.5%) |



\---



\## Repository Structure
Each project folder contains:

\- mlp.c or mlp\_tie.c: the C driver for that stage

\- mlp\_tie.tie: the TIE instruction definitions for that stage

\- mlp.h, activations.h, biases.h, weights\_w1.h, weights\_w2.h, reference\_output.h



\---



\## Key Insights



The biggest single gain came from widening the data path, not changing

the algorithm. Going from scalar (1.08x) to 16-lane SIMD (6.20x) meant

the processor could see 16 elements at once instead of 1.



Dual DMEM doubled memory bandwidth by placing weights in DRAM0 and

activations in DRAM1, letting both 128-bit loads issue in the same cycle.



The cheapest optimization was MLP\_RELU\_QUANT at 146 gates - a branchless

conditional move replacing a branching C function call per output neuron.



\---



\## How to Run



Requires Xtensa Xplorer 7.0.7 with processor config

hwsw\_codesign2019\_aligned (Xtensa LX6). Not buildable with standard GCC.



1\. File > Import > Xtensa Xplorer Workspace

2\. Attach mlp\_tie.tie via Configuration Overview

3\. Ctrl+S to save config

4\. Build and run each stage in the ISS simulator



\---



\## Environment



| Item | Value |

|------|-------|

| Processor | Cadence Xtensa LX6 |

| Config | hwsw\_codesign2019\_aligned |

| IDE | Xtensa Xplorer 7.0.7 |

| Institution | TU Dresden, Vodafone Chair |

| Semester | SS 2026 |



\---



\## Author



Muhammad Rehan Bukhari

M.Sc. Nanoelectronic Systems, TU Dresden

linkedin.com/in/rehan-bukhari

github.com/MuhammadRehanBukhari

