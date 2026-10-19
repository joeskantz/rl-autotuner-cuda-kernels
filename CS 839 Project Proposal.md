### **Reinforcement Learning for CUDA GEMM Autotuning**

Group Members:

* Joseph Skantz ([jskantz@wisc.edu](mailto:jskantz@wisc.edu))  
* Dinesh Kumar Rajakumar ([drajakumar@wisc.edu](mailto:drajakumar@wisc.edu))

Project Type:

* Application Project

---

### **Background**

CUDA kernels are functions written using CUDA C++, and are designed to execute in parallel on the GPU. One fundamental type of kernel is the General Matrix Multiplication (GEMM). 

Let C \= A \* B, where $A\in {R}^{MxK}$, $B\in {R}^{KxN}$, and thus the result of this GEMM is a matrix $C\in {R}^{MxN}$. We say the triple (M, N, K) is the shape of this GEMM. 

Optimizing this is a nontrivial task (more on this below). Given different input matrix shapes/magnitudes, algorithmic approaches (and the memory traffic that follows), physical GPU architectures (amount of shared memory, number of available CUDA cores, etc.), all play a significant role in the execution performance of the kernel. In general, GEMMs with large dimensions are compute-bound, so the goal is to maximize arithmetic throughput on the GPU. GEMMs with small dimensions are memory-bound, so the goal is to maximize how fast data is handled within GPU memory.

### **Goal**

The goal of this project is to build a Reinforcement Learning agent, trained with PPO, that tunes the configuration of hand-written CUDA GEMM kernels for a given matrix shape. This would be achieved by reaching near-optimal throughput in as few kernel measurements (“rounds of tuning”) as possible. 

We will test whether adding hardware profile counters (such as Nsight Compute metrics) to the agent’s state results in faster tuning and ability to generalize better to arbitrary input shapes. We will also compare this agent’s performance to other common kernel-tuning methods.

### **Interesting and non-trivial? Why will anyone care?**

As a bit more background context, GEMMs are the building blocks for modern LLMs, accounting for the bulk of mathematical computation throughout both training and inference stages. As such, there is substantial investment and interest in the problem of tuning kernels, which will result in more performant AI systems, and faster end-to-end LLMs.

It is important to note that this is not a problem that can be solved once \- kernels must be re-tuned for every new GPU architecture, as well as every new algorithm/model architecture. When any of the matrix shapes or the hardware that is leveraged to operate on them changes, the kernel must be re-tuned accordingly. Therefore, an RL-based autotuner that learns once and can generalize to arbitrary matrix shapes would be highly useful. Being able to generalize tuning across GPU architectures would also be extremely beneficial, but is out of scope for this project.

In the preliminary research completed so far, profiler counters (Nsight Compute metrics) being included in the RL agent’s state, though tested, seems to be a relatively new approach to autotuning (2025 \- 2026). This seems like it would be helpful for the agent, as the information extends far beyond just the runtime of the kernel (providing rich metrics such as compute-to-memory ratio, warp states, throughput metrics, etc.). Thus, if successful, we could potentially contribute research and experimentation surrounding RL-based autotuning.

This project is **non-trivial** for the following reasons:

1) The search space for parameters is combinatorial and contains many cliffs. Considering a single GPU architecture and a single matrix shape, small changes to parameters can result in shared-memory or thread limits, register spills, occupancy issues, and various other undesirable performance hits. Furthermore, tuning an arbitrary parameter may only pay off when tuned with respect to the optimal value of some other parameter. This makes the optimal configuration tricky to identify.  
2) The approach to finding the best configuration relies heavily on the matrix shapes. As mentioned earlier, larger matrices tend to be compute bound, whereas smaller matrices tend to be memory bound. Thus, the policy must be able to recognize which of these situations it’s facing and tune the parameters which are most likely to result in better performance accordingly.  
3) Taking measurements of these kernels requires significant work. Each evaluation requires compiling CUDA C++ code, executing warm-up runs on the GPU, and timing repeated runs to account for machine/memory noise. 

### **Evaluating Success**

**Two questions** will be used to evaluate success. All evaluation measurements will be performed on the held-out GPT-2 matrix shapes, across 30 independently trained agents for each state condition (in state information section), with an allotted number of measurements per episode (a “budget”) \- perhaps 50 measurements, but this is subject to change. 

1) **Does including profiler counters in the state improve tuning efficiency and generalizability of our RL-based kernel autotuner?**  
* This question will be used to determine how much of a difference profiler counters (Nsight Compute metrics) make when they are provided to our RL agent. We predict this will improve results, as this is useful information that humans use when tuning kernels, giving clues as to *why* a configuration is slow. We will compare policies that were trained with runtime counters, versus policies trained without them.  
* Concretely, success means: the policy with counters reaches **\>= 90% of the exhaustive best throughput in at least 25% fewer measurements**, on average.  
* Results will be reported separately for memory-bound (decode) and compute-bound (prefill) shapes. This is because profiler counters are expected to help most on memory-bound kernels.


2) **How does our RL-based kernel autotuner stack up against other common tuning methods, in the number of measurements needed to reach near-optimal kernel performance?**   
* This question tests whether an RL-based approach to kernel tuning is generally worthwhile, compared to more proven tuning methods.  
* We will compare the best RL agent against three other methods:   
  * **Random search**: does our approach beat the floor (i.e. is it a useful tuning method at all)?  
  * **Greedy Hill Climbing**: does our approach beat the greedy, non-learning approach?  
  * **Bayesian Optimization**: does our approach beat the strongest method that starts from scratch on each shape?  
* Concretely:  
  * **Minimum**: the policy beats random search in number of measurements to 90% of the exhaustive best throughput  
  * **Target**: the policy matches or beats Bayesian optimization at modest budget sizes (25 and 50 measurements)  
  * **Strong**: the policy beats Bayesian optimization at small budgets (10 and 25 measurements), where knowledge learned from other shapes should matter most (i.e. memory-bound kernel shapes, where the default configuration is not close to the optimal)

    

### **Previous Code to Build Upon**

We don’t plan to leverage any previous code.

### **MDP Formalization**

**Kernel Design Space:**

| Parameter | Description | Possible Values (may change) | Related to (in the Profiler Counters) |
| :---- | :---- | :---- | :---- |
| BM, BN | Output tile size computed by one thread block in the GPU (BM=rows, BN=cols of output C)  | BM ∊ {16,32,64,128} BN ∊ {32, 64, 128} | Data reuse vs parallelism (compute and DRAM throughput) |
| BK | Depth of the slice that’s loaded into shared memory (along dimension K) | {8, 16, 32} | Shared-memory use per step (occupancy, shared-mem throughput) |
| TM, TN | Output sub-tile computed per individual thread, held in registers | TM, TN ∊ {1, 2, 4, 8} | Register reuse vs. register pressure (registers per thread, occupancy) |
| VEC | Load 4 floats per memory instruction (float4). Default loads just 1\. | On/Off | Memory instruction overhead (DRAM throughput) |
| STAGES | Number of K-slices kept in flight in shared memory.  1=no overlap, 2=double buffering, 3=triple buffering | STAGES ∊ {1, 2, 3} | Memory latency (stalls waiting on loads) |
| SPLIT-K | Number of pieces the K dimension is split into, each handled by a separate thread block; partial results are summed into C | SPLIT-K ∊ {1, 2, 4, 8} | Too few thread blocks to fill the GPU on small-M shapes (low compute and DRAM throughput) |
| PAD | Pad shared-memory rows so threads don’t collide on the same memory bank | On / Off | Serialized shared-memory accesses (bank conflicts) |

\*Disclaimer: Claude was used to help find parameters that are most often used in kernel tuning, as well as their common values. These will likely change as we begin working on the project. However, we made sure to include a sufficient number of parameters, as well as possible values such that leveraging RL (over an exhaustive search) will be needed, yet not too many parameters such that running RL algorithms would be computationally infeasible given our compute constraints.

**State:**

* **Matrix shape**: log M, log N, log K \- log scale is used, as dimensions span a huge range which wouldn’t be as effective to pass to a neural network (distinction between M=1 and M=16 would be lost with huge values such as M=50,257 (GPT-2 LM head dimension)  
* **Arithmetic intensity**: relative to the current M, N, and K values. This is represented as FLOPs per byte moved, which is a good indicator of whether a kernel is compute bound or memory bound.  
* **Current configuration**:  current value of each parameter  
* **Current performance**: last measured log throughput in GFLOPs  
* **Best throughput so far**: best measured log throughput in GFLOPs (and the associated parameters)  
* **Remaining tuning iterations**: how many measurements the agent has left in the current episode (i.e. how many distinct parameter changes can be made)  
* **Profiler counters:** from the last measurement \- occupancy, DRAM and shared-memory throughput, shared-memory bank conflicts per request, etc.


**Two state conditions** will be tested and compared:

1) The state without any profiler counters.  
2) The state with full runtime Nsight Compute counters.

**Actions:**

- Increase/Decrease: BM, BN, BK, TM, TN, STAGES, or SPLITK by one step (14 possible actions)  
- Toggle: VEC or PAD (2 possible actions)  
- STOP: (1 possible action), i.e. when the kernel is optimally tuned.

**Rewards:**

**${r}_{t}=\ [log(bes{t}_{t+1})\ -log(bes{t}_{t})]\ -cλ{\ }$**

* The best throughput from the previous timestep is compared to the best throughput from the current timestep. Log throughput is used here to ensure a 2x speedup is rewarded equally, regardless of whether the specific kernel is running at 400 GFLOPs or 40 TFLOPs.   
* **$λ$** represents the cost for taking a measurement. **$λ$** ∊ {0.001, 0.01} seems like a reasonable starting point, since ln(1.01) \= 0.01 (log scale to match the best throughput being measured on a log scale), this means **$λ$**\=0.01 represents a measurement improving by 1% or more would provide reward. I could also see initializing **$λ$** to be much higher in early episodes and then continually decreasing it to a value around 0.01 in later episodes (significant performance gains will likely be attained in early episodes and then taper off)   
* The term c specifies whether this exact configuration already has results in the cache (i.e. if the current configuration already has a measurement in cache, c=0, and the reward will be 0\. Otherwise, c=1).  
* This return function maximizes throughput while minimizing the number of measurements taken to get there.   
* The best throughput is calculated and stored based on the mean value for that configuration across 10 runs (in addition to GPU warm-up runs).  
* We will construct a caching layer to serve revisits to a particular state. This is especially important in scenarios where the agent moves one edit at a time, it may not want to keep exploring that direction, and the next action is to backtrack to the previous state. In this case, instead of rerunning all measurements, we can simply serve results from the cache. This will not count as an additional measurement for the agent.  
* This does not punish exploration \- since the rewards are based on the best configuration’s throughput found so far (at subsequent time steps), there is no penalization for trying a configuration that leads to worse throughput. This is necessary, because, as mentioned above, the search space for parameters is combinatorial and full of cliffs. The path to finding the optimal parameters will likely include several measurements where those cliffs are found, but we should not punish one current bad run/exploration, as it may be moving the parameters in a direction that is overall headed towards optimal.

**Discount:**

* The discount term, γ \= 0.99 will be used at each time step, not including time steps that encounter cached measurements. This will slightly bias towards finding improvements in the configuration space early on, and in combination with the lambda value (which penalizes how many measurements the agent takes), this should be effective in finding near-optimal configurations relatively quickly. I’m not exactly sure how altering γ and **$λ$** here would change results, so these may be subject to change.

**Algorithm:**

* We will use PPO, as it seems like this is a relatively standard choice for other similar work. From our understanding, it is advantageous when using action masking (which we will need in order to avoid invalid kernel configurations (exceeding shared memory, thread limits, etc.), and it seems to remain stable across random seeds. This could be subject to change if we later down the line find that another algorithm would better suit our goals.

### **AI Usage**

Claude Opus 5.5 was used to help generate ideas and refinements to this project proposal. Everything in this report was hand written, but some of the ideas and improvements were adapted from Claude’s guidance. Particularly, Claude was helpful in choosing starting values for the parameters, formulating the kernel design space, and making feasible design choices that align with the goals and scope of this project (i.e. researching which kernel tuning methods are most commonly used, reasonable percentages for success criteria, etc.).  
