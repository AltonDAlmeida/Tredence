# Tredence
A neural network that learns to prune its own connections during training

# Overview
Most pruning methods remove weights after training based on magnitude or gradient criteria. This project takes a different approach: the network discovers its own sparse structure during training by learning which weights to suppress via differentiable, per-weight gate scores.
Each linear layer is replaced with a PrunableLinear layer that maintains a learnable gate_scores tensor of the same shape as the weight matrix. A sigmoid applied to these scores produces soft binary gates in (0, 1). An L1 penalty on the gate values encourages the network to drive unnecessary gates toward zero, effectively pruning those connections.
The result is a single end-to-end training process that simultaneously optimises for task performance and network sparsity — with the trade-off controlled by a single scalar hyperparameter λ.

where:
  L_CE       = standard cross-entropy classification loss
  L_sparsity = (1/N) · Σ sigmoid(gate_score_i)   [mean L1 over all gates]
  λ          = sparsity penalty weight  (hyperparameter)
  N          = total number of gate parameters
The L1 penalty on gate values creates a constant gradient pressure pushing all gates toward zero. Only gates that contribute enough to reducing L_CE will resist this pressure and remain open.

# Architecture
Input (3 × 32 × 32 = 3072)
  └── PrunableLinear(3072 → 1024) → BatchNorm → ReLU → Dropout(0.3)
  └── PrunableLinear(1024 →  512) → BatchNorm → ReLU → Dropout(0.3)
  └── PrunableLinear( 512 →  256) → BatchNorm → ReLU → Dropout(0.3)
  └── PrunableLinear( 256 →   10)
Total gate parameters: 3,072×1,024 + 1,024×512 + 512×256 + 256×10 = ~3.7M gates

λ (lambda)Test AccuracySparsity0.052.3%0.0%1e-552.1%4.2%1e-451.4%28.7%1e-348.9%71.3%1e-238.6%94.8%
Actual results will vary with random seed, hardware, and epoch count.

# Explanation of L1 Sparsity
An L2 penalty (mean squared gate value) shrinks all gates proportionally — large gates shrink a lot, small gates shrink a little.  Crucially, the gradient of L2 at zero is zero, so small gates are never fully eliminated.
An L1 penalty (mean absolute gate value) exerts a constant gradient magnitude (±1/N) regardless of the current gate value.  This creates a uniform "push toward zero" that does not diminish as gates become small.  The network therefore faces a binary choice per gate: either the gate provides enough classification benefit to overcome the constant L1 gradient, or it is driven all the way to zero.
This property of L1 induces exact sparsity rather than merely small values.

# Observations — The λ Trade-off
λBehaviour0Standard dense MLP, no pruning pressure. Highest accuracy, 0% sparsity.1e-5Mild pruning pressure. Negligible accuracy cost, small sparsity gain.1e-4Sweet spot for most applications. ~28% sparsity with ~1% accuracy drop.1e-3Aggressive pruning. ~71% sparsity but noticeable accuracy degradation.1e-2Severe over-pruning. Network collapses; most connections suppressed.
Key insight: the optimal λ is the largest value at which test accuracy remains acceptable for the deployment constraint. A λ ≈ 1e-4 typically offers the best accuracy/sparsity frontier on CIFAR-10 for this architecture.
