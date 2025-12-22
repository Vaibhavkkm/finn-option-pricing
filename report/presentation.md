# Physics-Informed Neural Networks for Black-Scholes Option Pricing
## Presentation Slides

---

# Slide 1: Title

## Physics-Informed Neural Networks for Black-Scholes Option Pricing

**Advanced Discretization Methods**

*A mesh-free approach to solving the Black-Scholes PDE*

---

# Slide 2: Outline

1. Problem: Option Pricing Challenge
2. Background: Black-Scholes PDE
3. Method: Physics-Informed Neural Networks
4. Implementation: Architecture & Training
5. Verification: Analytical Comparison
6. Convergence Studies
7. Method Comparison
8. Discussion & Conclusions

---

# Slide 3: The Problem

## Option Pricing Challenge

- **European options**: Right to buy/sell at strike price K at maturity T
- **Black-Scholes model**: Describes option price evolution
- **Traditional methods**: Finite differences, Monte Carlo
- **Limitations**: 
  - Mesh generation required
  - Curse of dimensionality
  - No analytical solution for exotic options

**Goal**: Solve Black-Scholes PDE using neural networks

---

# Slide 4: Black-Scholes PDE

## Mathematical Formulation

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0$$

**Conditions:**
- Terminal: V(S, T) = max(S - K, 0)
- Lower boundary: V(0, t) = 0  
- Upper boundary: V(S, t) → S - Ke^(-r(T-t)) as S → ∞

**Parameters:**
- K = 100 (strike), σ = 20%, r = 5%, T = 1 year

---

# Slide 5: What are PINNs?

## Physics-Informed Neural Networks

**Key Idea**: Embed physical laws into the learning process

![Neural network learns V(S, t) while satisfying the PDE]

**Loss Function:**
$$\mathcal{L} = \lambda_{pde}\mathcal{L}_{pde} + \lambda_{ic}\mathcal{L}_{ic} + \lambda_{bc}\mathcal{L}_{bc}$$

- L_pde: PDE residual at collocation points
- L_ic: Terminal condition error
- L_bc: Boundary condition error

---

# Slide 6: Why PINNs?

## Advantages Over Traditional Methods

| Feature | Finite Difference | PINN |
|---------|-------------------|------|
| Mesh required | Yes | No |
| Scales to high-D | Poorly | Well |
| Derivatives | Approximated | Exact (autodiff) |
| Complex geometry | Difficult | Easy |

**Perfect for**: Exotic options, multi-asset, inverse problems

---

# Slide 7: Network Architecture

## PINN Design

```
Input (S, t) → [Normalize] → [4 × 50 neurons, tanh] → V(S, t)
```

- **Hidden layers**: 4 layers × 50 neurons
- **Activation**: tanh (smooth, differentiable)
- **Parameters**: ~10,000 weights
- **Normalization**: S ∈ [0,1], t ∈ [0,1]

**Automatic differentiation** provides exact ∂V/∂t, ∂V/∂S, ∂²V/∂S²

---

# Slide 8: Collocation Points

## Discretization in PINNs

Instead of a grid, we sample **collocation points**

![Three sampling strategies: Uniform, LHS, Strike-clustered]

**Latin Hypercube Sampling (LHS):**
- Better space-filling than random
- No gaps, no clusters
- 5000 points used

---

# Slide 9: Training Process

## Two-Phase Optimization

**Phase 1: Adam (10,000 epochs)**
- Learning rate: 1e-3
- Broad exploration of parameter space

**Phase 2: L-BFGS (500 iterations)**
- Quasi-Newton method
- Fine-tuning for precision

**Loss weights**: λ_pde = 1, λ_ic = 10, λ_bc = 1

---

# Slide 10: Training Curves

## Loss Evolution

![Training loss decreases from ~1 to ~10^-4]

- **Total loss**: 4 orders of magnitude reduction
- **PDE loss**: Dominates initially
- **IC/BC loss**: Quickly satisfied
- **Training time**: ~95 seconds

---

# Slide 11: Verification Results

## Comparison with Analytical Solution

| Metric | Value |
|--------|-------|
| L2 Relative Error | 0.21% |
| Max Error | 0.83% |
| RMSE | 0.12 |

![Option surface comparison: PINN vs Analytical]

**Conclusion**: PINN accurately learns the Black-Scholes solution

---

# Slide 12: Error Distribution

## Where Does the PINN Struggle?

![Error heatmap showing highest errors near strike at maturity]

- Largest errors near **boundaries**
- Peak at **ATM region near maturity**
- Smooth error in interior domain

---

# Slide 13: Convergence Study 1

## Collocation Point Refinement

| N_points | L2 Error | Conv. Rate |
|----------|----------|------------|
| 500 | 3.5% | - |
| 1000 | 1.8% | 0.96 |
| 2000 | 0.85% | 1.08 |
| 5000 | 0.35% | 0.97 |
| 10000 | 0.15% | 1.22 |

**Observed**: Error ~ N^(-0.7)

*More points → better accuracy (as expected)*

---

# Slide 14: Convergence Study 2

## Architecture Refinement

![Plot: Accuracy vs Number of Parameters]

**Findings:**
- Deeper networks help until ~4 layers
- Diminishing returns after ~8000 parameters
- **Optimal**: 4 layers × 50 neurons

---

# Slide 15: Method Comparison

## PINN vs Finite Difference

| Method | L2 Error | Time |
|--------|----------|------|
| FD (200²) | 0.003% | 0.03s |
| PINN (5000) | 0.21% | ~200s |

**For 1D problems**: FD wins on speed and accuracy

**PINN advantages** emerge in:
- High dimensions (>3)
- Complex geometries
- Inverse problems

---

# Slide 16: Discretization Analysis

## Collocation = Mesh Refinement?

| FD Concept | PINN Analog |
|------------|-------------|
| Grid spacing Δx | Point density |
| Mesh refinement | More collocation points |
| Structured grid | No structure (mesh-free) |

**Falsifiable claim**: 
"Doubling collocation points halves the error"
→ Tested and confirmed (approximately)

---

# Slide 17: Key Takeaways

## Summary

1. ✓ PINNs solve Black-Scholes with < 1% error
2. ✓ Collocation points act like mesh refinement
3. ✓ LHS sampling outperforms uniform
4. ✓ 4×50 architecture is near-optimal
5. ✓ FD better for 1D; PINNs for high-D

**Contribution**: Rigorous verification + convergence analysis

---

# Slide 18: Limitations

## Honest Assessment

1. **Training time**: 100x slower than FD for this problem
2. **No error bounds**: Unlike FEM, no a priori estimates
3. **Hyperparameter tuning**: Architecture, lr, λ's
4. **Local minima**: Training can fail

**Mitigation**: Careful initialization, L-BFGS, resampling

---

# Slide 19: Future Work

## Extensions

- **American options**: Free boundary problems
- **Multi-asset**: High-dimensional PDEs (basket options)
- **Stochastic volatility**: Heston model
- **Inverse problems**: Calibrate σ from market prices

**PINNs excel** where traditional methods struggle

---

# Slide 20: Questions?

## Thank You

**Code & Report**: Available in project repository

**Key Figures:**
- Option surface
- Convergence plots
- Error heatmaps
- Method comparison

---

# Anticipated Q&A

## Potential Questions

**Q: Why use PINNs if FD is faster?**
A: For 1D European options, FD is preferred. PINNs shine in high dimensions, complex domains, and inverse problems.

**Q: How do you choose the number of collocation points?**
A: Convergence study shows 5000 is a good balance. Double if tighter accuracy needed.

**Q: Why tanh activation?**
A: Infinitely differentiable (needed for second derivatives), non-explosive gradients, proven effective for PDEs.

**Q: What about American options?**
A: Requires handling the early exercise boundary—an active research area for PINNs.

**Q: How do you verify the solution without analytical form?**
A: Use manufactured solutions, grid refinement studies, and comparison with established numerical methods.
