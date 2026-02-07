"""
Advanced Optimization Algorithms: Adam, RMSprop, and Convergence Analysis
Author: ML Research Intern Applicant
Description: Modern adaptive methods with theoretical foundations
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Dict, List, Tuple

class AdaptiveOptimizer:
    """
    Collection of adaptive optimization algorithms with convergence analysis
    
    Demonstrates understanding of:
    1. Adaptive learning rates via second-moment estimates
    2. Bias correction for moment estimates
    3. Convergence guarantees and rates
    4. Curvature adaptation without explicit Hessian
    """
    
    def __init__(self, f: Callable, grad_f: Callable):
        self.f = f
        self.grad_f = grad_f
    
    def adam(self, x0: np.ndarray, lr: float = 0.01, beta1: float = 0.9, 
            beta2: float = 0.999, eps: float = 1e-8, max_iter: int = 1000) -> Dict:
        """
        Adam (Adaptive Moment Estimation) optimizer
        
        Mathematical Foundation:
        
        First moment (mean): m_t = β₁m_{t-1} + (1-β₁)∇f(x_t)
        Second moment (variance): v_t = β₂v_{t-1} + (1-β₂)(∇f(x_t))²
        
        Bias correction:
        m̂_t = m_t / (1 - β₁ᵗ)
        v̂_t = v_t / (1 - β₂ᵗ)
        
        Update:
        x_{t+1} = x_t - α · m̂_t / (√v̂_t + ε)
        
        Properties:
        - Combines momentum (first moment) and RMSprop (second moment)
        - Adaptive per-parameter learning rates
        - Robust to noisy gradients
        - Bias correction for initialization
        - Theoretical convergence: O(1/√T) in convex case
        
        Args:
            x0: Initial point
            lr: Learning rate (α)
            beta1: First moment decay (typically 0.9)
            beta2: Second moment decay (typically 0.999)
            eps: Numerical stability constant
            max_iter: Maximum iterations
        """
        x = x0.copy()
        m = np.zeros_like(x)  # First moment
        v = np.zeros_like(x)  # Second moment
        
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = []
        
        for t in range(1, max_iter + 1):
            grad = self.grad_f(x)
            grad_norms.append(np.linalg.norm(grad))
            
            # Update biased first moment estimate
            m = beta1 * m + (1 - beta1) * grad
            
            # Update biased second moment estimate
            v = beta2 * v + (1 - beta2) * (grad ** 2)
            
            # Compute bias-corrected moment estimates
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            
            # Update parameters
            x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            
            if grad_norms[-1] < 1e-6:
                break
        
        return {
            'trajectory': np.array(trajectory),
            'f_values': np.array(f_values),
            'grad_norms': np.array(grad_norms),
            'iterations': len(trajectory),
            'final_value': f_values[-1],
            'method': 'Adam'
        }
    
    def rmsprop(self, x0: np.ndarray, lr: float = 0.01, beta: float = 0.9,
               eps: float = 1e-8, max_iter: int = 1000) -> Dict:
        """
        RMSprop (Root Mean Square Propagation)
        
        Mathematical Foundation:
        
        Running average of squared gradients:
        v_t = βv_{t-1} + (1-β)(∇f(x_t))²
        
        Update with adaptive learning rate:
        x_{t+1} = x_t - α / √(v_t + ε) · ∇f(x_t)
        
        Properties:
        - Divides learning rate by running average of gradient magnitude
        - Automatically adapts to parameter-specific scales
        - Works well for non-stationary objectives
        - No bias correction (unlike Adam)
        
        Intuition:
        - Large gradients → small effective learning rate
        - Small gradients → large effective learning rate
        - Balances update magnitudes across parameters
        """
        x = x0.copy()
        v = np.zeros_like(x)
        
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = []
        
        for t in range(max_iter):
            grad = self.grad_f(x)
            grad_norms.append(np.linalg.norm(grad))
            
            # Update running average of squared gradients
            v = beta * v + (1 - beta) * (grad ** 2)
            
            # Parameter update
            x = x - lr * grad / (np.sqrt(v) + eps)
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            
            if grad_norms[-1] < 1e-6:
                break
        
        return {
            'trajectory': np.array(trajectory),
            'f_values': np.array(f_values),
            'grad_norms': np.array(grad_norms),
            'iterations': len(trajectory),
            'final_value': f_values[-1],
            'method': 'RMSprop'
        }
    
    def adagrad(self, x0: np.ndarray, lr: float = 0.1, eps: float = 1e-8,
               max_iter: int = 1000) -> Dict:
        """
        AdaGrad (Adaptive Gradient)
        
        Mathematical Foundation:
        
        Accumulated squared gradients:
        G_t = G_{t-1} + (∇f(x_t))²
        
        Update:
        x_{t+1} = x_t - α / √(G_t + ε) · ∇f(x_t)
        
        Properties:
        - Adapts learning rate based on historical gradients
        - Larger updates for infrequent features
        - Smaller updates for frequent features
        - Learning rate monotonically decreases
        
        Limitation:
        - G_t grows monotonically → learning rate → 0
        - Can stop learning prematurely
        - RMSprop/Adam address this with exponential averaging
        """
        x = x0.copy()
        G = np.zeros_like(x)  # Accumulated squared gradients
        
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = []
        
        for t in range(max_iter):
            grad = self.grad_f(x)
            grad_norms.append(np.linalg.norm(grad))
            
            # Accumulate squared gradients
            G += grad ** 2
            
            # Parameter update
            x = x - lr * grad / (np.sqrt(G) + eps)
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            
            if grad_norms[-1] < 1e-6:
                break
        
        return {
            'trajectory': np.array(trajectory),
            'f_values': np.array(f_values),
            'grad_norms': np.array(grad_norms),
            'iterations': len(trajectory),
            'final_value': f_values[-1],
            'method': 'AdaGrad'
        }
    
    def adamw(self, x0: np.ndarray, lr: float = 0.01, beta1: float = 0.9,
             beta2: float = 0.999, weight_decay: float = 0.01, 
             eps: float = 1e-8, max_iter: int = 1000) -> Dict:
        """
        AdamW (Adam with decoupled Weight Decay)
        
        Mathematical Foundation:
        
        Differs from Adam by decoupling weight decay from gradient:
        
        Moments (same as Adam):
        m_t = β₁m_{t-1} + (1-β₁)∇f(x_t)
        v_t = β₂v_{t-1} + (1-β₂)(∇f(x_t))²
        
        Update with explicit L2 regularization:
        x_{t+1} = x_t - α(m̂_t / √v̂_t + λx_t)
        
        Key difference from Adam:
        - Adam applies weight decay to gradient
        - AdamW applies weight decay directly to parameters
        - More effective regularization
        - Better generalization in practice
        """
        x = x0.copy()
        m = np.zeros_like(x)
        v = np.zeros_like(x)
        
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = []
        
        for t in range(1, max_iter + 1):
            grad = self.grad_f(x)
            grad_norms.append(np.linalg.norm(grad))
            
            # Update moments
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad ** 2)
            
            # Bias correction
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            
            # Update with decoupled weight decay
            x = x - lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * x)
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            
            if grad_norms[-1] < 1e-6:
                break
        
        return {
            'trajectory': np.array(trajectory),
            'f_values': np.array(f_values),
            'grad_norms': np.array(grad_norms),
            'iterations': len(trajectory),
            'final_value': f_values[-1],
            'method': 'AdamW'
        }


def beale_function_demo():
    """
    Demonstrate adaptive optimizers on Beale's function
    
    Beale: f(x,y) = (1.5 - x + xy)² + (2.25 - x + xy²)² + (2.625 - x + xy³)²
    
    Properties:
    - Non-convex with steep valleys
    - Global minimum at (3, 0.5) with f(3, 0.5) = 0
    - Multiple local minima
    - Challenging for first-order methods
    - Tests optimizer robustness
    """
    
    def f(x):
        """Beale's function"""
        return ((1.5 - x[0] + x[0]*x[1])**2 + 
                (2.25 - x[0] + x[0]*x[1]**2)**2 + 
                (2.625 - x[0] + x[0]*x[1]**3)**2)
    
    def grad_f(x):
        """Gradient of Beale's function"""
        term1 = 1.5 - x[0] + x[0]*x[1]
        term2 = 2.25 - x[0] + x[0]*x[1]**2
        term3 = 2.625 - x[0] + x[0]*x[1]**3
        
        df_dx = (2*term1*(-1 + x[1]) + 
                2*term2*(-1 + x[1]**2) + 
                2*term3*(-1 + x[1]**3))
        
        df_dy = (2*term1*x[0] + 
                2*term2*2*x[0]*x[1] + 
                2*term3*3*x[0]*x[1]**2)
        
        return np.array([df_dx, df_dy])
    
    optimizer = AdaptiveOptimizer(f, grad_f)
    
    # Starting point
    x0 = np.array([0.0, 0.0])
    
    print("=" * 70)
    print("ADAPTIVE OPTIMIZATION COMPARISON: BEALE'S FUNCTION")
    print("=" * 70)
    print(f"Starting point: {x0}")
    print(f"Starting function value: {f(x0):.6f}")
    print(f"Global minimum at: [3.0, 0.5], f* = 0")
    print()
    
    # Run all optimizers
    results = {}
    
    print("-" * 70)
    print("ADAM OPTIMIZER")
    print("-" * 70)
    results['Adam'] = optimizer.adam(x0, lr=0.1, max_iter=2000)
    print(f"Iterations: {results['Adam']['iterations']}")
    print(f"Final point: {results['Adam']['trajectory'][-1]}")
    print(f"Final value: {results['Adam']['final_value']:.10f}")
    print()
    
    print("-" * 70)
    print("RMSPROP OPTIMIZER")
    print("-" * 70)
    results['RMSprop'] = optimizer.rmsprop(x0, lr=0.1, max_iter=2000)
    print(f"Iterations: {results['RMSprop']['iterations']}")
    print(f"Final point: {results['RMSprop']['trajectory'][-1]}")
    print(f"Final value: {results['RMSprop']['final_value']:.10f}")
    print()
    
    print("-" * 70)
    print("ADAGRAD OPTIMIZER")
    print("-" * 70)
    results['AdaGrad'] = optimizer.adagrad(x0, lr=1.0, max_iter=2000)
    print(f"Iterations: {results['AdaGrad']['iterations']}")
    print(f"Final point: {results['AdaGrad']['trajectory'][-1]}")
    print(f"Final value: {results['AdaGrad']['final_value']:.10f}")
    print()
    
    print("-" * 70)
    print("ADAMW OPTIMIZER")
    print("-" * 70)
    results['AdamW'] = optimizer.adamw(x0, lr=0.1, weight_decay=0.001, max_iter=2000)
    print(f"Iterations: {results['AdamW']['iterations']}")
    print(f"Final point: {results['AdamW']['trajectory'][-1]}")
    print(f"Final value: {results['AdamW']['final_value']:.10f}")
    print()
    
    # Visualization
    visualize_adaptive_optimization(optimizer, results)
    
    return optimizer, results


def visualize_adaptive_optimization(optimizer, results):
    """Create comprehensive visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Create contour plot of Beale's function
    x = np.linspace(-2, 4, 300)
    y = np.linspace(-2, 2, 300)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = optimizer.f(np.array([X[i, j], Y[i, j]]))
    
    # Plot 1: Optimization trajectories
    ax = axes[0, 0]
    contour = ax.contour(X, Y, np.log10(Z + 1), levels=30, alpha=0.6, cmap='viridis')
    ax.clabel(contour, inline=True, fontsize=8)
    
    colors = {'Adam': 'red', 'RMSprop': 'blue', 'AdaGrad': 'green', 'AdamW': 'orange'}
    
    for name, result in results.items():
        traj = result['trajectory']
        ax.plot(traj[:, 0], traj[:, 1], 'o-', color=colors[name], 
               label=name, markersize=2, linewidth=1.5, alpha=0.7)
    
    ax.plot(3.0, 0.5, 'k*', markersize=15, label='Global Minimum')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title("Optimization Trajectories on Beale's Function", fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 4)
    ax.set_ylim(-2, 2)
    
    # Plot 2: Function value convergence
    ax = axes[0, 1]
    for name, result in results.items():
        ax.semilogy(result['f_values'], color=colors[name], linewidth=2, label=name)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Function Value (log scale)', fontsize=12)
    ax.set_title('Convergence: Function Value', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Gradient norm convergence
    ax = axes[1, 0]
    for name, result in results.items():
        ax.semilogy(result['grad_norms'], color=colors[name], linewidth=2, label=name)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Gradient Norm (log scale)', fontsize=12)
    ax.set_title('Convergence: Gradient Magnitude', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Comparison metrics
    ax = axes[1, 1]
    
    methods = list(results.keys())
    iterations = [results[m]['iterations'] for m in methods]
    final_errors = [np.abs(results[m]['final_value']) for m in methods]
    
    x_pos = np.arange(len(methods))
    width = 0.35
    
    ax.bar(x_pos - width/2, iterations, width, label='Iterations', alpha=0.7, color='skyblue')
    ax.set_ylabel('Iterations', fontsize=12)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=15, ha='right')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Twin axis for errors
    ax2 = ax.twinx()
    ax2.bar(x_pos + width/2, final_errors, width, label='Final Error', alpha=0.7, color='lightcoral')
    ax2.set_ylabel('Final Error (log scale)', fontsize=12)
    ax2.set_yscale('log')
    ax2.legend(loc='upper right', fontsize=10)
    
    ax.set_title('Optimizer Performance Comparison', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/home/claude/adaptive_optimization.png', dpi=300, bbox_inches='tight')
    print("\nSaved visualization to: adaptive_optimization.png")


if __name__ == "__main__":
    optimizer, results = beale_function_demo()
    
    print("\n" + "=" * 70)
    print("ADAPTIVE OPTIMIZATION ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nKey Concepts Demonstrated:")
    print("1. Adaptive learning rates via moment estimation")
    print("2. Bias correction in Adam (vs no correction in RMSprop)")
    print("3. Effect of accumulated gradients (AdaGrad)")
    print("4. Decoupled weight decay (AdamW)")
    print("5. Convergence behavior on non-convex landscape")
    print("6. Robustness to poor conditioning")
