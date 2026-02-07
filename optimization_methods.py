"""
Advanced Optimization Methods: Gradients, Hessians, and Convergence Analysis
Author: ML Research Intern Applicant
Description: Demonstrates mastery of calculus-based optimization for machine learning
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List, Optional
from dataclasses import dataclass

@dataclass
class OptimizationResult:
    """Container for optimization results and analysis"""
    trajectory: np.ndarray
    function_values: np.ndarray
    gradient_norms: np.ndarray
    iterations: int
    convergence_rate: float
    final_value: float

class OptimizationAnalyzer:
    """
    Advanced optimization analyzer demonstrating:
    1. Gradient-based optimization
    2. Second-order methods (Newton, Quasi-Newton)
    3. Convergence analysis using gradients and Hessians
    4. Curvature and condition number analysis
    """
    
    def __init__(self, f: Callable, grad_f: Callable, hess_f: Optional[Callable] = None):
        """
        Initialize optimizer with objective function and derivatives
        
        Args:
            f: Objective function R^n -> R
            grad_f: Gradient function R^n -> R^n
            hess_f: Hessian function R^n -> R^(nxn) (optional for second-order methods)
        """
        self.f = f
        self.grad_f = grad_f
        self.hess_f = hess_f
    
    def gradient_descent(self, x0: np.ndarray, lr: float = 0.01, 
                        max_iter: int = 1000, tol: float = 1e-6) -> OptimizationResult:
        """
        First-order gradient descent with convergence tracking
        
        Theoretical foundation:
        - Update rule: x_{k+1} = x_k - α∇f(x_k)
        - Linear convergence for strongly convex functions
        - Convergence rate depends on condition number κ = λ_max/λ_min
        """
        x = x0.copy()
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = [np.linalg.norm(self.grad_f(x))]
        
        for i in range(max_iter):
            grad = self.grad_f(x)
            x = x - lr * grad
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            grad_norms.append(np.linalg.norm(grad))
            
            if grad_norms[-1] < tol:
                break
        
        # Estimate convergence rate (linear: ||x_{k+1} - x*|| ≤ ρ||x_k - x*||)
        convergence_rate = self._estimate_convergence_rate(f_values)
        
        return OptimizationResult(
            trajectory=np.array(trajectory),
            function_values=np.array(f_values),
            gradient_norms=np.array(grad_norms),
            iterations=len(trajectory),
            convergence_rate=convergence_rate,
            final_value=f_values[-1]
        )
    
    def newton_method(self, x0: np.ndarray, max_iter: int = 100, 
                     tol: float = 1e-6) -> OptimizationResult:
        """
        Second-order Newton's method using Hessian
        
        Theoretical foundation:
        - Update rule: x_{k+1} = x_k - H^{-1}(x_k)∇f(x_k)
        - Quadratic convergence near minimum
        - Uses curvature information for faster convergence
        - Requires positive definite Hessian for guaranteed descent
        """
        if self.hess_f is None:
            raise ValueError("Hessian function required for Newton's method")
        
        x = x0.copy()
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = [np.linalg.norm(self.grad_f(x))]
        
        for i in range(max_iter):
            grad = self.grad_f(x)
            hess = self.hess_f(x)
            
            # Check positive definiteness
            eigenvalues = np.linalg.eigvals(hess)
            if np.any(eigenvalues <= 0):
                print(f"Warning: Non-positive definite Hessian at iteration {i}")
                # Fall back to gradient descent step
                x = x - 0.01 * grad
            else:
                # Newton step: solve H(x_k) * p = -∇f(x_k)
                try:
                    direction = -np.linalg.solve(hess, grad)
                    x = x + direction
                except np.linalg.LinAlgError:
                    x = x - 0.01 * grad
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            grad_norms.append(np.linalg.norm(grad))
            
            if grad_norms[-1] < tol:
                break
        
        convergence_rate = self._estimate_convergence_rate(f_values)
        
        return OptimizationResult(
            trajectory=np.array(trajectory),
            function_values=np.array(f_values),
            gradient_norms=np.array(grad_norms),
            iterations=len(trajectory),
            convergence_rate=convergence_rate,
            final_value=f_values[-1]
        )
    
    def heavy_ball_momentum(self, x0: np.ndarray, lr: float = 0.01, 
                           beta: float = 0.9, max_iter: int = 1000, 
                           tol: float = 1e-6) -> OptimizationResult:
        """
        Heavy Ball (Classical Momentum) method
        
        Theoretical foundation:
        - Update: v_{k+1} = βv_k - α∇f(x_k), x_{k+1} = x_k + v_{k+1}
        - Accelerates convergence by incorporating momentum
        - Helps escape poor local curvature regions
        - Can achieve faster convergence than pure gradient descent
        """
        x = x0.copy()
        v = np.zeros_like(x)
        trajectory = [x.copy()]
        f_values = [self.f(x)]
        grad_norms = [np.linalg.norm(self.grad_f(x))]
        
        for i in range(max_iter):
            grad = self.grad_f(x)
            v = beta * v - lr * grad
            x = x + v
            
            trajectory.append(x.copy())
            f_values.append(self.f(x))
            grad_norms.append(np.linalg.norm(grad))
            
            if grad_norms[-1] < tol:
                break
        
        convergence_rate = self._estimate_convergence_rate(f_values)
        
        return OptimizationResult(
            trajectory=np.array(trajectory),
            function_values=np.array(f_values),
            gradient_norms=np.array(grad_norms),
            iterations=len(trajectory),
            convergence_rate=convergence_rate,
            final_value=f_values[-1]
        )
    
    def analyze_curvature(self, x: np.ndarray) -> dict:
        """
        Analyze local curvature using Hessian
        
        Returns:
        - eigenvalues: Curvature in principal directions
        - condition_number: κ(H) = λ_max/λ_min (affects convergence)
        - is_convex: Whether function is locally convex (H ≽ 0)
        - lipschitz_gradient: L = λ_max (bounds gradient Lipschitz constant)
        - strong_convexity: μ = λ_min (strong convexity parameter)
        """
        if self.hess_f is None:
            raise ValueError("Hessian function required for curvature analysis")
        
        hess = self.hess_f(x)
        eigenvalues = np.linalg.eigvals(hess)
        eigenvalues = np.real(eigenvalues)  # Take real part for stability
        
        lambda_max = np.max(eigenvalues)
        lambda_min = np.min(eigenvalues)
        
        return {
            'eigenvalues': eigenvalues,
            'condition_number': lambda_max / lambda_min if lambda_min > 0 else np.inf,
            'is_convex': lambda_min >= 0,
            'lipschitz_gradient': lambda_max,
            'strong_convexity': lambda_min,
            'theoretical_gd_rate': (lambda_max - lambda_min) / (lambda_max + lambda_min) if lambda_min > 0 else 1.0
        }
    
    def _estimate_convergence_rate(self, f_values: List[float]) -> float:
        """
        Estimate empirical convergence rate from function values
        
        For linear convergence: |f_{k+1} - f*| ≤ ρ|f_k - f*|
        We estimate ρ from the ratio of consecutive improvements
        """
        if len(f_values) < 3:
            return 1.0
        
        f_star = f_values[-1]  # Approximate optimum
        differences = np.abs(np.array(f_values[:-1]) - f_star)
        differences = differences[differences > 1e-10]  # Avoid division by zero
        
        if len(differences) < 2:
            return 0.0
        
        ratios = differences[1:] / differences[:-1]
        return np.median(ratios)


def rosenbrock_demo():
    """
    Demonstrate optimization on Rosenbrock function
    
    Rosenbrock: f(x,y) = (1-x)² + 100(y-x²)²
    - Non-convex with long narrow valley
    - Global minimum at (1,1) with f(1,1) = 0
    - Challenging for gradient descent due to poor conditioning
    - Hessian eigenvalues vary greatly (ill-conditioned)
    """
    
    # Define Rosenbrock function and derivatives
    def f(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
    
    def grad_f(x):
        df_dx = -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2)
        df_dy = 200*(x[1] - x[0]**2)
        return np.array([df_dx, df_dy])
    
    def hess_f(x):
        h11 = 2 - 400*x[1] + 1200*x[0]**2
        h12 = -400*x[0]
        h22 = 200
        return np.array([[h11, h12], [h12, h22]])
    
    optimizer = OptimizationAnalyzer(f, grad_f, hess_f)
    
    # Starting point
    x0 = np.array([-1.0, 1.0])
    
    print("=" * 70)
    print("ROSENBROCK FUNCTION OPTIMIZATION ANALYSIS")
    print("=" * 70)
    print(f"Starting point: {x0}")
    print(f"Starting function value: {f(x0):.6f}")
    print(f"Global minimum at: [1, 1], f* = 0")
    print()
    
    # Curvature analysis at starting point
    print("-" * 70)
    print("CURVATURE ANALYSIS AT STARTING POINT")
    print("-" * 70)
    curvature = optimizer.analyze_curvature(x0)
    print(f"Eigenvalues of Hessian: {curvature['eigenvalues']}")
    print(f"Condition number κ(H): {curvature['condition_number']:.2f}")
    print(f"Locally convex: {curvature['is_convex']}")
    print(f"Lipschitz constant (λ_max): {curvature['lipschitz_gradient']:.2f}")
    print(f"Strong convexity (λ_min): {curvature['strong_convexity']:.2f}")
    print(f"Theoretical GD convergence rate: {curvature['theoretical_gd_rate']:.4f}")
    print()
    
    # Method 1: Gradient Descent
    print("-" * 70)
    print("METHOD 1: GRADIENT DESCENT")
    print("-" * 70)
    gd_result = optimizer.gradient_descent(x0, lr=0.001, max_iter=5000)
    print(f"Iterations: {gd_result.iterations}")
    print(f"Final point: {gd_result.trajectory[-1]}")
    print(f"Final function value: {gd_result.final_value:.10f}")
    print(f"Final gradient norm: {gd_result.gradient_norms[-1]:.10f}")
    print(f"Empirical convergence rate: {gd_result.convergence_rate:.4f}")
    print()
    
    # Method 2: Heavy Ball Momentum
    print("-" * 70)
    print("METHOD 2: HEAVY BALL MOMENTUM")
    print("-" * 70)
    momentum_result = optimizer.heavy_ball_momentum(x0, lr=0.001, beta=0.9, max_iter=5000)
    print(f"Iterations: {momentum_result.iterations}")
    print(f"Final point: {momentum_result.trajectory[-1]}")
    print(f"Final function value: {momentum_result.final_value:.10f}")
    print(f"Final gradient norm: {momentum_result.gradient_norms[-1]:.10f}")
    print(f"Empirical convergence rate: {momentum_result.convergence_rate:.4f}")
    print()
    
    # Method 3: Newton's Method
    print("-" * 70)
    print("METHOD 3: NEWTON'S METHOD")
    print("-" * 70)
    newton_result = optimizer.newton_method(x0, max_iter=100)
    print(f"Iterations: {newton_result.iterations}")
    print(f"Final point: {newton_result.trajectory[-1]}")
    print(f"Final function value: {newton_result.final_value:.10f}")
    print(f"Final gradient norm: {newton_result.gradient_norms[-1]:.10f}")
    print(f"Empirical convergence rate: {newton_result.convergence_rate:.4f}")
    print()
    
    # Visualization
    visualize_optimization(optimizer, [gd_result, momentum_result, newton_result],
                          ['Gradient Descent', 'Heavy Ball', "Newton's Method"],
                          xlim=(-1.5, 1.5), ylim=(-0.5, 1.5))
    
    return optimizer, gd_result, momentum_result, newton_result


def visualize_optimization(optimizer, results, labels, xlim=(-2, 2), ylim=(-2, 2)):
    """Create comprehensive visualization of optimization trajectories"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Create contour plot
    x = np.linspace(xlim[0], xlim[1], 200)
    y = np.linspace(ylim[0], ylim[1], 200)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = optimizer.f(np.array([X[i, j], Y[i, j]]))
    
    # Plot 1: Optimization trajectories
    ax = axes[0, 0]
    contour = ax.contour(X, Y, Z, levels=30, alpha=0.6, cmap='viridis')
    ax.clabel(contour, inline=True, fontsize=8)
    
    colors = ['red', 'blue', 'green', 'orange']
    for result, label, color in zip(results, labels, colors):
        traj = result.trajectory
        ax.plot(traj[:, 0], traj[:, 1], 'o-', color=color, label=label, 
                markersize=3, linewidth=1.5, alpha=0.7)
        ax.plot(traj[0, 0], traj[0, 1], 'ko', markersize=8, label='Start' if label == labels[0] else '')
        ax.plot(traj[-1, 0], traj[-1, 1], 'k*', markersize=12, label='End' if label == labels[0] else '')
    
    ax.set_xlabel('x₁', fontsize=12)
    ax.set_ylabel('x₂', fontsize=12)
    ax.set_title('Optimization Trajectories on Function Landscape', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Function value convergence (log scale)
    ax = axes[0, 1]
    for result, label, color in zip(results, labels, colors):
        ax.semilogy(result.function_values, color=color, linewidth=2, label=label)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Function Value (log scale)', fontsize=12)
    ax.set_title('Convergence: Function Value', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Gradient norm convergence (log scale)
    ax = axes[1, 0]
    for result, label, color in zip(results, labels, colors):
        ax.semilogy(result.gradient_norms, color=color, linewidth=2, label=label)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Gradient Norm (log scale)', fontsize=12)
    ax.set_title('Convergence: Gradient Magnitude', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence rate analysis
    ax = axes[1, 1]
    method_names = [label for label in labels]
    rates = [result.convergence_rate for result in results]
    iterations = [result.iterations for result in results]
    
    x_pos = np.arange(len(method_names))
    ax.bar(x_pos, rates, color=colors[:len(results)], alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(method_names, rotation=15, ha='right')
    ax.set_ylabel('Convergence Rate ρ', fontsize=12)
    ax.set_title('Empirical Convergence Rates\n(lower is faster)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add iteration count as text on bars
    for i, (rate, iters) in enumerate(zip(rates, iterations)):
        ax.text(i, rate, f'{iters} iter', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('/home/claude/optimization_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved visualization to: optimization_analysis.png")


if __name__ == "__main__":
    # Run comprehensive demonstration
    optimizer, gd_result, momentum_result, newton_result = rosenbrock_demo()
    
    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("This demonstration shows:")
    print("1. Gradient-based first-order optimization (GD)")
    print("2. Momentum-accelerated optimization (Heavy Ball)")
    print("3. Second-order optimization using Hessian (Newton)")
    print("4. Curvature analysis via eigenvalues and condition number")
    print("5. Empirical convergence rate estimation")
    print("6. Comparison of convergence behavior across methods")
