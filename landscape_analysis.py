"""
Loss Landscape Analysis: Curvature, Eigenspectrum, and Optimization Stability
Author: ML Research Intern Applicant
Description: Deep analysis of optimization landscape using higher-order derivatives
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from typing import Callable, Tuple, Dict

class LossLandscapeAnalyzer:
    """
    Analyzes loss landscape using calculus-based methods:
    1. Hessian eigenvalue spectrum
    2. Local curvature characterization
    3. Stability analysis
    4. Convergence rate prediction
    """
    
    def __init__(self, f: Callable, grad_f: Callable, hess_f: Callable):
        self.f = f
        self.grad_f = grad_f
        self.hess_f = hess_f
    
    def compute_eigenspectrum(self, x: np.ndarray) -> Dict:
        """
        Compute eigenvalue spectrum of Hessian
        
        The Hessian eigenvalues characterize local curvature:
        - All λ > 0: Local minimum (convex)
        - All λ < 0: Local maximum (concave)
        - Mixed signs: Saddle point
        - Large λ_max/λ_min ratio: Ill-conditioned
        
        Returns full eigenvalue analysis
        """
        H = self.hess_f(x)
        eigenvalues, eigenvectors = eigh(H)
        
        # Sort by magnitude
        idx = np.argsort(np.abs(eigenvalues))[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        return {
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors,
            'lambda_max': np.max(eigenvalues),
            'lambda_min': np.min(eigenvalues),
            'condition_number': np.max(np.abs(eigenvalues)) / (np.min(np.abs(eigenvalues)) + 1e-10),
            'num_positive': np.sum(eigenvalues > 0),
            'num_negative': np.sum(eigenvalues < 0),
            'num_zero': np.sum(np.abs(eigenvalues) < 1e-6),
            'point_type': self._classify_critical_point(eigenvalues)
        }
    
    def _classify_critical_point(self, eigenvalues: np.ndarray) -> str:
        """Classify critical point based on Hessian eigenvalues"""
        num_pos = np.sum(eigenvalues > 1e-6)
        num_neg = np.sum(eigenvalues < -1e-6)
        num_zero = np.sum(np.abs(eigenvalues) < 1e-6)
        
        if num_pos == len(eigenvalues):
            return "Local Minimum (Convex)"
        elif num_neg == len(eigenvalues):
            return "Local Maximum (Concave)"
        elif num_zero > 0:
            return "Degenerate Critical Point"
        else:
            return f"Saddle Point ({num_pos} pos, {num_neg} neg)"
    
    def analyze_along_direction(self, x0: np.ndarray, direction: np.ndarray, 
                               alpha_range: Tuple[float, float], 
                               num_points: int = 100) -> Dict:
        """
        Analyze function along a specific direction
        
        Computes: f(x0 + αd) for α ∈ [α_min, α_max]
        
        Uses Taylor expansion to predict:
        f(x0 + αd) ≈ f(x0) + α∇f(x0)ᵀd + (α²/2)dᵀHd
        
        Compares actual vs predicted values
        """
        direction = direction / np.linalg.norm(direction)  # Normalize
        alphas = np.linspace(alpha_range[0], alpha_range[1], num_points)
        
        # Compute at x0
        f0 = self.f(x0)
        grad0 = self.grad_f(x0)
        hess0 = self.hess_f(x0)
        
        # Directional derivative (first order)
        directional_deriv = np.dot(grad0, direction)
        
        # Directional curvature (second order)
        curvature = direction @ hess0 @ direction
        
        # Compute actual and predicted values
        actual_values = []
        linear_approx = []
        quadratic_approx = []
        
        for alpha in alphas:
            x = x0 + alpha * direction
            actual_values.append(self.f(x))
            
            # Taylor series approximations
            linear_approx.append(f0 + alpha * directional_deriv)
            quadratic_approx.append(f0 + alpha * directional_deriv + 
                                   0.5 * alpha**2 * curvature)
        
        return {
            'alphas': alphas,
            'actual': np.array(actual_values),
            'linear_approx': np.array(linear_approx),
            'quadratic_approx': np.array(quadratic_approx),
            'directional_derivative': directional_deriv,
            'directional_curvature': curvature,
            'direction': direction
        }
    
    def compute_gradient_lipschitz_constant(self, x: np.ndarray) -> float:
        """
        Estimate Lipschitz constant L of gradient
        
        The gradient is L-Lipschitz if:
        ||∇f(x) - ∇f(y)|| ≤ L||x - y|| for all x, y
        
        For twice-differentiable functions:
        L = sup ||H(x)|| = sup λ_max(H(x))
        
        This bounds the maximum curvature
        """
        H = self.hess_f(x)
        eigenvalues = np.linalg.eigvalsh(H)
        L = np.max(np.abs(eigenvalues))
        return L
    
    def predict_convergence_rate(self, x: np.ndarray) -> Dict:
        """
        Predict convergence rates for various optimizers
        
        Theoretical rates (strongly convex, smooth):
        
        Gradient Descent:
        - Step size α = 1/L
        - Rate: ρ_GD = (κ-1)/(κ+1) where κ = L/μ
        
        Heavy Ball Momentum:
        - Rate: ρ_HB = ((√κ - 1)/(√κ + 1))²
        - Faster than GD when κ > 1
        
        Newton's Method:
        - Quadratic convergence near minimum
        - Rate: ρ_N → 0 quadratically
        """
        spectrum = self.compute_eigenspectrum(x)
        lambda_max = spectrum['lambda_max']
        lambda_min = spectrum['lambda_min']
        
        if lambda_min <= 0:
            return {
                'warning': 'Not strongly convex (λ_min ≤ 0)',
                'gradient_descent_rate': None,
                'momentum_rate': None
            }
        
        kappa = lambda_max / lambda_min
        
        # Gradient descent convergence rate
        gd_rate = (kappa - 1) / (kappa + 1)
        
        # Heavy ball momentum convergence rate
        momentum_rate = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1))**2
        
        return {
            'condition_number': kappa,
            'gradient_descent_rate': gd_rate,
            'momentum_rate': momentum_rate,
            'speedup_ratio': gd_rate / momentum_rate if momentum_rate > 0 else float('inf'),
            'optimal_step_size': 2 / (lambda_max + lambda_min),
            'lipschitz_constant': lambda_max,
            'strong_convexity': lambda_min
        }


def quadratic_bowl_demo():
    """
    Analyze quadratic function with controlled eigenspectrum
    
    f(x) = (1/2)xᵀQx where Q is symmetric positive definite
    
    Properties:
    - Gradient: ∇f(x) = Qx
    - Hessian: H(x) = Q (constant!)
    - Eigenvalues of Q determine convergence
    - Perfect test bed for theoretical analysis
    """
    
    # Create quadratic with specific eigenvalues
    # λ₁ = 100, λ₂ = 1 → condition number κ = 100
    eigenvalues = np.array([100.0, 1.0])
    
    # Random orthogonal matrix for eigenvectors
    np.random.seed(42)
    Q_temp = np.random.randn(2, 2)
    Q_orth, _ = np.linalg.qr(Q_temp)
    
    # Construct Q = VΛVᵀ
    Q = Q_orth @ np.diag(eigenvalues) @ Q_orth.T
    
    def f(x):
        return 0.5 * x @ Q @ x
    
    def grad_f(x):
        return Q @ x
    
    def hess_f(x):
        return Q
    
    analyzer = LossLandscapeAnalyzer(f, grad_f, hess_f)
    
    print("=" * 70)
    print("LOSS LANDSCAPE ANALYSIS: QUADRATIC BOWL")
    print("=" * 70)
    
    # Analyze at a test point
    x_test = np.array([5.0, 5.0])
    
    print(f"\nTest point: {x_test}")
    print(f"Function value: {f(x_test):.4f}")
    print(f"Gradient: {grad_f(x_test)}")
    
    # Eigenspectrum analysis
    print("\n" + "-" * 70)
    print("EIGENSPECTRUM ANALYSIS")
    print("-" * 70)
    spectrum = analyzer.compute_eigenspectrum(x_test)
    print(f"Eigenvalues: {spectrum['eigenvalues']}")
    print(f"λ_max: {spectrum['lambda_max']:.2f}")
    print(f"λ_min: {spectrum['lambda_min']:.2f}")
    print(f"Condition number κ(H): {spectrum['condition_number']:.2f}")
    print(f"Point classification: {spectrum['point_type']}")
    
    # Convergence prediction
    print("\n" + "-" * 70)
    print("THEORETICAL CONVERGENCE RATES")
    print("-" * 70)
    conv_pred = analyzer.predict_convergence_rate(x_test)
    print(f"Condition number κ: {conv_pred['condition_number']:.2f}")
    print(f"Gradient Descent rate ρ_GD: {conv_pred['gradient_descent_rate']:.4f}")
    print(f"Heavy Ball rate ρ_HB: {conv_pred['momentum_rate']:.4f}")
    print(f"Momentum speedup factor: {conv_pred['speedup_ratio']:.2f}x")
    print(f"Optimal step size: {conv_pred['optimal_step_size']:.6f}")
    print(f"Lipschitz constant L: {conv_pred['lipschitz_constant']:.2f}")
    
    # Directional analysis along eigenvectors
    print("\n" + "-" * 70)
    print("DIRECTIONAL ANALYSIS ALONG PRINCIPAL AXES")
    print("-" * 70)
    
    for i, (eigenval, eigenvec) in enumerate(zip(spectrum['eigenvalues'], 
                                                  spectrum['eigenvectors'].T)):
        direction_analysis = analyzer.analyze_along_direction(
            x_test, eigenvec, alpha_range=(-2, 2), num_points=100
        )
        
        print(f"\nDirection {i+1} (eigenvalue = {eigenval:.2f}):")
        print(f"  Directional derivative: {direction_analysis['directional_derivative']:.4f}")
        print(f"  Directional curvature: {direction_analysis['directional_curvature']:.4f}")
    
    # Visualization
    visualize_landscape(analyzer, Q_orth, eigenvalues)
    
    return analyzer


def visualize_landscape(analyzer, eigenvectors, eigenvalues):
    """Visualize loss landscape and curvature"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Create grid in eigenspace
    x_range = np.linspace(-5, 5, 100)
    y_range = np.linspace(-5, 5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    
    # Transform to original space and compute function
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            # Point in eigenspace
            point_eigen = np.array([X[i, j], Y[i, j]])
            # Transform to original space
            point = eigenvectors @ point_eigen
            Z[i, j] = analyzer.f(point)
    
    # Plot 1: Contour plot
    ax = axes[0, 0]
    contour = ax.contour(X, Y, Z, levels=30, cmap='viridis')
    ax.clabel(contour, inline=True, fontsize=8)
    ax.set_xlabel('Eigendirection 1 (λ=%.1f)' % eigenvalues[0], fontsize=12)
    ax.set_ylabel('Eigendirection 2 (λ=%.1f)' % eigenvalues[1], fontsize=12)
    ax.set_title('Loss Landscape in Eigenspace', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.plot(0, 0, 'r*', markersize=15, label='Minimum')
    ax.legend()
    
    # Plot 2: 3D surface
    ax = axes[0, 1]
    ax.remove()
    ax = fig.add_subplot(2, 2, 2, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, 
                          edgecolor='none', antialiased=True)
    ax.set_xlabel('Eigendirection 1', fontsize=10)
    ax.set_ylabel('Eigendirection 2', fontsize=10)
    ax.set_zlabel('f(x)', fontsize=10)
    ax.set_title('3D Loss Surface', fontsize=14, fontweight='bold')
    fig.colorbar(surf, ax=ax, shrink=0.5)
    
    # Plot 3: Directional analysis along principal axis
    ax = axes[1, 0]
    
    x_test = eigenvectors @ np.array([3.0, 3.0])
    for i in range(len(eigenvalues)):
        direction = eigenvectors[:, i]
        analysis = analyzer.analyze_along_direction(x_test, direction, 
                                                    alpha_range=(-3, 3), 
                                                    num_points=100)
        
        ax.plot(analysis['alphas'], analysis['actual'], 
               label=f'Actual (λ={eigenvalues[i]:.1f})', linewidth=2)
        ax.plot(analysis['alphas'], analysis['quadratic_approx'], '--',
               label=f'Quadratic Approx', linewidth=2)
    
    ax.set_xlabel('Step size α', fontsize=12)
    ax.set_ylabel('f(x + αd)', fontsize=12)
    ax.set_title('Function Along Principal Directions', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence rate vs condition number
    ax = axes[1, 1]
    
    kappas = np.logspace(0, 3, 50)  # Condition numbers from 1 to 1000
    gd_rates = (kappas - 1) / (kappas + 1)
    momentum_rates = ((np.sqrt(kappas) - 1) / (np.sqrt(kappas) + 1))**2
    
    ax.semilogx(kappas, gd_rates, label='Gradient Descent', linewidth=2, color='blue')
    ax.semilogx(kappas, momentum_rates, label='Heavy Ball Momentum', linewidth=2, color='red')
    
    # Mark current problem
    current_kappa = eigenvalues[0] / eigenvalues[1]
    current_gd = (current_kappa - 1) / (current_kappa + 1)
    current_mom = ((np.sqrt(current_kappa) - 1) / (np.sqrt(current_kappa) + 1))**2
    ax.plot(current_kappa, current_gd, 'bo', markersize=10, label='Current Problem (GD)')
    ax.plot(current_kappa, current_mom, 'ro', markersize=10, label='Current Problem (Momentum)')
    
    ax.set_xlabel('Condition Number κ', fontsize=12)
    ax.set_ylabel('Convergence Rate ρ', fontsize=12)
    ax.set_title('Convergence Rate vs Conditioning\n(lower is faster)', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/landscape_analysis.png', dpi=300, bbox_inches='tight')
    print("\nSaved visualization to: landscape_analysis.png")


if __name__ == "__main__":
    analyzer = quadratic_bowl_demo()
    
    print("\n" + "=" * 70)
    print("LANDSCAPE ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nKey Concepts Demonstrated:")
    print("1. Hessian eigenvalue spectrum computation")
    print("2. Critical point classification via eigenvalues")
    print("3. Condition number and its impact on convergence")
    print("4. Directional curvature analysis")
    print("5. Theoretical convergence rate prediction")
    print("6. Lipschitz constant estimation")
    print("7. Taylor expansion accuracy along directions")
    print("8. Relationship between curvature and optimization difficulty")
