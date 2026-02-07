"""
Backpropagation and Neural Network Training: Calculus in Deep Learning
Author: ML Research Intern Applicant
Description: Detailed implementation showing chain rule, gradients, and higher-order derivatives
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Callable

class ActivationFunction:
    """Base class for activation functions with derivatives"""
    
    @staticmethod
    def forward(x: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    @staticmethod
    def second_derivative(x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Sigmoid(ActivationFunction):
    """
    Sigmoid activation: σ(x) = 1/(1 + e^(-x))
    
    Derivatives:
    - First: σ'(x) = σ(x)(1 - σ(x))
    - Second: σ''(x) = σ'(x)(1 - 2σ(x))
    
    Properties:
    - Smooth, bounded [0,1]
    - Saturates at extremes (vanishing gradient problem)
    - S-shaped curve
    """
    
    @staticmethod
    def forward(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        s = Sigmoid.forward(x)
        return s * (1 - s)
    
    @staticmethod
    def second_derivative(x: np.ndarray) -> np.ndarray:
        s = Sigmoid.forward(x)
        return s * (1 - s) * (1 - 2*s)


class ReLU(ActivationFunction):
    """
    ReLU activation: f(x) = max(0, x)
    
    Derivatives:
    - First: f'(x) = 1 if x > 0, else 0
    - Second: f''(x) = 0 (almost everywhere)
    
    Properties:
    - Non-saturating for x > 0
    - Piecewise linear
    - Dead neurons for x ≤ 0
    """
    
    @staticmethod
    def forward(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)
    
    @staticmethod
    def second_derivative(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)


class Tanh(ActivationFunction):
    """
    Hyperbolic tangent: tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))
    
    Derivatives:
    - First: tanh'(x) = 1 - tanh²(x) = sech²(x)
    - Second: tanh''(x) = -2tanh(x)(1 - tanh²(x))
    
    Properties:
    - Zero-centered (unlike sigmoid)
    - Bounded [-1,1]
    - Still saturates at extremes
    """
    
    @staticmethod
    def forward(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)
    
    @staticmethod
    def derivative(x: np.ndarray) -> np.ndarray:
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def second_derivative(x: np.ndarray) -> np.ndarray:
        t = np.tanh(x)
        return -2 * t * (1 - t**2)


class NeuralNetwork:
    """
    Feedforward neural network with detailed gradient computation
    
    Architecture: Input -> Hidden Layer(s) -> Output
    
    Demonstrates:
    1. Forward propagation
    2. Backpropagation via chain rule
    3. Gradient computation for all parameters
    4. Loss landscape analysis
    """
    
    def __init__(self, layer_sizes: List[int], activation: ActivationFunction = Sigmoid):
        """
        Initialize network with random weights
        
        Args:
            layer_sizes: [input_dim, hidden1_dim, ..., output_dim]
            activation: Activation function class
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.num_layers = len(layer_sizes)
        
        # Initialize weights using Xavier/Glorot initialization
        # W ~ N(0, 2/(n_in + n_out))
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers - 1):
            n_in, n_out = layer_sizes[i], layer_sizes[i+1]
            W = np.random.randn(n_in, n_out) * np.sqrt(2.0 / (n_in + n_out))
            b = np.zeros((1, n_out))
            self.weights.append(W)
            self.biases.append(b)
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """
        Forward propagation with caching for backprop
        
        For layer l:
        z^(l) = a^(l-1) W^(l) + b^(l)  (pre-activation)
        a^(l) = σ(z^(l))                (post-activation)
        
        Returns:
            output: Final layer activations
            activations: List of activations for each layer
            pre_activations: List of pre-activation values (z's)
        """
        activations = [X]  # a^(0) = X
        pre_activations = []
        
        current = X
        for i in range(self.num_layers - 1):
            z = current @ self.weights[i] + self.biases[i]
            pre_activations.append(z)
            
            # Use activation for hidden layers, linear for output
            if i < self.num_layers - 2:
                current = self.activation.forward(z)
            else:
                current = z  # Linear output layer
            
            activations.append(current)
        
        return current, activations, pre_activations
    
    def backward(self, X: np.ndarray, y: np.ndarray, 
                activations: List[np.ndarray], 
                pre_activations: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backpropagation: Compute gradients using chain rule
        
        Mathematical Foundation:
        
        For MSE loss: L = 1/2 ||y - ŷ||²
        
        Output layer gradient:
        δ^(L) = ∂L/∂z^(L) = (ŷ - y)
        
        Hidden layer gradient (chain rule):
        δ^(l) = ∂L/∂z^(l) = δ^(l+1) @ W^(l+1)ᵀ ⊙ σ'(z^(l))
        
        Weight gradients:
        ∂L/∂W^(l) = a^(l-1)ᵀ @ δ^(l)
        
        Bias gradients:
        ∂L/∂b^(l) = Σ δ^(l)
        
        Returns:
            weight_gradients: ∂L/∂W for each layer
            bias_gradients: ∂L/∂b for each layer
        """
        m = X.shape[0]  # batch size
        
        weight_gradients = []
        bias_gradients = []
        
        # Output layer error (δ^(L))
        # For MSE: ∂L/∂z^(L) = ŷ - y
        output = activations[-1]
        delta = (output - y) / m
        
        # Backpropagate through layers
        for i in range(self.num_layers - 2, -1, -1):
            # Compute gradients for current layer
            dW = activations[i].T @ delta
            db = np.sum(delta, axis=0, keepdims=True)
            
            weight_gradients.insert(0, dW)
            bias_gradients.insert(0, db)
            
            # Propagate error to previous layer (if not input layer)
            if i > 0:
                # δ^(l) = δ^(l+1) @ W^(l+1)ᵀ ⊙ σ'(z^(l))
                delta = (delta @ self.weights[i].T) * self.activation.derivative(pre_activations[i-1])
        
        return weight_gradients, bias_gradients
    
    def train(self, X: np.ndarray, y: np.ndarray, 
             learning_rate: float = 0.01, epochs: int = 1000, 
             verbose: bool = True) -> List[float]:
        """
        Train network using gradient descent
        
        Update rule:
        W^(l) := W^(l) - α ∂L/∂W^(l)
        b^(l) := b^(l) - α ∂L/∂b^(l)
        """
        loss_history = []
        
        for epoch in range(epochs):
            # Forward pass
            output, activations, pre_activations = self.forward(X)
            
            # Compute loss (MSE)
            loss = np.mean((output - y)**2)
            loss_history.append(loss)
            
            # Backward pass
            weight_grads, bias_grads = self.backward(X, y, activations, pre_activations)
            
            # Update parameters
            for i in range(len(self.weights)):
                self.weights[i] -= learning_rate * weight_grads[i]
                self.biases[i] -= learning_rate * bias_grads[i]
            
            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.6f}")
        
        return loss_history
    
    def compute_hessian_diagonal(self, X: np.ndarray, y: np.ndarray) -> List[np.ndarray]:
        """
        Approximate Hessian diagonal for curvature analysis
        
        For parameter θ, the Hessian is:
        H = ∂²L/∂θ²
        
        We approximate the diagonal using:
        H_ii ≈ (∂L/∂θ_i)²
        
        This gives insight into parameter sensitivity and curvature
        """
        output, activations, pre_activations = self.forward(X)
        weight_grads, bias_grads = self.backward(X, y, activations, pre_activations)
        
        # Approximate diagonal as squared gradients
        hessian_diag = []
        for i in range(len(self.weights)):
            h_W = weight_grads[i]**2
            hessian_diag.append(h_W)
        
        return hessian_diag


def demonstrate_backpropagation():
    """
    Comprehensive demonstration of backpropagation on XOR problem
    
    XOR is not linearly separable, requiring hidden layer
    Perfect test case for gradient-based learning
    """
    
    print("=" * 70)
    print("BACKPROPAGATION DEMONSTRATION: XOR PROBLEM")
    print("=" * 70)
    
    # XOR dataset
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    print("\nDataset (XOR):")
    print("Input -> Output")
    for i in range(len(X)):
        print(f"{X[i]} -> {y[i][0]}")
    
    # Create network: 2 inputs -> 4 hidden -> 1 output
    print("\n" + "-" * 70)
    print("NETWORK ARCHITECTURE")
    print("-" * 70)
    print("Input Layer: 2 neurons")
    print("Hidden Layer: 4 neurons (Sigmoid activation)")
    print("Output Layer: 1 neuron (Linear)")
    print(f"Total parameters: {2*4 + 4 + 4*1 + 1} = {2*4 + 4 + 4*1 + 1}")
    
    nn = NeuralNetwork([2, 4, 1], activation=Sigmoid)
    
    print("\n" + "-" * 70)
    print("TRAINING WITH GRADIENT DESCENT")
    print("-" * 70)
    
    # Train network
    loss_history = nn.train(X, y, learning_rate=0.5, epochs=5000, verbose=False)
    
    # Print results every 1000 epochs
    for epoch in [0, 1000, 2000, 3000, 4000, 4999]:
        if epoch < len(loss_history):
            print(f"Epoch {epoch:4d}: Loss = {loss_history[epoch]:.6f}")
    
    # Test trained network
    print("\n" + "-" * 70)
    print("FINAL PREDICTIONS")
    print("-" * 70)
    predictions, _, _ = nn.forward(X)
    
    print("Input  | Target | Prediction | Error")
    print("-" * 45)
    for i in range(len(X)):
        pred = predictions[i][0]
        target = y[i][0]
        error = abs(pred - target)
        print(f"{X[i]} |   {target}    |   {pred:.4f}   | {error:.4f}")
    
    # Analyze gradients
    print("\n" + "-" * 70)
    print("GRADIENT ANALYSIS (Chain Rule Demonstration)")
    print("-" * 70)
    
    output, activations, pre_activations = nn.forward(X)
    weight_grads, bias_grads = nn.backward(X, y, activations, pre_activations)
    
    print("\nGradient magnitudes by layer:")
    for i, (wg, bg) in enumerate(zip(weight_grads, bias_grads)):
        print(f"Layer {i+1}:")
        print(f"  Weight gradient norm: {np.linalg.norm(wg):.6f}")
        print(f"  Bias gradient norm:   {np.linalg.norm(bg):.6f}")
    
    # Curvature analysis
    print("\n" + "-" * 70)
    print("CURVATURE ANALYSIS (Approximate Hessian Diagonal)")
    print("-" * 70)
    
    hessian_diag = nn.compute_hessian_diagonal(X, y)
    for i, h in enumerate(hessian_diag):
        print(f"Layer {i+1} curvature (mean): {np.mean(h):.6f}")
        print(f"Layer {i+1} curvature (max):  {np.max(h):.6f}")
    
    # Visualize
    visualize_training(X, y, nn, loss_history)
    
    return nn, loss_history


def visualize_training(X, y, nn, loss_history):
    """Create comprehensive training visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Loss curve
    ax = axes[0, 0]
    ax.plot(loss_history, linewidth=2, color='blue')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('Training Loss Convergence', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: Decision boundary
    ax = axes[0, 1]
    
    # Create mesh grid
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    # Predict on mesh
    mesh_input = np.c_[xx.ravel(), yy.ravel()]
    Z, _, _ = nn.forward(mesh_input)
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    contour = ax.contourf(xx, yy, Z, levels=20, cmap='RdYlBu', alpha=0.8)
    plt.colorbar(contour, ax=ax, label='Prediction')
    
    # Plot data points
    for i in range(len(X)):
        color = 'red' if y[i][0] == 1 else 'blue'
        marker = 'o' if y[i][0] == 1 else 's'
        ax.scatter(X[i, 0], X[i, 1], c=color, marker=marker, 
                  s=200, edgecolors='black', linewidth=2,
                  label=f'Class {int(y[i][0])}' if i < 2 else '')
    
    ax.set_xlabel('x₁', fontsize=12)
    ax.set_ylabel('x₂', fontsize=12)
    ax.set_title('Learned Decision Boundary (XOR)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Activation function and derivatives
    ax = axes[1, 0]
    x = np.linspace(-5, 5, 200)
    
    sigmoid_vals = Sigmoid.forward(x)
    sigmoid_deriv = Sigmoid.derivative(x)
    sigmoid_deriv2 = Sigmoid.second_derivative(x)
    
    ax.plot(x, sigmoid_vals, label='σ(x)', linewidth=2, color='blue')
    ax.plot(x, sigmoid_deriv, label="σ'(x)", linewidth=2, color='red', linestyle='--')
    ax.plot(x, sigmoid_deriv2, label="σ''(x)", linewidth=2, color='green', linestyle=':')
    
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Sigmoid: Function and Derivatives', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    
    # Plot 4: Gradient flow analysis
    ax = axes[1, 1]
    
    # Compute gradients at different points
    epochs_to_check = [0, len(loss_history)//4, len(loss_history)//2, 
                       3*len(loss_history)//4, len(loss_history)-1]
    
    # We'll show final gradient magnitudes by layer
    output, activations, pre_activations = nn.forward(X)
    weight_grads, bias_grads = nn.backward(X, y, activations, pre_activations)
    
    layer_names = [f'Layer {i+1}' for i in range(len(weight_grads))]
    grad_norms = [np.linalg.norm(wg) for wg in weight_grads]
    
    colors_bar = ['skyblue', 'lightcoral']
    ax.bar(layer_names, grad_norms, color=colors_bar, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Gradient Norm', fontsize=12)
    ax.set_title('Gradient Magnitude by Layer\n(Final State)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('/home/claude/backpropagation_analysis.png', dpi=300, bbox_inches='tight')
    print("\nSaved visualization to: backpropagation_analysis.png")


def compare_activation_functions():
    """
    Compare different activation functions and their impact on training
    """
    print("\n" + "=" * 70)
    print("ACTIVATION FUNCTION COMPARISON")
    print("=" * 70)
    
    # XOR dataset
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    activations = {
        'Sigmoid': Sigmoid,
        'Tanh': Tanh,
        'ReLU': ReLU
    }
    
    results = {}
    
    for name, activation_fn in activations.items():
        print(f"\n{name} Activation:")
        nn = NeuralNetwork([2, 4, 1], activation=activation_fn)
        loss_history = nn.train(X, y, learning_rate=0.5, epochs=3000, verbose=False)
        
        predictions, _, _ = nn.forward(X)
        final_loss = loss_history[-1]
        
        print(f"  Final loss: {final_loss:.6f}")
        print(f"  Predictions: {predictions.flatten()}")
        
        results[name] = loss_history
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    for name, loss_hist in results.items():
        plt.plot(loss_hist, label=name, linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Activation Function Comparison on XOR', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('/home/claude/activation_comparison.png', dpi=300, bbox_inches='tight')
    print("\nSaved activation comparison to: activation_comparison.png")


if __name__ == "__main__":
    # Main demonstration
    nn, loss_history = demonstrate_backpropagation()
    
    # Activation comparison
    compare_activation_functions()
    
    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70)
    print("\nKey Calculus Concepts Demonstrated:")
    print("1. Chain rule in backpropagation")
    print("2. Gradient computation for all parameters")
    print("3. First and second derivatives of activation functions")
    print("4. Hessian diagonal approximation for curvature")
    print("5. Gradient flow through multiple layers")
    print("6. Impact of activation function smoothness on optimization")
