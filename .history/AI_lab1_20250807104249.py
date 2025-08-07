"""

AI Model: CLaude Sonnet 4 
"i am using mac apple silicon can you generate a python script that can plot 2D Gaussian function using numpy and matplotlib please."
"""


"""
# 2D Gaussian Function Plotting with Matplotlib and NumPy
# """

# import numpy as np
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

# def gaussian_2d(x, y, mu_x=0, mu_y=0, sigma_x=1, sigma_y=1, rho=0):
#     """
#     2D Gaussian function
    
#     Parameters:
#     x, y: coordinate arrays
#     mu_x, mu_y: mean values (centre of the Gaussian)
#     sigma_x, sigma_y: standard deviations
#     rho: correlation coefficient (-1 <= rho <= 1)
#     """
#     # Normalisation constant
#     norm = 1 / (2 * np.pi * sigma_x * sigma_y * np.sqrt(1 - rho**2))
    
#     # Exponent terms
#     x_term = ((x - mu_x) / sigma_x)**2
#     y_term = ((y - mu_y) / sigma_y)**2
#     xy_term = 2 * rho * (x - mu_x) * (y - mu_y) / (sigma_x * sigma_y)
    
#     # Complete 2D Gaussian
#     exponent = -(x_term + y_term - xy_term) / (2 * (1 - rho**2))
    
#     return norm * np.exp(exponent)

# # Create coordinate grids
# x = np.linspace(-5, 5, 100)
# y = np.linspace(-5, 5, 100)
# X, Y = np.meshgrid(x, y)

# # Parameters for the Gaussian (you can modify these)
# mu_x, mu_y = 0, 0           # Centre coordinates
# sigma_x, sigma_y = 1.5, 1   # Standard deviations
# rho = 0.3                   # Correlation coefficient

# # Calculate the 2D Gaussian
# Z = gaussian_2d(X, Y, mu_x, mu_y, sigma_x, sigma_y, rho)

# # Create figure with multiple subplots
# fig = plt.figure(figsize=(15, 5))

# # 1. Contour plot
# ax1 = fig.add_subplot(131)
# contour = ax1.contour(X, Y, Z, levels=20, colors='black', alpha=0.6)
# contourf = ax1.contourf(X, Y, Z, levels=20, cmap='viridis', alpha=0.8)
# ax1.set_xlabel('x')
# ax1.set_ylabel('y')
# ax1.set_title('2D Gaussian - Contour Plot')
# ax1.set_aspect('equal')
# fig.colorbar(contourf, ax=ax1)

# # 2. Filled contour plot
# ax2 = fig.add_subplot(132)
# contourf2 = ax2.contourf(X, Y, Z, levels=50, cmap='plasma')
# ax2.set_xlabel('x')
# ax2.set_ylabel('y')
# ax2.set_title('2D Gaussian - Filled Contour')
# ax2.set_aspect('equal')
# fig.colorbar(contourf2, ax=ax2)

# # 3. 3D surface plot
# ax3 = fig.add_subplot(133, projection='3d')
# surf = ax3.plot_surface(X, Y, Z, cmap='coolwarm', alpha=0.9, 
#                        linewidth=0, antialiased=True)
# ax3.set_xlabel('x')
# ax3.set_ylabel('y')
# ax3.set_zlabel('Probability Density')
# ax3.set_title('2D Gaussian - 3D Surface')
# fig.colorbar(surf, ax=ax3, shrink=0.5)

# plt.tight_layout()
# plt.show()

# # Print some information about the Gaussian
# print(f"2D Gaussian Parameters:")
# print(f"Centre: ({mu_x}, {mu_y})")
# print(f"Standard deviations: σx = {sigma_x}, σy = {sigma_y}")
# print(f"Correlation coefficient: ρ = {rho}")
# print(f"Maximum value: {np.max(Z):.4f}")

# # Optional: Save the plots
# # plt.savefig('2d_gaussian_plots.png', dpi=300, bbox_inches='tight')

# # Example with different parameters
# print("\n" + "="*50)
# print("Creating another example with different parameters...")

# # Different parameters
# mu_x2, mu_y2 = 1, -1
# sigma_x2, sigma_y2 = 2, 0.8
# rho2 = -0.5

# Z2 = gaussian_2d(X, Y, mu_x2, mu_y2, sigma_x2, sigma_y2, rho2)

# plt.figure(figsize=(10, 4))

# plt.subplot(121)
# plt.contourf(X, Y, Z2, levels=30, cmap='RdYlBu')
# plt.colorbar()
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title(f'2D Gaussian (μ=({mu_x2},{mu_y2}), σ=({sigma_x2},{sigma_y2}), ρ={rho2})')
# plt.axis('equal')

# plt.subplot(122)
# ax = plt.axes(projection='3d')
# ax.plot_surface(X, Y, Z2, cmap='viridis', alpha=0.8)
# ax.set_xlabel('x')
# ax.set_ylabel('y')
# ax.set_zlabel('Probability Density')
# ax.set_title('3D View')

# plt.tight_layout()
# plt.show()

"""

AI Model: CLaude Sonnet 4 
"can you convert this script to be pytorch and use tensors instead of numpy"
"""
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# Set device (use GPU if available)
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using device: {device}")

def gaussian_2d_torch(x, y, mu_x=0, mu_y=0, sigma_x=1, sigma_y=1, rho=0):
    """
    2D Gaussian function using PyTorch tensors
    
    Parameters:
    x, y: coordinate tensors
    mu_x, mu_y: mean values (centre of the Gaussian)
    sigma_x, sigma_y: standard deviations
    rho: correlation coefficient (-1 <= rho <= 1)
    """
    # Convert parameters to tensors on the same device
    mu_x = torch.tensor(mu_x, dtype=torch.float32, device=x.device)
    mu_y = torch.tensor(mu_y, dtype=torch.float32, device=x.device)
    sigma_x = torch.tensor(sigma_x, dtype=torch.float32, device=x.device)
    sigma_y = torch.tensor(sigma_y, dtype=torch.float32, device=x.device)
    rho = torch.tensor(rho, dtype=torch.float32, device=x.device)
    
    # Normalisation constant
    norm = 1 / (2 * torch.pi * sigma_x * sigma_y * torch.sqrt(1 - rho**2))
    
    # Exponent terms
    x_term = ((x - mu_x) / sigma_x)**2
    y_term = ((y - mu_y) / sigma_y)**2
    xy_term = 2 * rho * (x - mu_x) * (y - mu_y) / (sigma_x * sigma_y)
    
    # Complete 2D Gaussian
    exponent = -(x_term + y_term - xy_term) / (2 * (1 - rho**2))
    
    return norm * torch.exp(exponent)

# Create coordinate grids using PyTorch
x = torch.linspace(-5, 5, 100, device=device)
y = torch.linspace(-5, 5, 100, device=device)
X, Y = torch.meshgrid(x, y, indexing='xy')

# Parameters for the Gaussian (you can modify these)
mu_x, mu_y = 0, 0           # Centre coordinates
sigma_x, sigma_y = 1.5, 1   # Standard deviations
rho = 0.3                   # Correlation coefficient

# Calculate the 2D Gaussian using PyTorch
Z = gaussian_2d_torch(X, Y, mu_x, mu_y, sigma_x, sigma_y, rho)

# Convert tensors to numpy for plotting (matplotlib needs numpy arrays)
X_np = X.detach().cpu().numpy()
Y_np = Y.detach().cpu().numpy()
Z_np = Z.detach().cpu().numpy()

# Create figure with multiple subplots
fig = plt.figure(figsize=(15, 5))

# 1. Contour plot
ax1 = fig.add_subplot(131)
contour = ax1.contour(X_np, Y_np, Z_np, levels=20, colors='black', alpha=0.6)
contourf = ax1.contourf(X_np, Y_np, Z_np, levels=20, cmap='viridis', alpha=0.8)
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title('2D Gaussian - Contour Plot')
ax1.set_aspect('equal')
fig.colorbar(contourf, ax=ax1)

# 2. Filled contour plot
ax2 = fig.add_subplot(132)
contourf2 = ax2.contourf(X_np, Y_np, Z_np, levels=50, cmap='plasma')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title('2D Gaussian - Filled Contour')
ax2.set_aspect('equal')
fig.colorbar(contourf2, ax=ax2)

# 3. 3D surface plot
ax3 = fig.add_subplot(133, projection='3d')
surf = ax3.plot_surface(X_np, Y_np, Z_np, cmap='coolwarm', alpha=0.9, 
                    linewidth=0, antialiased=True)
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_zlabel('Probability Density')
ax3.set_title('2D Gaussian - 3D Surface')
fig.colorbar(surf, ax=ax3, shrink=0.5)

plt.tight_layout()
plt.show()

# Print some information about the Gaussian
print(f"2D Gaussian Parameters:")
print(f"Centre: ({mu_x}, {mu_y})")
print(f"Standard deviations: σx = {sigma_x}, σy = {sigma_y}")
print(f"Correlation coefficient: ρ = {rho}")
print(f"Maximum value: {torch.max(Z).item():.4f}")
print(f"Tensor shape: {Z.shape}")
print(f"Tensor device: {Z.device}")

# Optional: Save the plots
# plt.savefig('2d_gaussian_plots_pytorch.png', dpi=300, bbox_inches='tight')

# Example with different parameters
print("\n" + "="*50)
print("Creating another example with different parameters...")

# Different parameters
mu_x2, mu_y2 = 1, -1
sigma_x2, sigma_y2 = 2, 0.8
rho2 = -0.5

Z2 = gaussian_2d_torch(X, Y, mu_x2, mu_y2, sigma_x2, sigma_y2, rho2)
Z2_np = Z2.detach().cpu().numpy()

plt.figure(figsize=(10, 4))

plt.subplot(121)
plt.contourf(X_np, Y_np, Z2_np, levels=30, cmap='RdYlBu')
plt.colorbar()
plt.xlabel('x')
plt.ylabel('y')
plt.title(f'2D Gaussian (μ=({mu_x2},{mu_y2}), σ=({sigma_x2},{sigma_y2}), ρ={rho2})')
plt.axis('equal')

plt.subplot(122)
ax = plt.axes(projection='3d')
ax.plot_surface(X_np, Y_np, Z2_np, cmap='viridis', alpha=0.8)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('Probability Density')
ax.set_title('3D View')

plt.tight_layout()
plt.show()

# Demonstrate some PyTorch tensor operations
print("\n" + "="*30)
print("PyTorch Tensor Information:")
print(f"Original tensor dtype: {Z.dtype}")
print(f"Tensor requires_grad: {Z.requires_grad}")

# Example: Computing gradients (useful for optimization)
# Enable gradient computation for input coordinates
X_grad = torch.linspace(-5, 5, 100, device=device, requires_grad=True)
Y_grad = torch.linspace(-5, 5, 100, device=device, requires_grad=True)
X_mesh_grad, Y_mesh_grad = torch.meshgrid(X_grad, Y_grad, indexing='xy')

# Compute Gaussian with gradient tracking
Z_grad = gaussian_2d_torch(X_mesh_grad, Y_mesh_grad, 0, 0, 1, 1, 0)

# Example: compute the sum and its gradient
loss = torch.sum(Z_grad)
loss.backward()

print(f"Sum of Gaussian values: {loss.item():.4f}")
print(f"Gradient computed: {X_grad.grad is not None}")

# Performance comparison
print("\n" + "="*30)
print("Performance comparison:")

import time

# Timing PyTorch version
start_time = time.time()
for _ in range(100):
    Z_test = gaussian_2d_torch(X, Y, 0, 0, 1, 1, 0)
torch_time = time.time() - start_time

print(f"PyTorch version (100 iterations): {torch_time:.4f} seconds")
print(f"Using device: {device}")

if torch.cuda.is_available():
    print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
    
    
"""
AI Model: CLaude Sonnet 4
Prompt: now i need to i need to create a 2d sine function a sine function from pytorch whose angle 
is dependent on x and y coords of the pixels and another plot of the resulting tensor that 
shows the 'stripes' of this function
"""