import torch 
import numpy as np 
import matplotlib.pyplot as plt

print ("Torch version: ", torch.__version__)

# Device configuration
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print("Using device:", device)

# grid for computing image, subdivide the space 
X, Y = np.mgrid[-4:4:0.01, -4:4:0.01]

#load into Pytorch tensors
x = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(Y, dtype=torch.float32)


# transfer to the GPU Device 
x = x .to(device)
y = y.to(device)

# compute the gaussian 

# Gaussian Function with 
#z = torch.exp(-0.5 * (x**2 + y**2))

#z = torch.exp(-0.5 * (x**2 + y**2)) * torch.sin(2 * np.pi * (x + y))  # Updated to include sine wave

#plot 
plt.imshow(z.cpu().numpy()) #Updated 
plt.tight_layout()
plt.show() 

