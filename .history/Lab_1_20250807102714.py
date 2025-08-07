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
x = torch.tensor(X)
y = torch.tensor(Y)

# transfer to the GPU Device 
x = x .to(device)
y = y.to(device)

# compute the gaussain 
z = torch.exp(-0.5 * (x**2 + y**2))

#plot 
plt.imshow(z.cpu().numpy()) #Updated 
plt.tight_layout()
plt.show() 

