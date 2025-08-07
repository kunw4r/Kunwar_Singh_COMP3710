import torch 
import numpy as np 

print ("Torch version: ", torch.__version__)

# Device configuration
device = torch.device('cuda'if torch.cuda.is_available() else 'cpu')