from torch import flatten
import torch.nn as nn

class CNNClassifier(nn.Module) :

    def __init__(self, in_channel, output_dim):
        super(CNNClassifier, self).__init__()

        self.conv1 = nn.Conv2d(in_channel, 64, 3)
        self.relu1 = nn.ReLU()
        self.BN1 = nn.BatchNorm2d(64)
        
        self.conv2 = nn.Conv2d(64, 64, 3, 2)
        self.relu2 = nn.ReLU()
        self.BN2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.relu3 = nn.ReLU()
        self.BN3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 128, 3, 2)
        self.relu4 = nn.ReLU()
        self.BN4 = nn.BatchNorm2d(128)
        
        self.conv5 = nn.Conv2d(128, 256, 3)
        self.relu5 = nn.ReLU()
        self.BN5 = nn.BatchNorm2d(256)
        
        self.fc1 = nn.Linear(2304 , 512)
        self.relufc1 = nn.ReLU()
        self.dropoutfc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, output_dim)

    def forward(self, x):
        z1 = self.conv1(x)
        a1 = self.relu1(z1)
        a1 = self.BN1(a1)
        
        z2 = self.conv2(a1)
        a2 = self.relu2(z2)
        a2 = self.BN2(a2)
        
        z3 = self.conv3(a2)
        a3 = self.relu3(z3)
        a3 = self.BN3(a3)
        
        z4 = self.conv4(a3)
        a4 = self.relu4(z4)
        a4 = self.BN4(a4)
        
        z5 = self.conv5(a4)
        a5 = self.relu5(z5)
        a5 = self.BN5(a5)
        
        a9 = flatten(a5, 1)
        
        z10 = self.fc1(a9)
        a10 = self.relufc1(z10)
        a10 = self.dropoutfc1(a10)
        
        z11 = self.fc2(a10)
        
        return z11