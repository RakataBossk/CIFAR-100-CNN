from torch import flatten
import torch.nn as nn

class CNNClassifier(nn.Module) :

    def __init__(self, in_channel, output_dim):
        super(CNNClassifier, self).__init__()

        self.conv1 = nn.Conv2d(in_channel, 32, 3, padding='same')
        self.relu1 = nn.ReLU()
        self.BN1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding='same')
        self.relu2 = nn.ReLU()
        self.BN2 = nn.BatchNorm2d(32)
        self.MaxPool1 = nn.MaxPool2d((2,2))


        self.conv3 = nn.Conv2d(32, 64, 3, padding='same')
        self.relu3 = nn.ReLU()
        self.BN3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding='same')
        self.relu4 = nn.ReLU()
        self.BN4 = nn.BatchNorm2d(64)
        self.MaxPool2 = nn.MaxPool2d((2,2))
        
        self.conv5 = nn.Conv2d(64, 128, 3, padding='same')
        self.relu5 = nn.ReLU()
        self.BN5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, 3, padding='same')
        self.relu6 = nn.ReLU()
        self.BN6 = nn.BatchNorm2d(128)
        self.MaxPool3 = nn.MaxPool2d((2,2))

        self.fc1 = nn.Linear(2048, 120)
        self.relufc1 = nn.ReLU()
        self.BNfc1 = nn.BatchNorm2d(120)
        self.DPfc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(120, output_dim)

    def forward(self, x):
        z1 = self.conv1(x)
        a1 = self.relu1(z1)
        a1 = self.BN1(a1)
        z2 = self.conv2(a1)
        a2 = self.relu2(z2)
        a2 = self.BN2(a2)
        m1 = self.MaxPool1(a2)
        
        z3 = self.conv3(m1)
        a3 = self.relu3(z3)
        a3 = self.BN3(a3)
        z4 = self.conv4(a3)
        a4 = self.relu4(z4)
        a4 = self.BN4(a4)
        m2 = self.MaxPool2(a4)
        
        z5 = self.conv5(m2)
        a5 = self.relu5(z5)
        a5 = self.BN5(a5)
        z6 = self.conv6(a5)
        a6 = self.relu6(z6)
        a6 = self.BN6(a6)
        m3 = self.MaxPool3(a6)
        
        a7 = flatten(m3, 1)
        
        z8 = self.fc1(a7)
        a8 = self.relufc1(z8)
        a8 = self.DPfc1(a8)
        
        z9 = self.fc2(a8)
        
        return z9