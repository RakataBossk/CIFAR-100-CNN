import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split, Subset
from CNN_architecture import CNNClassifier
from other_tools import get_model_information
from train_process import train_model
from test_process import test_model
import os
from datetime import datetime
from time import time

epoch_number = 100
batch_size = 32
learning_rate = 0.025
dataset_path = "C:\\Users\\yolo5\\Documents\\UQAC\\vision_artificielle\\projet_cifar100\\dataset"
results_path = "C:\\Users\\yolo5\\Documents\\UQAC\\vision_artificielle\\projet_cifar100\\results"
NUM_CLASSES = 100


""" Create txt file for data save """
now = datetime.now()
my_folder_name = now.strftime("%Y-%m-%d_%H" + "h" + "%M" + "min" + "%S" + "sec")
os.makedirs(os.path.join(results_path, my_folder_name))
print("\nResult folder created")

txt_file = open(os.path.join(os.path.join(results_path, my_folder_name), "Results.txt"),
"a")

""" Data Transformation """
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])

target_transform = transforms\
    .Compose([
        transforms.Lambda(lambda y: torch.zeros(NUM_CLASSES, dtype=torch.float).scatter_(0, torch.tensor(y), value=1))
        ])

train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                      transforms.RandomHorizontalFlip(),
                                      transforms.TrivialAugmentWide(),
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
                                      transforms.RandomErasing(p=0.25),
                                      ])


""" Data import & Train, Validation & Test sets """

generator1 = torch.Generator().manual_seed(42)

train_set = torchvision.datasets.CIFAR100(dataset_path, 
                                           train=True,
                                           download=False,
                                           transform=train_transform, 
                                           target_transform=target_transform)

validation_base = torchvision.datasets.CIFAR100(dataset_path,
                                                train=True,
                                                download=False,
                                                transform=transform,
                                                target_transform=target_transform)

test_set = torchvision.datasets.CIFAR100(dataset_path, 
                                          train=False,
                                          download=False,
                                          transform=transform, 
                                          target_transform=target_transform)

train_set, validation_set = random_split(train_set, [45000, 5000], generator=generator1)

validation_set = Subset(validation_base, validation_set.indices)


""" Create the Python iterator for the train set (creating mini-batches) """
train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,
shuffle=True)


""" Create the Python iterator for the validation set """
validation_loader = torch.utils.data.DataLoader(validation_set, batch_size=batch_size,
shuffle=False)


# Load the first batch of images from the train set
images, labels = next(iter(train_loader))

# Get the shape of the images
image_shape = list(images.data.shape)

# Get automatically the number of channels of images
image_channel = image_shape[1]

""" Create the Python iterator for the test set """
test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)


""" Instanciation du modèle """
print("CUDA disponible :", torch.cuda.is_available())
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = CNNClassifier(image_channel, NUM_CLASSES).to(device=device)

get_model_information(model, txt_file)

""" Perte et optimiseur """
loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9,
                            weight_decay=5e-4, nesterov=True)

scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, 
                                                epochs=epoch_number, steps_per_epoch=len(train_loader))

t0 = time()
model = train_model(epoch_number, train_loader,
                    validation_loader, model,
                    optimizer, scheduler, loss_function, device, 
                    results_path, my_folder_name)
t_entrainement = time()-t0
print()
print(f"Modèle entrainé en {t_entrainement}s")
txt_file.write(f"\n{test_model}\n")

test_model = test_model(test_loader, model, loss_function, device, train_set.dataset.classes)
print(test_model)
txt_file.write(f"\nModèle entrainé en {t_entrainement}s sur {epoch_number} époques\n")

txt_file.write("\nTest avec plus de feature map par couche de convolution, sans padding same\n")

txt_file.close()