import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import random_split, Subset
from other_tools import get_model_information
from train_process import train_model
from test_process import test_model
import os
import argparse
from datetime import datetime
from time import time
#from CNN_architecture import CNNClassifier

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Entraînement d'un classifieur CIFAR-100")
parser.add_argument("--dataset-path", default=os.path.join(PROJECT_DIR, "dataset"),
                    help="Dossier contenant cifar-100-python/ (défaut : ./dataset)")
parser.add_argument("--results-path", default=os.path.join(PROJECT_DIR, "results"),
                    help="Dossier où créer le dossier de résultats de l'essai (défaut : ./results)")
parser.add_argument("--transfer-model-path", required=True,
                    help="Poids du ResNet-50 (.pth) à affiner")
args = parser.parse_args()

epoch_number = 15
batch_size = 32
#learning_rate = 0.025
dataset_path = args.dataset_path
results_path = args.results_path
transfer_model_path = args.transfer_model_path
classes = ['apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle', 
           'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle', 'caterpillar', 'cattle', 
           'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur', 
           'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard', 
           'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 
           'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree',
            'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 
            'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider', 
            'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger', 'tractor', 
            'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']
NUM_CLASSES = 100


""" Create txt file for data save """
now = datetime.now()
my_folder_name = now.strftime("%Y-%m-%d_%H" + "h" + "%M" + "min" + "%S" + "sec")
os.makedirs(os.path.join(results_path, my_folder_name))
print("\nResult folder created")

txt_file = open(os.path.join(os.path.join(results_path, my_folder_name), "Results.txt"),
"a")

""" Data Transformation """
transform = transforms.Compose([transforms.Resize(224),
                                transforms.ToTensor(),
                                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])

target_transform = transforms\
    .Compose([
        transforms.Lambda(lambda y: torch.zeros(NUM_CLASSES, dtype=torch.float).scatter_(0, torch.tensor(y), value=1))
        ])

train_transform = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.6,1.0)),
                                      transforms.RandomHorizontalFlip(),
                                      transforms.TrivialAugmentWide(),
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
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

#model = CNNClassifier(image_channel, NUM_CLASSES).to(device=device)
model = models.resnet50()
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(transfer_model_path, map_location=device, weights_only=True))
model = model.to(device)
model.eval()

for p in model.parameters():
    p.requires_grad = False

for p in model.fc.parameters():
    p.requires_grad = True

for block in model.layer4:
    for p in block.parameters():
        p.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Paramètres entrainables : {trainable:,}")
txt_file.write(f"Paramètres entrainables : {trainable}")

""" Perte et optimiseur """

loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.SGD([{"params": model.layer4.parameters(), "lr": 1e-3}, {"params": model.fc.parameters(), "lr": 1e-2}], 
                            momentum=0.9, weight_decay=1e-4, nesterov=True)

scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[1e-3, 1e-2], 
                                                epochs=epoch_number, steps_per_epoch=len(train_loader))

t0 = time()

model = train_model(epoch_number, train_loader,
                    validation_loader, model,
                    optimizer, scheduler, loss_function, device, 
                    results_path, my_folder_name)



t_entrainement = time()-t0
print()
print(f"Modèle entrainé en {t_entrainement}s")

test_model = test_model(test_loader, model, loss_function, device, train_set.dataset.classes, txt_file)
print(test_model)
txt_file.write(f"\nTest model : {test_model}\n")
txt_file.write(f"\nModèle entrainé en {t_entrainement}s sur {epoch_number} époques\n")

txt_file.close()