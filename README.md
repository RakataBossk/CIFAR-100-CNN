# Classification CIFAR-100 : du CNN maison au transfert d'apprentissage

Classification des 100 classes de CIFAR-100 avec PyTorch. Quinze entraînements comparent des CNN conçus et entraînés depuis zéro à un ResNet-50 pré-entraîné sur ImageNet.

**Résultat principal : 81,4 % d'accuracy de validation** avec un ResNet-50 affiné, contre 62,0 % pour le meilleur CNN entraîné depuis zéro.

![Meilleure accuracy de validation de chaque entraînement](rapport/figures/validation_par_essai.svg)

## Résultats

| Approche | Paramètres entraînables | Meilleure accuracy de validation |
| --- | --- | --- |
| CNN simple (5 convolutions, tête dense) | 1,8 à 4,1 M | 60,7 % |
| Petit VGG (3 blocs de 2 convolutions) | 0,5 à 1,7 M | 57,8 % |
| VGG à 4 blocs, global average pooling | 4,7 M | 62,0 % |
| **ResNet-50 pré-entraîné, affinage de layer4 et fc** | **15,2 M** | **81,4 %** |

Les scores sont mesurés sur 5 000 images de validation, séparées de l'entraînement. Le score sur le jeu de test officiel (10 000 images) reste à mesurer.

Le [rapport complet](rapport/rapport.pdf) détaille chaque essai, l'effet de chaque paramètre (learning rate, padding, largeur, optimiseur, augmentation) et les problèmes rencontrés en chemin.

## Démarche

1. **CNN simple** (SGD, puis AdamW) : environ 58 %, avec du surapprentissage après 76 epochs.
2. **Petits VGG** : enchaînement de deux convolutions par bloc, tête dense réduite, early stopping.
3. **VGG à 4 blocs** : global average pooling, SGD Nesterov avec OneCycleLR, label smoothing, TrivialAugment et RandomErasing. Le réglage du learning rate fait passer ce modèle de 35 % à 62 %.
4. **Transfert d'apprentissage** : ResNet-50 pré-entraîné, images redimensionnées en 224 × 224, affinage de la dernière couche résiduelle avec des learning rates différents par couche.

À chaque epoch, le code suit sept métriques sur l'entraînement et la validation : perte, accuracy, accuracy équilibrée, F1-score macro, kappa de Cohen, top-2 et top-3 accuracy.

## Structure

| Fichier | Rôle |
| --- | --- |
| [main.py](main.py) | Chargement des données, choix du modèle, lancement de l'entraînement et du test |
| [CNN_architecture.py](CNN_architecture.py) | CNN maison (VGG à 4 blocs) |
| [train_process.py](train_process.py) | Boucle d'entraînement et de validation |
| [test_process.py](test_process.py) | Évaluation sur le jeu de test |
| [metrics_tools.py](metrics_tools.py) | Calcul des métriques et graphiques Plotly |
| [other_tools.py](other_tools.py) | Résumé des couches et des paramètres du modèle |
| [rapport/](rapport/) | Rapport Typst, PDF et script des figures |

## Installation

Python 3.15 et un GPU NVIDIA (CUDA 13.0) sont recommandés.

```bash
git clone https://github.com/RakataBossk/CIFAR-100-CNN.git
cd CIFAR-100-CNN
python -m venv venv
venv\Scripts\activate          # Windows ; sous Linux ou macOS : source venv/bin/activate
pip install -r requirements.txt
```

Sans GPU NVIDIA, retire la ligne `--extra-index-url` et les suffixes `+cu130` de `requirements.txt`.

Pour télécharger CIFAR-100 dans `dataset/` :

```bash
python -c "import torchvision; torchvision.datasets.CIFAR100('dataset', download=True)"
```

## Utilisation

```bash
python main.py --transfer-model-path chemin/vers/my_model.pth
```

| Argument | Défaut | Rôle |
| --- | --- | --- |
| `--transfer-model-path` | obligatoire | Poids du ResNet-50 (`.pth`) à affiner |
| `--dataset-path` | `./dataset` | Dossier contenant `cifar-100-python/` |
| `--results-path` | `./results` | Dossier où chaque essai crée son sous-dossier daté |

Chaque essai crée un dossier `results/AAAA-MM-JJ_HHhMMminSSsec/` contenant les courbes de chaque métrique (HTML) et un fichier `Results.txt`.

Pour régénérer les figures et le rapport :

```bash
python rapport/figures.py
typst compile rapport/rapport.typ
```
