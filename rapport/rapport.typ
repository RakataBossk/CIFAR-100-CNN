#set document(title: "Classification CIFAR-100 par réseaux convolutifs")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.2cm), numbering: "1")
#set text(lang: "fr", size: 10.5pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.9em)
#show heading.where(level: 2): set block(above: 1.2em, below: 0.7em)
#show figure.caption: set text(size: 9pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#set table(align: left, stroke: (x, y) => if y == 0 { (bottom: 0.7pt) } else { (bottom: 0.3pt + luma(200)) }, inset: 5pt)

#let qa(question, answer) = block(breakable: false, above: 1em)[
  *#question* \
  #answer
]

#align(center)[
  #text(size: 17pt, weight: "bold")[Classification CIFAR-100 par réseaux convolutifs]
  #v(0.3em)
  #text(size: 11pt)[Mini-projet de vision artificielle, UQAC]
  #v(0.2em)
  #text(size: 10pt, fill: luma(90))[Décembre 2026]
]

#v(1em)

#block(fill: luma(244), inset: 10pt, radius: 3pt, width: 100%)[
  *Résumé.* Le meilleur modèle atteint *81,4 % d'accuracy de validation* sur CIFAR-100. C'est un ResNet-50 pré-entraîné, affiné sur ses dernières couches. Le meilleur CNN entraîné depuis zéro plafonne à *62,0 %*. Quinze entraînements, menés du 23 au 26 décembre 2026 sur quatre familles d'architectures, montrent que le transfert d'apprentissage pèse plus que tout réglage d'architecture.
]

#outline(depth: 1, indent: auto)

= Introduction

Ce mini-projet vise à classer les 100 catégories d'images de CIFAR-100. Ce rapport retrace les résultats des quinze entraînements, l'effet de chaque paramètre modifié et les questions soulevées en chemin.

Les chiffres viennent des courbes enregistrées à chaque epoch (dossier `results/`), des notes des fichiers `Results.txt` et de l'historique git du projet. Les figures sont générées par `rapport/figures.py` à partir de ces courbes.

= Données et prétraitement

CIFAR-100 compte 60 000 images couleur de 32 × 32 pixels, réparties en 100 classes de 600 images. Le jeu d'entraînement officiel (50 000 images) est découpé en 45 000 images d'entraînement et 5 000 de validation, avec une graine fixe (42). Les 10 000 images de test officielles servent au test final.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, right, left),
    [Ensemble], [Images], [Transformations],
    [Entraînement], [45 000], [Augmentation aléatoire puis normalisation],
    [Validation], [5 000], [Normalisation seule],
    [Test], [10 000], [Normalisation seule],
  ),
  caption: [Découpage du jeu de données.],
)

La normalisation utilise la moyenne (0,5071 ; 0,4865 ; 0,4409) et l'écart-type (0,2673 ; 0,2564 ; 0,2762) de CIFAR-100. Les étiquettes sont encodées en vecteurs one-hot de 100 valeurs.

L'augmentation s'est enrichie au fil du projet :

+ Recadrage aléatoire 32 × 32 avec marge de 4 pixels et retournement horizontal (premiers essais).
+ Ajout de TrivialAugmentWide et de RandomErasing (p = 0,25) avec l'architecture VGG à 4 blocs.
+ Pour le ResNet-50 : redimensionnement en 224 × 224, RandomResizedCrop (échelle 0,6 à 1,0), retournement et TrivialAugmentWide.

Au départ, la validation était tirée du jeu augmenté et voyait donc des images transformées au hasard. Depuis le 26 décembre, elle est relue dans une copie non augmentée du jeu (`Subset` sur les mêmes indices). Ses scores mesurent ainsi le modèle sur des images intactes, comme le test.

= Architectures étudiées

Quatre familles ont été testées, des plus simples aux plus profondes. Dans les CNN maison, chaque convolution est suivie d'une ReLU puis d'une BatchNorm.

#figure(
  text(size: 9pt, table(
    columns: (auto, auto, 1.6fr, 1.4fr, auto),
    align: (left, left, left, left, right),
    [Famille], [Var.], [Structure], [Tête de classification], [Paramètres],
    [A. CNN simple], [A1], [5 convolutions 3 × 3 (64 → 256), sous-échantillonnage par stride 2], [Linear 2304 → 512, Dropout 0,5, Linear 512 → 100], [1 788 068],
    [], [A2], [A1 avec padding « same » sur la 1#super[re] convolution], [Linear 4096 → 512], [2 705 572],
    [], [A3], [A1 élargi (64 → 512 filtres)], [Linear 4608 → 512], [4 111 844],
    [B. Petit VGG], [B1], [3 blocs de 2 convolutions (32, 64, 128) + MaxPool], [Linear 2048 → 120, BatchNorm, Dropout 0,5], [546 124],
    [], [B2], [3 blocs (64, 128, 256) + MaxPool], [Linear 4096 → 120], [1 651 180],
    [], [B3], [B1 avec une tête plus large], [Linear 2048 → 240], [804 244],
    [C. VGG 4 blocs], [C], [4 blocs de 2 convolutions (64, 128, 256, 512), 3 MaxPool], [Global average pooling, Dropout 0,2, Linear 512 → 100], [4 740 516],
    [D. ResNet-50], [D], [ResNet-50 pré-entraîné, couches 1 à 3 gelées], [Linear 2048 → 100], [15 169 636#super[\*]],
  )),
  caption: [Architectures testées. #super[\*]Paramètres entraînables seulement (layer4 et fc).],
)

L'architecture C remplace la grande couche dense par un _global average pooling_. La tête passe ainsi de plus d'un million de paramètres à 51 300, ce qui limite le surapprentissage alors que le réseau est plus profond.

= Protocole d'entraînement

Tous les essais utilisent des mini-batchs de 32 images et l'entropie croisée comme fonction de perte. Le reste du protocole a évolué en trois temps, plus la phase ResNet-50.

#figure(
  text(size: 9pt, table(
    columns: (auto, 1fr, 1.1fr, 1.3fr, 1fr),
    [Période], [Optimiseur], [Learning rate], [Régularisation], [Arrêt],
    [23 déc.], [SGD sans momentum], [0,1 fixe], [Dropout 0,5], [40 puis 100 epochs],
    [24–25 déc.], [AdamW], [0,001 fixe], [Dropout, weight decay par défaut d'AdamW], [Early stopping, patience 10],
    [25–26 déc.], [SGD Nesterov, momentum 0,9], [OneCycleLR, pic à 0,025 (plus élevé lors des premiers essais)], [Weight decay 5e-4, label smoothing 0,1, TrivialAugment, RandomErasing], [Early stopping sur les 2 premiers essais, puis 100 ou 200 epochs],
    [26 déc. (ResNet-50)], [SGD Nesterov, momentum 0,9], [OneCycleLR, pic à 1e-3 (layer4) et 1e-2 (fc)], [Weight decay 1e-4, label smoothing 0,1], [4 puis 15 epochs],
  )),
  caption: [Évolution du protocole d'entraînement.],
)

À chaque epoch, le code calcule sept métriques sur l'entraînement et la validation : perte, accuracy, accuracy équilibrée, F1-score macro, kappa de Cohen, top-2 et top-3 accuracy. Chaque métrique est tracée dans un graphique HTML.

Les entraînements tournent sur une RTX 3060 Laptop, avec PyTorch 2.14.1 compilé pour CUDA 13.0. Une epoch prend environ 26 s pour les familles A et B et 45 s pour le VGG à 4 blocs.

= Résultats par architecture

Les CNN entraînés depuis zéro progressent de 54,6 % à 62,0 % en trois jours. Le ResNet-50 pré-entraîné atteint 81,4 % en deux phases d'entraînement.

#figure(
  image("figures/validation_par_essai.svg", width: 100%),
  caption: [Meilleure accuracy de validation de chaque entraînement, dans l'ordre chronologique. D1 : première phase du ResNet-50 ; D2 : affinage de layer4 et fc.],
) <fig-essais>

Les deux effondrements de la @fig-essais correspondent à B2, qui n'a jamais appris, et aux deux premiers essais de C, freinés par un learning rate trop élevé. Toutes les valeurs sont des scores de validation : aucun score de test n'a été enregistré.

#figure(
  image("figures/courbes_validation.svg", width: 100%),
  caption: [Accuracy de validation par epoch pour quatre essais représentatifs. La valeur entre parenthèses est celle de la dernière epoch.],
) <fig-courbes>

La @fig-courbes montre la dynamique de chaque approche. Les CNN maison montent vite pendant 20 epochs puis gagnent lentement quelques points. Le ResNet-50 affiné part déjà au-dessus de 70 % et dépasse 80 % en 15 epochs.

#figure(
  text(size: 8.5pt, table(
    columns: (auto, auto, 1.5fr, auto, auto, 1.4fr),
    align: (left, left, left, right, right, left),
    [Date], [Essai], [Optimiseur et learning rate], [Epochs], [Durée], [Remarque],
    [26/12 18h56], [D2], [SGD Nesterov, OneCycle 1e-3 (layer4) et 1e-2 (fc)], [15], [≈ 50 min], [Affinage de layer4 et fc, images 224 × 224],
    [26/12 18h11], [D1], [Configuration non consignée], [4], [11 min], [Modèle sauvegardé, point de départ de D2],
    [26/12 12h31], [C], [SGD Nesterov, OneCycle 0,025], [100], [75 min], [Meilleur CNN maison],
    [26/12 09h29], [C], [SGD Nesterov, OneCycle], [200], [148 min], [Doubler les epochs n'apporte rien],
    [25/12 22h57], [C], [SGD Nesterov, OneCycle], [100], [74 min], [Premier essai de C sans early stopping],
    [25/12 21h12], [C], [Learning rate trop élevé], [18#super[†]], [14 min], [Stagnation],
    [25/12 20h55], [C], [Learning rate trop élevé], [19#super[†]], [14 min], [Stagnation],
    [25/12 09h56], [B3], [AdamW 0,001], [35#super[†]], [15 min], [Arrêt en pleine progression],
    [25/12 09h44], [B2], [AdamW 0,001], [12], [≈ 6 min], [N'apprend pas (perte = ln 100)],
    [24/12 23h36], [B1], [AdamW 0,001], [35#super[†]], [16 min], [Arrêt en pleine progression],
    [24/12 19h36], [A3], [AdamW 0,001], [100], [44 min], [Perte de validation instable],
    [24/12 18h25], [A2], [AdamW 0,001], [100], [43 min], [Meilleure variante de A],
    [24/12 16h56], [A1], [AdamW 0,001], [100], [44 min], [Résultat proche de SGD],
    [23/12 21h52], [A1], [SGD 0,1 sans momentum], [100], [43 min], [Surapprentissage après l'epoch 76],
    [23/12 21h01], [A1], [SGD 0,1 sans momentum], [40], [18 min], [Pas de surapprentissage, progression lente],
  )),
  caption: [Journal des entraînements, du plus récent au plus ancien. #super[†]Arrêt par early stopping.],
)

Un essai de A2 lancé le 24/12 à 16h53 s'est interrompu sans produire de courbes.

= Influence des paramètres

Le transfert d'apprentissage est de loin le levier le plus fort : +19,4 points par rapport au meilleur CNN entraîné depuis zéro. Parmi les autres réglages, le learning rate et la conservation des bords (padding) ont pesé le plus.

#figure(
  text(size: 9pt, table(
    columns: (1fr, 1.3fr, 1.1fr, 1.5fr),
    [Paramètre], [Comparaison], [Meilleure validation], [Effet observé sur les courbes],
    [Transfert d'apprentissage], [C depuis zéro → ResNet-50 pré-entraîné et affiné], [62,0 % → 81,4 % (+19,4 pts)], [73,4 % dès 4 epochs, avant même l'affinage],
    [Learning rate], [C, pic trop élevé → pic à 0,025], [35,0 % → 62,0 % (+27 pts)], [Trop élevé, l'apprentissage stagne et l'early stopping coupe vers 18 epochs],
    [Padding « same »], [A1 → A2 (AdamW)], [57,7 % → 60,7 % (+3,0 pts)], [Écart entraînement–validation inchangé (environ 4,5 pts)],
    [Nombre d'epochs], [A1 SGD, 40 → 100 epochs], [54,6 % → 57,6 % (+3,0 pts)], [Pic à l'epoch 76, puis surapprentissage],
    [Largeur de la tête dense], [B1 (120 neurones) → B3 (240)], [55,6 % → 57,8 % (+2,2 pts)], [Les deux essais sont coupés à 35 epochs en pleine progression],
    [Nombre de filtres], [A1 → A3 (64 → 512 filtres, AdamW)], [57,7 % → 58,7 % (+1,0 pt)], [Perte de validation très instable],
    [Optimiseur], [A1, SGD 0,1 → AdamW 0,001], [57,6 % → 57,7 % (+0,1 pt)], [Courbes semblables, pic 6 epochs plus tard],
    [Nombre de filtres (petit VGG)], [B1 → B2 (filtres doublés)], [55,6 % → 0,9 %], [Le réseau n'apprend pas, perte bloquée à ln(100)],
  )),
  caption: [Effet de chaque paramètre modifié, à configuration égale par ailleurs.],
)

Deux réglages se lisent surtout sur les courbes :

- *Label smoothing (0,1)* : il relève le plancher de la perte, ce qui explique une bonne part de l'écart entre environ 1,5 et 2,1. Les pertes avec et sans label smoothing ne se comparent donc pas.
- *Augmentation forte (TrivialAugment, RandomErasing)* : elle ralentit chaque epoch (45 s contre 26 s) et freine l'accuracy d'entraînement. Elle n'empêche pas un écart final de 9,9 points sur C (71,4 % en entraînement contre 61,4 % en validation), plus grand que celui de A2.

#figure(
  image("figures/surapprentissage_A1.svg", width: 100%),
  caption: [Surapprentissage de A1 (SGD 0,1, 100 epochs) : la validation culmine à l'epoch 76 puis recule, pendant que l'entraînement continue de monter.],
) <fig-surapprentissage>


= Conclusion et pistes d'amélioration

Les CNN entraînés depuis zéro plafonnent entre 58 et 62 % de validation, quelle que soit leur taille. Le ResNet-50 pré-entraîné atteint 81,4 % en moins d'une heure d'affinage. Sur CIFAR-100, avec 450 images par classe, les représentations apprises sur ImageNet valent plus que tout réglage d'architecture.

Pistes, par ordre d'impact attendu :

+ Mesurer et enregistrer les scores du ResNet-50 sur le jeu de test (10 000 images) : aucun score de test n'est encore consigné.
+ Corriger l'early stopping : remettre le compteur à zéro à chaque amélioration et restaurer les meilleurs poids.
+ Dégeler `layer3` du ResNet-50 avec un learning rate plus faible, sur plus de 15 epochs : l'accuracy montait encore à la dernière epoch.
+ Relancer B1 et B3 avec l'early stopping corrigé, pour savoir où ils plafonnent vraiment.
+ Écrire dans `Results.txt` la configuration complète de chaque essai (optimiseur, learning rate, augmentation), pour que les résultats se relient sans l'historique git.
