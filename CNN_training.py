'''
vgg19 Entrée : 3×224×224, dim=512
Lorsque vous saisissez 3 × 299 × 299 avec dim=2048 et aux_logits activé dans Inception v3, une erreur se produit.
Entrée ResNet-152 : 3×224×224, Mantle 048
'''
import torch
from torch.autograd import Variable
import torchvision
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import torch.nn as nn
import torchvision.models as models
import matplotlib.pyplot as plt
import torch

import argparse
from torch.utils.tensorboard import SummaryWriter

class feature_net(nn.Module):
    def __init__(self, model, dim, n_classes):
        super(feature_net, self).__init__()

        if model == 'vgg':
            vgg = models.vgg19(pretrained=True)
            self.feature = nn.Sequential(*list(vgg.children())[:-1])
            self.feature.add_module('global average', nn.AvgPool2d(7))
        elif model == 'inceptionv3':
            inception = models.inception_v3(pretrained=True,aux_logits=False)
            self.feature = nn.Sequential(*list(inception.children())[:-1])
            # self.feature._modules.pop('13')
            # self.feature.add_module('global average', nn.AvgPool2d(35))
        elif model == 'resnet152':
            resnet = models.resnet152(pretrained=True)
            self.feature = nn.Sequential(*list(resnet.children())[:-1])
        elif model=='Alexnet':
            alexnet=models.alexnet(pretrained=True)
            self.feature=nn.Sequential(*list(alexnet.children())[:-1])

        self.classifier = nn.Sequential(
            nn.Linear(dim, 4096),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(4096, n_classes)
        )

    def forward(self, x):
        x = self.feature(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Paramètres
parser = argparse.ArgumentParser(description='cifar10')
parser.add_argument('--pre_epoch', default=0, help='begin epoch')
parser.add_argument('--total_epoch', default=3, help='time for ergodic')
parser.add_argument('--model', default='Alexnet', help='model for training')
parser.add_argument('--outf', default='./model/', help='folder to output images and model checkpoints')  # Chemin d'enregistrement du résultat de sortie
parser.add_argument('--pre_model', default=False, help='use pre-model')  # Parcours modèle pendant l'entraînement de récupération
args = parser.parse_args()

# Définir l'utilisation du modèle
model = args.model

# Utilisation du GPU
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

# Importation d'images
path = r'D:\pycharm project\VAE_PDE\dogs_vs_cats/'
transform = transforms.Compose([transforms.Resize(224),
                                transforms.CenterCrop(224),
                                transforms.ToTensor(),
                                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
data_image = {x: datasets.ImageFolder(root=os.path.join(path, x),
                                      transform=transform)
              for x in ["train", "val"]}
data_loader_image = {x: torch.utils.data.DataLoader(dataset=data_image[x],
                                                    batch_size=16,
                                                    shuffle=True)
                     for x in ["train", "val"]}

classes = data_image["train"].classes  # Classer par nom de dossier

classes_index = data_image["train"].class_to_idx  # La paire clé-valeur correspondant au nom de classe du dossier
print(classes)
print(classes_index)

# Imprimer les ensembles d'entraînement et de validation
print("train data set:", len(data_image["train"]))
print("val data set:", len(data_image["val"]))

image_train, label_train = next(iter(data_loader_image["train"]))
mean = [0.5, 0.5, 0.5]
std = [0.5, 0.5, 0.5]
img = torchvision.utils.make_grid(image_train)  # Combiner des images batch_size en une seule image
# print(img.shape)#[3, 228, 906]
img = img.numpy().transpose((1, 2, 0))  # À l'origine (0,1,2), ce qui équivaut à déplacer la première dimension vers la troisième position tout en faisant avancer les deux autres dimensions.
# print(img.shape)
img = img * std + mean  # (228, 906, 3) La plage est passée de (-1, 1) à (0, 1).

print([classes[i] for i in label_train])  # Imprimer l'étiquette correspondante label_train pour l'image image_train, c'est-à-dire la classification de l'image.
plt.imshow(img)  # mshow peut afficher des images dont les données sont normalisées dans une plage comprise entre 0 et 1.
plt.show()

# Créer un réseau
use_model = feature_net(model, dim=256*6*6, n_classes=2)
print(use_model)
for parma in use_model.feature.parameters():
    parma.requires_grad = False

for index, parma in enumerate(use_model.classifier.parameters()):
    if index == 6:
        parma.requires_grad = True

if use_cuda:
    use_model = use_model.to(device)

loss = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(use_model.classifier.parameters())


# Utilisation de modèles pré-entraînés
if args.pre_model:
    print("Resume from checkpoint...")
    assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found'
    state = torch.load('./checkpoint/ckpt.t7')
    use_model.load_state_dict(state['state_dict'])
    best_test_acc = state['acc']
    pre_epoch = state['epoch']
else:
    # Définition de la précision optimale du test
    best_test_acc = 0
    pre_epoch = args.pre_epoch

if __name__ == '__main__':
    total_epoch = args.total_epoch
    writer = SummaryWriter(log_dir='./log')
    print("Start Training, {}...".format(model))
    with open("acc.txt", "w") as acc_f:
        with open("log.txt", "w") as log_f:
            start_time = time.time()

            for epoch in range(pre_epoch, total_epoch):

                print("epoch{}/{}".format(epoch, total_epoch))
                print("-" * 10)
                # Début de la formation
                use_model.train()
                # Initialisation
                sum_loss = 0.0
                accuracy = 0.0
                total = 0

                for i, data in enumerate(data_loader_image["train"]):
                    image, label = data
                    if use_cuda:
                        image, label = Variable(image.to(device)), Variable(label.to(device))
                    else:
                        image, label = Variable(image), Variable(label)

                    optimizer.zero_grad()

                    label_prediction = use_model(image)

                    _, prediction = torch.max(label_prediction.data, 1)
                    total += label.size(0)
                    current_loss = loss(label_prediction, label)

                    current_loss.backward()
                    optimizer.step()

                    sum_loss += current_loss.item()
                    accuracy += torch.sum(prediction == label.data)

                    if total % 50 == 0:
                        print("total {}, train loss:{:.4f}, train accuracy:{:.4f}".format(
                            total, sum_loss / total, 100 * accuracy / total))
                        # Écrire dans le journal
                        log_f.write("total {}, train loss:{:.4f}, train accuracy:{:.4f}".format(
                            total, sum_loss / total, 100 * accuracy / total))
                        log_f.write('\n')
                        log_f.flush()

                # Écrire à TensorBoard
                writer.add_scalar('loss/train', sum_loss / (i + 1), epoch)
                writer.add_scalar('accuracy/train', 100. * accuracy / total, epoch)
                # Précision à chaque époque
                print("Waiting for test...")
                # Désactivez le calcul du gradient dans le contexte. Dans ce mode, requires_grad est défini sur False pour le résultat du calcul de chaque étape, même si l'entrée est configurée avec requires_grad=True.
                with torch.no_grad():
                    accuracy = 0
                    total = 0
                    for data in data_loader_image["val"]:
                        use_model.eval()

                        image, label = data
                        if use_cuda:
                            image, label = Variable(image.to(device)), Variable(label.to(device))
                        else:
                            image, label = Variable(image), Variable(label)

                        label_prediction = use_model(image)

                        _, prediction = torch.max(label_prediction.data, 1)
                        total += label.size(0)
                        accuracy += torch.sum(prediction == label.data)

                    # Taux de précision du test de sortie
                    print('La précision du test est : %.3f%%' % (torch.true_divide(100 * accuracy,total)))
                    acc = torch.true_divide(100. * accuracy,total)

                    # Écrire à TensorBoard
                    writer.add_scalar('accuracy/test', acc, epoch)

                    # Écrire les résultats du test dans un fichier
                    print('Saving model...')
                    torch.save(use_model.state_dict(), 'CNN_model_save/Alexnet_%d.pth' % (epoch + 1))
                    acc_f.write("epoch = %03d, accuracy = %.3f%%" % (epoch + 1, acc))
                    acc_f.write('\n')
                    acc_f.flush()

                    # Enregistrer le taux de précision le plus élevé au test
                    if acc > best_test_acc:
                        print('Saving Best Model...')
                        # État du stockage
                        state = {
                            'state_dict': use_model.state_dict(),
                            'acc': acc,
                            'epoch': epoch + 1,
                        }
                        # S'il n'existe pas, créez le dossier checkpoint.
                        if not os.path.isdir('checkpoint'):
                            os.mkdir('checkpoint')
                        # best_acc_f = open("best_acc.txt","w")
                        # best_acc_f.write("epoch = %03d, accuracy = %.3f%%" % (epoch + 1, acc))
                        # best_acc_f.close()
                        torch.save(state, './checkpoint/ckpt.t7')
                        best_test_acc = acc
                        # Écrire à TensorBoard
                        writer.add_scalar('best_accuracy/test', best_test_acc, epoch)

            end_time = time.time() - start_time
            print("training time is:{:.0f}m {:.0f}s".format(end_time // 60, end_time % 60))
            writer.close()
