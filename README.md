# ✍️ Live Digit Recognizer (CNN)

Une application de bureau interactive qui reconnaît les chiffres manuscrits (0-9) en temps réel pendant que vous dessinez.

## 🚀 Fonctionnalités

* **Temps Réel :** L'IA devine le chiffre instantanément.
* **Zone de Dessin Fluide :** Interface réactive basée sur Tkinter.
* **Vision "Boîte Noire" :** Un panneau dédié montre exactement ce que le réseau de neurones "voit" (l'image inversée, redimensionnée et pixelisée en 28x28).
* **Score de Confiance :** Affiche la probabilité de la prédiction avec un code couleur (Vert/Orange).

## 🛠️ Stack Technique

* **Langage :** Python 3.11+
* **Deep Learning :** PyTorch (CNN à 3 couches de convolution)
* **GUI :** Tkinter (Standard Python Library)
* **Traitement d'image :** Pillow (PIL)

## 📦 Installation & Lancement

1.  Clonez le repo :
    ```bash
    git clone [https://github.com/FournyFlusse/live-digit-recognizer.git](https://github.com/FournyFlusse/live-digit-recognizer.git)
    cd live-digit-recognizer
    ```

2.  Installez les dépendances :
    ```bash
    pip install torch torchvision pillow
    ```

3.  Lancez l'application (assurez-vous d'avoir le fichier `model.pth` à la racine ou exécuter le script `mnist_cnn.py` pour faire votre propre modèle) :
    ```bash
    python live_digit_recognizer.py
    ```

##  Architecture du Modèle
Le modèle utilisé est un **CNN (Convolutional Neural Network)** classique entraîné sur le dataset MNIST :
* Input : 28x28 Grayscale
* 3 Couches de Convolution (Conv2d + ReLU + MaxPool)
* 2 Couches Entièrement Connectées (Linear)
* Output : 10 classes (LogSoftmax)

---
*Fait avec ❤️ pour me former au Deep Learning.*
