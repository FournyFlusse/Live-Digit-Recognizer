import tkinter as tk
from tkinter import messagebox
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw, ImageOps, ImageTk


# ==========================================
# 1. L'ARCHITECTURE (Doit être identique à l'entraînement)
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Couche de convolution 1 : 1 canal entrée (gris), 32 filtres, noyau 3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        # Couche de convolution 2 : 32 entrées, 64 filtres, noyau 3x3
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        # Couche de convolution 3 : 64 entrées, 128 filtres, noyau 3x3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        # Couche de sortie (Dense) : il faut calculer la taille après convolutions
        # Après 2 conv et 2 pooling, une image 28x28 devient 5x5 avec 64 canaux
        self.fc1 = nn.Linear(1600, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 classes (chiffres 0-9)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  # Conv1 -> ReLU -> Pool
        x = F.relu(F.max_pool2d(self.conv2(x), 2))  # Conv2 -> ReLU -> Pool
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# ==========================================
# APPLICATION TEMPS RÉEL
# ==========================================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("IA Temps Réel - Interface Stable")
        try:
            self.root.state('zoomed')
        except:
            self.root.geometry("1200x700")

        self.motion_counter = 0

        # --- Chargement Modèle ---
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SimpleCNN().to(self.device)
        try:
            self.model.load_state_dict(torch.load('model.pth', map_location=self.device))
            self.model.eval()
        except FileNotFoundError:
            messagebox.showerror("Erreur", "Fichier .pth introuvable")
            root.destroy()
            return

        # --- Mémoire Image ---
        self.canvas_size = 400
        self.image_memory = Image.new("L", (self.canvas_size, self.canvas_size), 255)
        self.draw_handle = ImageDraw.Draw(self.image_memory)

        # --- Interface ---
        main_container = tk.Frame(root, bg="#e0e0e0")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # === GAUCHE (Dessin) ===
        frame_left = tk.Frame(main_container, bg="white")
        frame_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        tk.Label(frame_left, text="Dessine ici", font=("Helvetica", 14), bg="white").pack(pady=10)

        self.canvas = tk.Canvas(frame_left, width=self.canvas_size, height=self.canvas_size, bg="white",
                                cursor="crosshair", highlightthickness=2)
        self.canvas.pack(expand=True)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.predict_digit())

        # === CENTRE (Résultat) ===
        frame_center = tk.Frame(main_container, bg="#f0f0f0")
        frame_center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        # [CORRECTION STABILITÉ 1]
        # On empêche ce cadre de se redimensionner tout seul
        frame_center.pack_propagate(False)

        center_content = tk.Frame(frame_center, bg="#f0f0f0")
        center_content.pack(expand=True)

        # [CORRECTION STABILITÉ 2]
        # width=2 : On force la largeur à 2 caractères.
        # Que ce soit "?" ou "8", la boîte fera toujours la même taille.
        self.label_result = tk.Label(center_content, text="?", font=("Helvetica", 90, "bold"), bg="#f0f0f0",
                                     fg="#333333", width=2)
        self.label_result.pack(pady=20)

        # width=20 : On force une largeur fixe pour le texte de confiance
        self.label_conf = tk.Label(center_content, text="...", font=("Helvetica", 14), bg="#f0f0f0", width=20)
        self.label_conf.pack(pady=(0, 30))

        btn_clear = tk.Button(center_content, text="Effacer Tout", command=self.clear_canvas, bg="#FF5722", fg="white",
                              font=("Helvetica", 16), padx=20)
        btn_clear.pack(pady=10, fill=tk.X)

        # === DROITE (Vision IA) ===
        frame_right = tk.Frame(main_container, bg="white")
        frame_right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        tk.Label(frame_right, text="Vision de l'IA", font=("Helvetica", 14), bg="white").pack(pady=10)

        # [CORRECTION STABILITÉ 3]
        # On crée un cadre conteneur de taille FIXE (280x280)
        self.frame_ia_fixed = tk.Frame(frame_right, width=280, height=280, bg="#eeeeee")
        self.frame_ia_fixed.pack(expand=True)

        # MAGIE : On interdit au cadre de changer de taille même si l'image change
        self.frame_ia_fixed.pack_propagate(False)

        self.processed_image_label = tk.Label(self.frame_ia_fixed, bg="#eeeeee")
        self.processed_image_label.pack(fill=tk.BOTH, expand=True)

    def paint(self, event):
        r = 18
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw_handle.ellipse([x1, y1, x2, y2], fill=0)

        # Compteur simple (Pas de Timer, juste pour ne pas surcharger)
        self.motion_counter += 1
        if self.motion_counter % 5 == 0:
            self.predict_digit()

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image_memory = Image.new("L", (self.canvas_size, self.canvas_size), 255)
        self.draw_handle = ImageDraw.Draw(self.image_memory)
        self.label_result.config(text="?", fg="#333333")
        self.label_conf.config(text="...")
        self.processed_image_label.config(image='', bg="#eeeeee")

    def predict_digit(self):
        # 1. Processing
        img_pil = self.image_memory
        img_processed = ImageOps.invert(img_pil)
        img_processed_small = img_processed.resize((28, 28), Image.LANCZOS)

        # 2. Mise à jour Interface (Vision IA)
        img_display = img_processed_small.resize((280, 280), Image.NEAREST)
        self.tk_image_ref = ImageTk.PhotoImage(img_display)
        self.processed_image_label.config(image=self.tk_image_ref, bg="black")

        # 3. Inférence PyTorch
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        img_tensor = transform(img_processed_small).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(img_tensor)
            probabilities = F.softmax(output, dim=1)
            pred_idx = output.argmax(dim=1).item()
            conf = probabilities[0][pred_idx].item() * 100

        # 4. Mise à jour Texte
        color = "#4CAF50" if conf > 80 else "#FF9800"
        self.label_result.config(text=str(pred_idx), fg=color)
        self.label_conf.config(text=f"Confiance : {conf:.1f}%")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()