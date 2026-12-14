"""
Enregistrer un visage autorise
==============================
  python enregistrer.py Assar          (camera 0)
  python enregistrer.py Assar 1        (camera d'index 1)

Mets-toi face a la camera, bien eclaire, a environ 50 cm.
Suis les consignes a l'ecran : face, gauche, droite, haut, bas.
Resultat : visages/Assar.npy (20 empreintes, pas de photo).
La camera ne doit pas etre utilisee par un autre programme.
"""
import os
import re
import sys
import time

import cv2
import numpy as np

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
NB_EMPREINTES = 20
INTERVALLE = 0.4          # secondes entre deux empreintes
TAILLE_MIN = 90           # largeur minimale du visage en pixels
CONSIGNES = ["Regarde la camera EN FACE",
             "Tourne LEGEREMENT la tete a GAUCHE",
             "Tourne LEGEREMENT la tete a DROITE",
             "Leve un peu le menton",
             "Baisse un peu le menton"]


def main():
    if len(sys.argv) < 2:
        print("Usage : python enregistrer.py PRENOM [index_camera]")
        sys.exit(1)
    nom = sys.argv[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", nom):
        print("Prenom invalide : lettres, chiffres, _ ou - seulement (pas d'espace ni d'accent)")
        sys.exit(1)
    cam_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    for f in (YUNET, SFACE):
        if not os.path.isfile(f):
            print(f"Fichier manquant : {f} (lance d'abord bash installer.sh)")
            sys.exit(1)

    detecteur = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.9, 0.3, 5000)
    reco = cv2.FaceRecognizerSF.create(SFACE, "")

    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Camera introuvable : ls /dev/video*  ou essaie : python enregistrer.py",
              nom, "1")
        sys.exit(1)

    affichage = True
    empreintes = []
    t_dernier = 0.0
    t_debut = time.time() + 3          # 3 s pour se placer
    print(f"Enregistrement de {nom} : place-toi devant la camera... (q pour annuler)")

    try:
        while len(empreintes) < NB_EMPREINTES:
            ok, frame = cap.read()
            if not ok:
                print("Lecture camera impossible")
                break
            h, w = frame.shape[:2]
            detecteur.setInputSize((w, h))
            _, faces = detecteur.detect(frame)
            now = time.time()
            etape = min(len(empreintes) * len(CONSIGNES) // NB_EMPREINTES,
                        len(CONSIGNES) - 1)
            texte = CONSIGNES[etape]
            couleur = (0, 200, 255)

            if now < t_debut:
                texte = f"Prepare-toi... {int(t_debut - now) + 1}"
            elif faces is None:
                texte = "Aucun visage detecte"
                couleur = (0, 0, 255)
            elif len(faces) > 1:
                texte = "Une seule personne devant la camera !"
                couleur = (0, 0, 255)
            else:
                face = faces[0]
                x, y, fw, fh = map(int, face[:4])
                if fw < TAILLE_MIN:
                    texte = "Rapproche-toi de la camera"
                    couleur = (0, 0, 255)
                elif now - t_dernier >= INTERVALLE:
                    feat = reco.feature(reco.alignCrop(frame, face))
                    empreintes.append(feat.reshape(-1).astype(np.float32))
                    t_dernier = now
                    couleur = (0, 255, 0)
                    if not affichage:
                        print(f"  {len(empreintes)}/{NB_EMPREINTES}  ({CONSIGNES[etape]})")
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), couleur, 2)

            if affichage:
                cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
                cv2.putText(frame, texte, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, couleur, 2)
                cv2.putText(frame, f"{nom} : {len(empreintes)}/{NB_EMPREINTES}",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1)
                try:
                    cv2.imshow("Enregistrement du visage (q = annuler)", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("Annule.")
                        return
                except cv2.error:
                    affichage = False
                    print("Pas d'ecran disponible : suis les consignes ci-dessous")
                    print("  ->", CONSIGNES[0])
    finally:
        cap.release()
        if affichage:
            cv2.destroyAllWindows()

    if len(empreintes) < NB_EMPREINTES // 2:
        print("Pas assez d'images, recommence.")
        sys.exit(1)

    os.makedirs("visages", exist_ok=True)
    chemin = os.path.join("visages", f"{nom}.npy")
    if os.path.isfile(chemin):
        print(f"(l'ancien {chemin} est remplace)")
    np.save(chemin, np.vstack(empreintes))
    print(f"OK : {chemin} enregistre ({len(empreintes)} empreintes).")

    # Verification : ressemblance avec les personnes deja enregistrees
    for f in sorted(os.listdir("visages")):
        if not f.endswith(".npy") or f == f"{nom}.npy":
            continue
        autre = np.load(os.path.join("visages", f)).astype(np.float32)
        score = max(reco.match(e.reshape(1, -1), a.reshape(1, -1),
                               cv2.FaceRecognizerSF_FR_COSINE)
                    for e in empreintes for a in autre)
        etat = "ATTENTION, trop proche !" if score > 0.5 else "ok, bien differents"
        print(f"  ressemblance avec {f[:-4]} : {score:.2f}  ({etat})")


if __name__ == "__main__":
    main()
