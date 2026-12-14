"""
GARDIEN INTELLIGENT - programme principal
=========================================
Capteurs + YOLOv8n (personne) + YuNet/SFace (visage) + Telegram + SQLite

- Sur le Raspberry Pi : utilise les vrais GPIO.
- Sur PC (Windows/Linux sans Pi) : mode SIMULATION, capteurs controles au clavier.
  Force la simulation sur le Pi avec :  python main.py --sim

Fichiers necessaires dans le meme dossier :
  - face_detection_yunet_2023mar.onnx
  - face_recognition_sface_2021dec.onnx
  - visages/*.npy                (crees par enregistrer.py)
  - yolov8n.pt                   (telecharge automatiquement)
    ou yolov8n_ncnn_model/       (sur le Pi, export NCNN)

Touches (fenetre video) :
  a = armer      d = desarmer      q = quitter
  Simulation seulement :
  o = ouvrir/fermer la porte   i = obstacle IR on/off
  w = distance +30 cm          s = distance -30 cm
"""
import cv2
import glob
import os
import queue
import sqlite3
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
from ultralytics import YOLO

# =====================================================================
# CONFIGURATION
# =====================================================================
PINS = dict(LED_VERT=17, LED_ORANGE=27, LED_ROUGE=22,
            PORTE=5, IR=6, TRIG=23, ECHO=24, SERVO=18, BUZZER=25)

HC_SR04_ACTIF = False      # True  : le HC-SR04 declenche aussi l'analyse
                           # False : seul le capteur IR declenche l'analyse

ANGLE_VERROUILLE = 0      # position du servo : verrou ferme
ANGLE_DEVERROUILLE = 90    # position du servo : verrou ouvert

DIST_APPROCHE_CM = 150     # en dessous : une approche declenche l'analyse
DUREE_ANALYSE = 10         # secondes d'analyse apres une approche
DUREE_ACCES = 15           # secondes de deverrouillage pour un visage connu
DUREE_ALARME = 30          # secondes de sirene avant retour en mode arme

YOLO_CONF = 0.5
YOLO_IMGSZ = 320
SEUIL_VISAGE = 0.55        # plus haut = plus strict
TOP_K = 3                  # moyenne des K meilleures empreintes
CONFIRMATION = 5           # images consecutives pour valider un nom
CAM_INDEX = 0

# Telegram (laisse vide pour desactiver). Cree un bot avec @BotFather.
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

DOSSIER_CAPTURES = "captures"
BASE_DONNEES = "gardien.db"


def est_raspberry():
    try:
        with open("/proc/device-tree/model") as f:
            return "Raspberry" in f.read()
    except Exception:
        return False


SIMULATION = ("--sim" in sys.argv) or not est_raspberry()


# =====================================================================
# MATERIEL REEL (Raspberry Pi)
# =====================================================================
class MaterielReel:
    def __init__(self):
        from gpiozero import (LED, Button, DigitalInputDevice,
                              DistanceSensor, AngularServo, Buzzer)
        self.vert = LED(PINS["LED_VERT"])
        self.orange = LED(PINS["LED_ORANGE"])
        self.rouge = LED(PINS["LED_ROUGE"])
        self.porte = Button(PINS["PORTE"], pull_up=True)
        self.ir = DigitalInputDevice(PINS["IR"], pull_up=True)
        self.dist = None
        if HC_SR04_ACTIF:
            self.dist = DistanceSensor(echo=PINS["ECHO"], trigger=PINS["TRIG"],
                                       max_distance=3)
        else:
            print("[CAPTEURS] HC-SR04 desactive : seul l'IR declenche l'analyse")
        self.servo = AngularServo(PINS["SERVO"], min_angle=-90, max_angle=90,
                                  min_pulse_width=0.0005,
                                  max_pulse_width=0.0025)
        self.buzzer = Buzzer(PINS["BUZZER"])

    def leds(self, v=False, o=False, r=False):
        self.vert.value = 1 if v else 0
        self.orange.value = 1 if o else 0
        self.rouge.value = 1 if r else 0

    def porte_ouverte(self):
        return not self.porte.is_pressed

    def obstacle_proche(self):
        return self.ir.value == 0          # MH-B / FC-51 : 0 = obstacle

    def distance_cm(self):
        if self.dist is None:
            return 300.0               # "personne" : seul l'IR compte
        return self.dist.distance * 100

    def _servo(self, angle):
        self.servo.angle = angle
        time.sleep(0.5)
        self.servo.detach()                # evite les tremblements

    def verrouiller(self):
        self._servo(ANGLE_VERROUILLE)

    def deverrouiller(self):
        self._servo(ANGLE_DEVERROUILLE)

    def bip(self, n=1, duree=0.15):
        self.buzzer.beep(on_time=duree, off_time=0.15, n=n, background=True)

    def alarme_on(self):
        self.buzzer.beep(on_time=0.1, off_time=0.1, background=True)

    def alarme_off(self):
        self.buzzer.off()

    def touche(self, k):
        pass

    def resume_leds(self):
        return ""

    def nettoyer(self):
        self.leds()
        self.buzzer.off()


# =====================================================================
# MATERIEL SIMULE (PC)
# =====================================================================
class MaterielSimule:
    def __init__(self):
        self._porte = False
        self._ir = False
        self._dist = 300.0
        self._leds = (False, False, False)
        print("[SIMULATION] o=porte  i=IR  w/s=distance  a=armer  d=desarmer")

    def leds(self, v=False, o=False, r=False):
        self._leds = (v, o, r)

    def porte_ouverte(self):
        return self._porte

    def obstacle_proche(self):
        return self._ir

    def distance_cm(self):
        return self._dist

    def verrouiller(self):
        print("[SERVO] verrouille")

    def deverrouiller(self):
        print("[SERVO] deverrouille")

    def bip(self, n=1, duree=0.15):
        print(f"[BUZZER] {n} bip(s)")

    def alarme_on(self):
        print("[BUZZER] ALARME ON")

    def alarme_off(self):
        print("[BUZZER] alarme off")

    def touche(self, k):
        if k == ord('o'):
            self._porte = not self._porte
        elif k == ord('i'):
            self._ir = not self._ir
        elif k == ord('w'):
            self._dist = min(300.0, self._dist + 30)
        elif k == ord('s'):
            self._dist = max(5.0, self._dist - 30)

    def resume_leds(self):
        v, o, r = self._leds
        return f"LED V:{int(v)} O:{int(o)} R:{int(r)}"

    def nettoyer(self):
        pass


# =====================================================================
# TELEGRAM (optionnel)
# =====================================================================
class Telegram:
    def __init__(self, token, chat_id):
        self.actif = False
        if not (token and chat_id):
            print("[TELEGRAM] desactive (pas de token)")
            return
        try:
            import requests
            self.requests = requests
        except ImportError:
            print("[TELEGRAM] desactive : pip install requests")
            return
        self.url = f"https://api.telegram.org/bot{token}"
        self.chat_id = chat_id
        self.actif = True
        print("[TELEGRAM] actif")

    def _en_thread(self, fonction):
        threading.Thread(target=fonction, daemon=True).start()

    def envoyer(self, texte):
        if not self.actif:
            return

        def f():
            try:
                self.requests.post(f"{self.url}/sendMessage",
                                   data={"chat_id": self.chat_id, "text": texte},
                                   timeout=15)
            except Exception as e:
                print("[TELEGRAM] erreur :", e)
        self._en_thread(f)

    def envoyer_photo(self, chemin, legende):
        if not self.actif:
            return

        def f():
            try:
                with open(chemin, "rb") as photo:
                    self.requests.post(f"{self.url}/sendPhoto",
                                       data={"chat_id": self.chat_id,
                                             "caption": legende},
                                       files={"photo": photo}, timeout=30)
            except Exception as e:
                print("[TELEGRAM] erreur :", e)
        self._en_thread(f)

    def ecouter(self, file_commandes):
        """Lit /arm /disarm /status envoyes par le proprietaire."""
        if not self.actif:
            return

        def boucle():
            offset = None
            while True:
                try:
                    r = self.requests.get(f"{self.url}/getUpdates",
                                          params={"timeout": 20, "offset": offset},
                                          timeout=30).json()
                    for u in r.get("result", []):
                        offset = u["update_id"] + 1
                        m = u.get("message", {})
                        if str(m.get("chat", {}).get("id")) != str(self.chat_id):
                            continue
                        t = m.get("text", "").strip().lower()
                        if t in ("/arm", "/disarm", "/status"):
                            file_commandes.put(t[1:])
                except Exception:
                    time.sleep(5)
        threading.Thread(target=boucle, daemon=True).start()


# =====================================================================
# SYSTEME PRINCIPAL
# =====================================================================
class Gardien:
    def __init__(self, materiel=None):
        os.makedirs(DOSSIER_CAPTURES, exist_ok=True)
        # materiel=None : choix automatique (Pi reel ou simulation clavier)
        # materiel=...  : materiel fourni par l'appelant
        self.hw = materiel or (MaterielSimule() if SIMULATION else MaterielReel())

        # Base de donnees (journal)
        self.db = sqlite3.connect(BASE_DONNEES)
        self.db.execute("""CREATE TABLE IF NOT EXISTS evenements(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT, type TEXT, detail TEXT, distance REAL, photo TEXT)""")
        self.db.commit()

        # Telegram
        self.cmd = queue.Queue()
        self.tg = Telegram(TELEGRAM_TOKEN, TELEGRAM_CHAT_ID)
        self.tg.ecouter(self.cmd)

        # IA : YOLO (personne)
        self.yolo = None
        if not SIMULATION and os.path.isdir("yolov8n_ncnn_model"):
            try:
                print("[IA] YOLO : yolov8n_ncnn_model")
                self.yolo = YOLO("yolov8n_ncnn_model", task="detect")
            except Exception as e:
                print("[IA] NCNN indisponible (", e, ") -> repli sur yolov8n.pt")
        if self.yolo is None:
            print("[IA] YOLO : yolov8n.pt")
            self.yolo = YOLO("yolov8n.pt")

        # IA : visages (YuNet + SFace)
        self.detecteur_visage = cv2.FaceDetectorYN.create(
            "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.85, 0.3, 5000)
        self.reco = cv2.FaceRecognizerSF.create(
            "face_recognition_sface_2021dec.onnx", "")
        self.base = {}
        for f in glob.glob("visages/*.npy"):
            nom = os.path.splitext(os.path.basename(f))[0]
            self.base[nom] = np.load(f).astype(np.float32)
        print("[IA] personnes connues :", list(self.base.keys()))
        if not self.base:
            print("[IA] ATTENTION : aucun visage enregistre (lance enregistrer.py)")

        # Etat
        self.etat = "DESARME"
        self.t_etat = time.time()
        self.hist = deque(maxlen=CONFIRMATION)
        self.frames_personne = 0
        self.message = ""

    # ------------------------------------------------------------ journal
    def journal(self, type_, detail="", photo=""):
        self.db.execute(
            "INSERT INTO evenements(date,type,detail,distance,photo) VALUES(?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), type_, detail,
             round(self.hw.distance_cm(), 1), photo))
        self.db.commit()
        print(f"[{type_}] {detail}")

    def photo(self, frame, raison):
        nom = datetime.now().strftime(f"{DOSSIER_CAPTURES}/%Y%m%d_%H%M%S.jpg")
        cv2.imwrite(nom, frame)
        return nom

    # ------------------------------------------------------------ etats
    def changer_etat(self, etat, silencieux=False):
        self.etat = etat
        self.t_etat = time.time()
        hw = self.hw
        if etat == "DESARME":
            hw.alarme_off()
            hw.leds()
            hw.deverrouiller()
            if not silencieux:
                hw.bip(2)
        elif etat == "ARME":
            hw.alarme_off()
            hw.leds(v=True)
            if not silencieux:
                hw.verrouiller()
                hw.bip(1)
        elif etat == "ANALYSE":
            hw.leds(o=True)
            self.hist.clear()
            self.frames_personne = 0
            hw.bip(3, 0.3)
        elif etat == "ALARME":
            hw.leds(r=True)
            hw.alarme_on()
        elif etat == "ACCES":
            hw.alarme_off()
            hw.leds(v=True)
            hw.deverrouiller()
            hw.bip(2)

    def armer(self):
        if self.hw.porte_ouverte():
            self.message = "Porte ouverte : fermez-la avant d'armer"
            self.tg.envoyer("Impossible d'armer : porte ouverte.")
            print("[SYSTEME]", self.message)
            return
        self.message = ""
        self.changer_etat("ARME")
        self.journal("ARME", "Systeme arme")
        self.tg.envoyer("Systeme ARME")

    def desarmer(self):
        self.message = ""
        self.changer_etat("DESARME")
        self.journal("DESARME", "Systeme desarme")
        self.tg.envoyer("Systeme DESARME")

    def alarme(self, raison, frame):
        chemin = self.photo(frame, raison)
        self.journal("ALARME", raison, chemin)
        self.tg.envoyer_photo(chemin, f"ALARME : {raison}")
        self.changer_etat("ALARME")

    def acces(self, nom, score, frame):
        chemin = self.photo(frame, "acces")
        self.journal("ACCES", f"{nom} reconnu (score {score:.2f})", chemin)
        self.tg.envoyer_photo(chemin, f"Acces accorde : {nom}")
        self.changer_etat("ACCES")

    # ------------------------------------------------------------ IA
    def detecter_personne(self, frame):
        res = self.yolo(frame, classes=[0], conf=YOLO_CONF,
                        imgsz=YOLO_IMGSZ, verbose=False)
        boxes = res[0].boxes
        for b in boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(frame, f"Personne {float(b.conf[0]):.0%}",
                        (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 120, 0), 2)
        return len(boxes) > 0

    def identifier(self, feat):
        meilleur_nom, meilleur_score = "Inconnu", 0.0
        for personne, empreintes in self.base.items():
            scores = sorted(
                (self.reco.match(feat, e.reshape(1, -1),
                                 cv2.FaceRecognizerSF_FR_COSINE)
                 for e in empreintes), reverse=True)
            score = float(np.mean(scores[:TOP_K]))
            if score > meilleur_score:
                meilleur_nom, meilleur_score = personne, score
        if meilleur_score < SEUIL_VISAGE:
            return "Inconnu", meilleur_score
        return meilleur_nom, meilleur_score

    def reconnaitre_visage(self, frame):
        """Retourne (nom, score) ou (None, 0) si aucun visage visible."""
        h, w = frame.shape[:2]
        self.detecteur_visage.setInputSize((w, h))
        _, faces = self.detecteur_visage.detect(frame)
        if faces is None:
            return None, 0.0
        face = max(faces, key=lambda f: f[2] * f[3])
        feat = self.reco.feature(self.reco.alignCrop(frame, face))
        nom, score = self.identifier(feat)
        x, y, fw, fh = map(int, face[:4])
        couleur = (0, 0, 255) if nom == "Inconnu" else (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), couleur, 2)
        cv2.putText(frame, f"{nom} ({score:.2f})", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
        return nom, score

    def analyser(self, frame):
        if not self.detecter_personne(frame):
            return
        self.frames_personne += 1
        nom, score = self.reconnaitre_visage(frame)
        if nom is None:
            return
        self.hist.append(nom)
        if len(self.hist) == CONFIRMATION and len(set(self.hist)) == 1:
            if nom == "Inconnu":
                self.alarme(f"Visage inconnu (score {score:.2f})", frame)
            else:
                self.acces(nom, score, frame)

    # ------------------------------------------------------------ commandes
    def traiter_commande(self, c):
        if c == "arm":
            self.armer()
        elif c == "disarm":
            self.desarmer()
        elif c == "status":
            self.tg.envoyer(
                f"Etat : {self.etat}\n"
                f"Porte : {'OUVERTE' if self.hw.porte_ouverte() else 'fermee'}\n"
                f"Distance : {self.hw.distance_cm():.0f} cm")

    # ------------------------------------------------------------ logique
    def mise_a_jour(self, frame):
        hw = self.hw
        now = time.time()
        duree = now - self.t_etat
        porte = hw.porte_ouverte()

        if self.etat == "ARME":
            if porte:
                self.alarme("Porte ouverte en mode arme", frame)
            elif hw.distance_cm() < DIST_APPROCHE_CM or hw.obstacle_proche():
                self.journal("APPROCHE",
                             f"Approche detectee ({hw.distance_cm():.0f} cm, "
                             f"IR={'oui' if hw.obstacle_proche() else 'non'})")
                self.changer_etat("ANALYSE")

        elif self.etat == "ANALYSE":
            if porte:
                self.alarme("Porte ouverte pendant l'analyse", frame)
            else:
                self.analyser(frame)
                if self.etat == "ANALYSE" and duree > DUREE_ANALYSE:
                    if self.frames_personne >= 3:
                        self.alarme("Personne non identifiee (visage non vu)", frame)
                    else:
                        self.journal("INFO", "Fausse alerte : aucune personne")
                        self.changer_etat("ARME", silencieux=True)

        elif self.etat == "ALARME":
            if duree > DUREE_ALARME and not porte:
                self.journal("INFO", "Fin de l'alarme, retour en mode arme")
                self.changer_etat("ARME", silencieux=True)

        elif self.etat == "ACCES":
            # On attend que la porte soit refermee avant de reverrouiller,
            # sinon le passage en ARME declencherait aussitot l'alarme.
            if duree > DUREE_ACCES and not porte:
                self.journal("INFO", "Fin de l'acces, reverrouillage")
                self.changer_etat("ARME")

    # ------------------------------------------------------------ affichage
    def dessiner_infos(self, frame, fps):
        couleurs = {"DESARME": (160, 160, 160), "ARME": (0, 200, 0),
                    "ANALYSE": (0, 165, 255), "ALARME": (0, 0, 255),
                    "ACCES": (0, 255, 0)}
        c = couleurs.get(self.etat, (255, 255, 255))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 62), (0, 0, 0), -1)
        cv2.putText(frame, f"ETAT : {self.etat}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        info = (f"Porte:{'OUVERTE' if self.hw.porte_ouverte() else 'ok'}  "
                f"IR:{'OBST' if self.hw.obstacle_proche() else '-'}  "
                f"Dist:{self.hw.distance_cm():.0f}cm  {fps:.0f}FPS  "
                f"{self.hw.resume_leds()}")
        cv2.putText(frame, info, (10, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        if self.message:
            cv2.putText(frame, self.message, (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if SIMULATION:
            cv2.putText(frame, "SIMULATION", (frame.shape[1] - 140, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # ------------------------------------------------------------ boucle
    def run(self):
        cap = cv2.VideoCapture(CAM_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print("Camera non detectee")
            return

        self.journal("DEMARRAGE", "Systeme demarre (mode "
                     + ("simulation" if SIMULATION else "reel") + ")")
        self.tg.envoyer("Gardien demarre. Commandes : /arm /disarm /status")
        print("Pret. a = armer, d = desarmer, q = quitter")
        t_prec = time.time()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera non detectee")
                    break

                # commandes Telegram
                while not self.cmd.empty():
                    self.traiter_commande(self.cmd.get())

                self.mise_a_jour(frame)

                now = time.time()
                fps = 1 / max(now - t_prec, 1e-3)
                t_prec = now
                self.dessiner_infos(frame, fps)
                cv2.imshow("Gardien intelligent (q pour quitter)", frame)

                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'):
                    break
                elif k == ord('a'):
                    self.armer()
                elif k == ord('d'):
                    self.desarmer()
                else:
                    self.hw.touche(k)
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.hw.nettoyer()
            self.journal("ARRET", "Systeme arrete")
            self.db.close()


if __name__ == "__main__":
    Gardien().run()
