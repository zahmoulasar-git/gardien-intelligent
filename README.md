# Gardien intelligent

Système de sécurité embarqué sur **Raspberry Pi 4** : il détecte une approche, reconnaît le visage de la personne et **déverrouille la porte** si elle est autorisée, ou **déclenche une alarme** (sirène, photo, notification) si elle est inconnue. Le tout se pilote depuis un **dashboard web** accessible depuis un téléphone.

## Fonctionnalités

- **Détection de personne** avec YOLOv8n, exporté au format NCNN pour tourner rapidement sur le Pi
- **Reconnaissance faciale** avec YuNet (détection) et SFace (empreinte du visage), via OpenCV
- **Validation sur plusieurs images** consécutives pour éviter les fausses reconnaissances
- **Capteurs** : capteur IR d'obstacle, contact magnétique de porte (HC-SR04 en option)
- **Actionneurs** : servomoteur (verrou), buzzer, LED verte / orange / rouge
- **Dashboard web** (Flask) : flux vidéo en direct, état des capteurs, armement à distance, journal des événements avec photos, interface FR / EN / AR, mode sombre, mot de passe
- **Journal** des événements dans SQLite
- **Telegram** (optionnel) : photos d'alarme et commandes `/arm`, `/disarm`, `/status`

## Fonctionnement

```
          ┌─────────── DÉSARMÉ ◄──── (dashboard / Telegram)
          │ Arm
          ▼
        ARMÉ ── porte ouverte ─────────────────────────► ALARME
          │ approche (IR)                                  ▲
          ▼                                                │
       ANALYSE ── visage inconnu / personne sans visage ───┘
          │ visage reconnu (5 images de suite)
          ▼
        ACCÈS ── 15 s + porte refermée ──► ARMÉ
```

## Matériel

| Composant | GPIO (BCM) | Pin physique |
|---|---|---|
| LED verte / orange / rouge (via 220 Ω) | 17 / 27 / 22 | 11 / 13 / 15 |
| Contact magnétique de porte | 5 | 29 |
| Capteur IR MH-B / FC-51 (alimenté en 3,3 V) | 6 | 31 |
| Servo SG90 (signal) | 18 | 12 |
| Buzzer actif (via transistor NPN) | 25 | 22 |
| HC-SR04 (optionnel, Echo via pont diviseur 1 kΩ / 2 kΩ) | Trig 23, Echo 24 | 16, 18 |
| Caméra USB | USB | – |

Le HC-SR04 est désactivé par défaut (`HC_SR04_ACTIF = False` dans `main.py`) : dans ce cas, c'est le capteur IR qui déclenche l'analyse.

## Installation (Raspberry Pi OS 64 bits)

```bash
git clone https://github.com/zahmoulasar-git/gardien-intelligent.git
cd gardien-intelligent
bash installer.sh
```

`installer.sh` installe les paquets système, crée l'environnement virtuel, installe PyTorch (version CPU), Ultralytics et Flask, télécharge les modèles de visage et exporte YOLO au format NCNN. Il termine par `test_installation.py`, qui vérifie tout.

## Utilisation

```bash
source .venv/bin/activate

# 1. Enregistrer les personnes autorisées (une à la fois)
python enregistrer.py Prenom

# 2. Tester le matériel
python test_installation.py --capteurs --actionneurs

# 3. Lancer le système avec le dashboard
export DASH_PASSWORD="mot_de_passe"
python gardien_web.py
```

Ouvre ensuite `http://IP_DU_PI:5000` depuis un appareil du même réseau Wi-Fi (identifiant : `admin`).

Mode test : `python main.py --sim` lance l'IA sans câblage, avec les capteurs simulés au clavier.

Pour Telegram, définis `TELEGRAM_TOKEN` et `TELEGRAM_CHAT_ID` avant de lancer le programme.

## Structure du projet

| Fichier | Rôle |
|---|---|
| `main.py` | Logique du système : machine à états, capteurs, IA |
| `gardien_web.py` | Système complet + serveur web du dashboard |
| `dashboard.html` | Interface web |
| `enregistrer.py` | Enregistrement des visages autorisés |
| `test_installation.py` | Vérification de l'installation et du matériel |
| `installer.sh` | Installation automatique |

## Limites

- Une photo du visage peut tromper la reconnaissance : il n'y a pas de détection de vivacité.
- La reconnaissance dépend de l'éclairage (la caméra USB n'a pas de vision nocturne).
- Le capteur IR a une portée courte (moins de 30 cm environ).

## Données personnelles

Les empreintes faciales (`visages/`), les photos (`captures/`) et le journal (`gardien.db`) restent sur le Raspberry Pi et ne sont pas publiés dans ce dépôt (voir `.gitignore`). Chaque personne enregistrée doit avoir donné son accord.

## Auteur

[zahmoulasar-git](https://github.com/zahmoulasar-git)
