#!/bin/bash
# =====================================================================
# Installation complete du Gardien intelligent sur Raspberry Pi
#   cd ~/Desktop/securityam
#   bash installer.sh
# Duree : 15 a 40 minutes (internet obligatoire). Relancable sans risque.
# =====================================================================
cd "$(dirname "$0")" || exit 1
DOSSIER="$(pwd)"
erreur() { echo; echo "!!! ERREUR : $1"; exit 1; }

echo "=== 1/6 Verification du systeme ==="
[ "$(uname -m)" = "aarch64" ] || erreur "il faut Raspberry Pi OS 64 bits (uname -m = $(uname -m))"
grep PRETTY_NAME /etc/os-release
LIBRE=$(df -Pm . | awk 'NR==2{print $4}')
echo "Espace libre : ${LIBRE} Mo"
[ "$LIBRE" -ge 3000 ] || echo "ATTENTION : il faut environ 3000 Mo libres, l'installation peut echouer"
wget -q --spider --timeout=10 https://pypi.org || erreur "pas d'internet (verifie le Wi-Fi)"

echo; echo "=== 2/6 Paquets systeme (ton mot de passe peut etre demande) ==="
sudo apt update || erreur "apt update"
sudo apt install -y python3-gpiozero python3-lgpio python3-venv python3-pip \
    libgl1 wget unzip || erreur "apt install"

# Plus de swap si le Pi a peu de RAM (evite 'Killed')
RAM=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
if [ "$RAM" -lt 3500 ] && command -v dphys-swapfile >/dev/null; then
    echo "RAM ${RAM} Mo : swap porte a 2048 Mo"
    sudo dphys-swapfile swapoff
    sudo sed -i 's/^#\?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
    sudo dphys-swapfile setup && sudo dphys-swapfile swapon
fi

echo; echo "=== 3/6 Environnement Python (.venv) ==="
[ -d .venv ] || python3 -m venv --system-site-packages .venv || erreur "creation du venv"
source .venv/bin/activate
pip install --upgrade pip
pip cache purge >/dev/null 2>&1
# PyTorch en version CPU (le Raspberry Pi n'a pas de GPU NVIDIA)
if ! python -c "import torch" >/dev/null 2>&1 || python -c "import torch,sys; sys.exit(torch.version.cuda is None)"; then
    echo "Installation de PyTorch (version CPU, adaptee au Pi)..."
    pip uninstall -y torch torchvision >/dev/null 2>&1
    pip list 2>/dev/null | awk '/^(nvidia-|cuda-)/{print $1}' | xargs -r pip uninstall -y
    pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu || erreur "pip install torch (CPU)"
fi
echo "Installation d'ultralytics..."
pip install --no-cache-dir ultralytics flask requests || erreur "pip install ultralytics"
pip install ncnn || echo "(ncnn non installe : yolov8n.pt sera utilise, plus lent)"

# OpenCV doit etre >= 4.8 pour le detecteur de visage YuNet 2023mar
if ! python -c "import cv2,sys; v=tuple(map(int,cv2.__version__.split('.')[:2])); print('OpenCV',cv2.__version__); sys.exit(v<(4,8))"; then
    echo "OpenCV trop ancien : installation d'une version recente"
    pip install "opencv-python==4.11.0.86" || erreur "pip install opencv-python"
fi

echo; echo "=== 4/6 Modeles de visage ==="
telecharger() {   # fichier taille_min url1 url2
    local f=$1 min=$2; shift 2
    if [ -f "$f" ] && [ "$(stat -c%s "$f")" -ge "$min" ]; then
        echo "$f deja present"; return 0
    fi
    for u in "$@"; do
        echo "Telechargement de $f ..."
        if wget -q --show-progress -O "$f" "$u" && [ "$(stat -c%s "$f")" -ge "$min" ]; then
            return 0
        fi
    done
    rm -f "$f"
    erreur "impossible de telecharger $f"
}
telecharger face_detection_yunet_2023mar.onnx 100000 \
  "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
telecharger face_recognition_sface_2021dec.onnx 30000000 \
  "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

echo; echo "=== 5/6 Modele YOLO (personne) ==="
if [ -d yolov8n_ncnn_model ]; then
    echo "yolov8n_ncnn_model deja present"
else
    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='ncnn', imgsz=320)" \
        || echo "(export NCNN rate : yolov8n.pt sera utilise, plus lent mais ca marche)"
fi
mkdir -p visages captures

echo; echo "=== 6/6 Verification ==="
python test_installation.py

echo
echo "================================================================"
echo " Installation terminee dans $DOSSIER"
echo " A chaque nouveau terminal :"
echo "     cd $DOSSIER && source .venv/bin/activate"
echo " Etape suivante : enregistrer les visages"
echo "     python enregistrer.py TonPrenom"
echo "================================================================"
