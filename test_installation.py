"""
Verification de l'installation du Gardien intelligent
=====================================================
  python test_installation.py                 -> bibliotheques, fichiers, camera
  python test_installation.py --capteurs      -> + lecture des capteurs (10 s)
  python test_installation.py --capteurs --distance  -> + le HC-SR04
  python test_installation.py --actionneurs   -> + buzzer et servo

Chaque ligne [ERREUR] est suivie du conseil pour la corriger.
"""
import glob
import importlib
import os
import platform
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
OK, KO, AV = "[ OK ]", "[ERREUR]", "[ ATTENTION ]"
problemes = []


def importer(nom, module=None, conseil="", obligatoire=True):
    try:
        m = importlib.import_module(module or nom)
        print(f"{OK} {nom} {getattr(m, '__version__', '')}")
        return m
    except Exception as e:
        print(f"{KO if obligatoire else AV} {nom} : {type(e).__name__}: {e}")
        if conseil:
            print("        ->", conseil)
        if obligatoire:
            problemes.append(nom)
        return None


print("=== SYSTEME ===")
print(f"{OK} Python {platform.python_version()} sur {platform.machine()}")
try:
    with open("/proc/device-tree/model") as f:
        print(f"{OK} Carte : {f.read().strip()}")
        SUR_PI = True
except Exception:
    print(f"{AV} Ce n'est pas un Raspberry Pi (GPIO indisponibles)")
    SUR_PI = False
try:
    with open("/etc/os-release") as f:
        infos = dict(l.strip().split("=", 1) for l in f if "=" in l)
    print(f"{OK} Systeme : {infos.get('PRETTY_NAME', '?').strip(chr(34))}")
except Exception:
    pass
if sys.prefix == sys.base_prefix:
    print(f"{AV} venv NON active : fais  source .venv/bin/activate")

print("\n=== BIBLIOTHEQUES ===")
np = importer("numpy", conseil="sudo apt install python3-numpy")
if np is not None and int(np.__version__.split(".")[0]) >= 2:
    print(f"{AV} NumPy 2.x : si OpenCV plante avec 'numpy.core.multiarray', "
          "fais : pip install \"numpy<2\"")

cv2 = importer("cv2", conseil="sudo apt install python3-opencv  "
                              "(venv : --system-site-packages)")
if cv2 is not None:
    if not hasattr(cv2, "FaceDetectorYN"):
        print(f"{KO} cette version d'OpenCV n'a pas FaceDetectorYN "
              "(il faut OpenCV 4.5.4 ou plus)")
        problemes.append("opencv-version")
    print(f"        (cv2 charge depuis {os.path.dirname(cv2.__file__)})")
    try:
        majeur, mineur = (int(x) for x in cv2.__version__.split(".")[:2])
    except ValueError:
        majeur, mineur = 0, 0
    if (majeur, mineur) < (4, 8):
        print(f"{KO} OpenCV {cv2.__version__} : le modele YuNet 2023mar exige "
              "OpenCV 4.8 ou plus")
        print("        -> dans le venv : pip install \"opencv-python==4.11.0.86\" "
              "(NE PAS le desinstaller ensuite)")
        problemes.append("opencv-trop-ancien")
    if cv2.__version__.startswith("5"):
        print(f"{AV} OpenCV 5.x : si les .onnx ne se chargent pas, "
              "installe la 4.x (pip install \"opencv-python==4.11.0.86\")")

torch = importer("torch", conseil="pip install ultralytics (installe torch)")
ultra = importer("ultralytics",
                 conseil="source .venv/bin/activate puis pip install ultralytics")
importer("ncnn", conseil="pip install ncnn  (sinon le modele .pt sera utilise, "
                         "plus lent)", obligatoire=False)
importer("flask", conseil="pip install flask")
importer("requests", conseil="pip install requests (Telegram)", obligatoire=False)
if SUR_PI:
    importer("gpiozero", conseil="sudo apt install python3-gpiozero "
                                 "(venv : --system-site-packages)")

print("\n=== FICHIERS ===")
requis = ["main.py", "gardien_web.py", "dashboard.html",
          "face_detection_yunet_2023mar.onnx",
          "face_recognition_sface_2021dec.onnx"]
for f in requis:
    if os.path.isfile(f):
        print(f"{OK} {f} ({os.path.getsize(f) // 1024} Ko)")
    else:
        print(f"{KO} {f} introuvable dans {os.getcwd()}")
        problemes.append(f)

for f in ("face_detection_yunet_2023mar.onnx",
          "face_recognition_sface_2021dec.onnx"):
    if os.path.isfile(f) and os.path.getsize(f) < 100_000:
        print(f"{KO} {f} est trop petit : telechargement incomplet, retelecharge-le")
        problemes.append(f + "-taille")
sface = "face_recognition_sface_2021dec.onnx"
if os.path.isfile(sface) and os.path.getsize(sface) < 30_000_000:
    print(f"{KO} {sface} devrait faire environ 37 Mo (fichier tronque)")
    problemes.append(sface + "-taille")

print("\n=== MODELES VISAGE ===")
yunet, sface_f = ("face_detection_yunet_2023mar.onnx",
                  "face_recognition_sface_2021dec.onnx")
if cv2 is not None and os.path.isfile(yunet) and os.path.isfile(sface_f):
    try:
        det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.85, 0.3, 5000)
        det.detect(np.zeros((320, 320, 3), dtype=np.uint8))
        print(f"{OK} YuNet se charge et tourne")
    except Exception as e:
        print(f"{KO} YuNet : {type(e).__name__}: {e}")
        print("        -> en general OpenCV trop ancien (il faut 4.8+)")
        problemes.append("yunet")
    try:
        cv2.FaceRecognizerSF.create(sface_f, "")
        print(f"{OK} SFace se charge")
    except Exception as e:
        print(f"{KO} SFace : {type(e).__name__}: {e}")
        problemes.append("sface")

visages = glob.glob("visages/*.npy")
if visages:
    print(f"{OK} visages enregistres : "
          + ", ".join(os.path.splitext(os.path.basename(v))[0] for v in visages))
else:
    print(f"{KO} aucun visage dans visages/ (lance : python enregistrer.py Prenom)")
    problemes.append("visages")

if os.path.isdir("yolov8n_ncnn_model"):
    print(f"{OK} yolov8n_ncnn_model/ present")
elif os.path.isfile("yolov8n.pt"):
    print(f"{AV} seulement yolov8n.pt (fonctionne, mais plus lent que NCNN)")
else:
    print(f"{AV} ni yolov8n_ncnn_model/ ni yolov8n.pt : "
          "yolov8n.pt sera telecharge au premier lancement (internet requis)")

print("\n=== YOLO ===")
if ultra is not None:
    modele = "yolov8n_ncnn_model" if os.path.isdir("yolov8n_ncnn_model") else "yolov8n.pt"
    try:
        t0 = time.time()
        from ultralytics import YOLO
        yolo = YOLO(modele, task="detect")
        if np is not None:
            img = np.zeros((320, 320, 3), dtype=np.uint8)
            t1 = time.time()
            yolo(img, imgsz=320, verbose=False)
            print(f"{OK} {modele} charge ({t1 - t0:.1f} s), "
                  f"1 inference = {(time.time() - t1) * 1000:.0f} ms")
    except Exception as e:
        print(f"{KO} {modele} : {type(e).__name__}: {e}")
        print("        -> modele NCNN : pip install ncnn, ou supprime le dossier "
              "yolov8n_ncnn_model/ pour utiliser yolov8n.pt")
        problemes.append("yolo")

print("\n=== CAMERA ===")
if cv2 is not None:
    ok_cam = False
    for idx in (0, 1, 2):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            cap.release()
            if ok:
                print(f"{OK} camera index {idx} : image {frame.shape[1]}x{frame.shape[0]}")
                ok_cam = True
                break
        cap.release()
    if not ok_cam:
        print(f"{KO} aucune camera (ls /dev/video* ; lsusb ; ferme les autres "
              "programmes qui l'utilisent)")
        problemes.append("camera")

# ---------------------------------------------------------------- GPIO
if SUR_PI and "--capteurs" in sys.argv:
    from time import sleep
    from gpiozero import LED, Button, DigitalInputDevice, DistanceSensor
    print("\n=== CAPTEURS (10 s) : bouge la main, ouvre la porte ===")
    for pin in (17, 27, 22):
        led = LED(pin)
        led.on(); sleep(0.3); led.off(); led.close()
    porte = Button(5, pull_up=True)
    ir = DigitalInputDevice(6, pull_up=True)
    # HC-SR04 teste seulement avec --distance (quand il est cable)
    dist = (DistanceSensor(echo=24, trigger=23, max_distance=3)
            if "--distance" in sys.argv else None)
    for _ in range(20):
        d = f"{dist.distance * 100:5.0f} cm" if dist else "non teste"
        print(f"Porte: {'OUVERTE' if not porte.is_pressed else 'fermee':8} | "
              f"IR: {'OBSTACLE' if ir.value == 0 else 'rien':8} | "
              f"Distance: {d}")
        sleep(0.5)

if SUR_PI and "--actionneurs" in sys.argv:
    from time import sleep
    from gpiozero import AngularServo, Buzzer
    print("\n=== ACTIONNEURS ===")
    bz = Buzzer(25)
    bz.beep(on_time=0.2, off_time=0.2, n=3, background=False)
    servo = AngularServo(18, min_angle=-90, max_angle=90,
                         min_pulse_width=0.0005, max_pulse_width=0.0025)
    for angle in (0, 90, 0):
        print("servo :", angle)
        servo.angle = angle
        sleep(1)
    servo.detach()
    print(f"{OK} buzzer et servo testes")

print("\n=== RESULTAT ===")
if problemes:
    print(f"{KO} {len(problemes)} probleme(s) : {', '.join(problemes)}")
    sys.exit(1)
print(f"{OK} tout est pret. Lance : python gardien_web.py")
