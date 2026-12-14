"""
GARDIEN WEB : systeme complet + dashboard
=========================================
Lance le Gardien (capteurs, IA, actionneurs) et un dashboard web.

  python gardien_web.py           Raspberry Pi : GPIO reels
  python gardien_web.py --sim     capteurs simules (test sans cablage)

Dashboard : http://IP_DU_PI:5000   (telephone ou PC, meme reseau Wi-Fi)

Variables d'environnement (facultatives) :
  DASH_PASSWORD     mot de passe du dashboard (utilisateur : admin)
  TELEGRAM_TOKEN / TELEGRAM_CHAT_ID
"""
import hmac
import logging
import os
import signal
import socket
import sqlite3
import threading
import time

import cv2
from flask import (Flask, Response, abort, jsonify, request, send_file,
                   send_from_directory)

from main import (Gardien, DOSSIER_CAPTURES, BASE_DONNEES, CAM_INDEX,
                  SIMULATION)

# =====================================================================
# CONFIGURATION
# =====================================================================
PORT_WEB = 5000
FPS_MAX = 15                       # limite la charge CPU du Pi
DASH_PASSWORD = os.environ.get("DASH_PASSWORD", "")
DOSSIER = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# ETAT PARTAGE + SERVEUR WEB
# =====================================================================
verrou = threading.Lock()
dernier_jpeg = None
statut = {"etat": "DESARME", "dist": 300.0, "porte": False, "ir": False,
          "en_ligne": False, "fps": 0.0, "message": "", "materiel": ""}
gardien = None

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)   # evite le spam du polling


@app.before_request
def verifier_acces():
    """Authentification simple (HTTP Basic) si DASH_PASSWORD est defini."""
    if not DASH_PASSWORD:
        return None
    a = request.authorization
    if (a and a.username == "admin"
            and hmac.compare_digest(a.password or "", DASH_PASSWORD)):
        return None
    return Response("Authentification requise", 401,
                    {"WWW-Authenticate": 'Basic realm="Gardien"'})


def lire_db():
    comptes, lignes = {}, []
    try:
        con = sqlite3.connect(BASE_DONNEES)
        comptes = dict(con.execute(
            "SELECT type, COUNT(*) FROM evenements GROUP BY type").fetchall())
        con.row_factory = sqlite3.Row
        lignes = con.execute(
            "SELECT date, type, detail, distance, photo FROM evenements "
            "ORDER BY id DESC LIMIT 50").fetchall()
        con.close()
    except Exception as e:
        print("[DB]", e)
    evenements = []
    for r in lignes:
        photo = os.path.basename(r["photo"]) if r["photo"] else None
        evenements.append({"date": r["date"], "type": r["type"],
                           "detail": r["detail"], "distance": r["distance"],
                           "photo": photo})
    return comptes, evenements


@app.route("/")
def accueil():
    return send_file(os.path.join(DOSSIER, "dashboard.html"))


@app.route("/video")
def video():
    def flux():
        while True:
            with verrou:
                jpg = dernier_jpeg
            if jpg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + jpg + b"\r\n")
            time.sleep(0.07)
    return Response(flux(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/etat")
def api_etat():
    comptes, evenements = lire_db()
    dernier = next((e for e in evenements
                    if e["type"] in ("ACCES", "ALARME")), None)
    with verrou:
        s = dict(statut)
    s["compteurs"] = {"acces": comptes.get("ACCES", 0),
                      "alarme": comptes.get("ALARME", 0),
                      "approche": comptes.get("APPROCHE", 0),
                      "total": sum(comptes.values())}
    s["dernier"] = dernier
    s["evenements"] = evenements
    return jsonify(s)


@app.route("/api/cmd/<c>", methods=["POST"])
def api_cmd(c):
    if c not in ("arm", "disarm"):
        abort(400)
    gardien.cmd.put(c)
    return jsonify(ok=True)


@app.route("/captures/<nom>")
def captures(nom):
    return send_from_directory(os.path.abspath(DOSSIER_CAPTURES), nom)


# =====================================================================
# BOUCLE PRINCIPALE
# =====================================================================
def ip_locale():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def _arret(*_):
    raise KeyboardInterrupt


def demarrer():
    global gardien, dernier_jpeg
    signal.signal(signal.SIGTERM, _arret)        # arret propre (systemd)

    gardien = Gardien()
    hw = gardien.hw
    nom_materiel = "Simulation" if SIMULATION else "Raspberry Pi"
    print(f"[SYSTEME] materiel : {nom_materiel}")

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Camera non detectee (ls /dev/video* ; essaie CAM_INDEX = 1)")
        return

    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=PORT_WEB,
                               threaded=True, use_reloader=False),
        daemon=True).start()
    print(f"Dashboard : http://{ip_locale()}:{PORT_WEB}   (Ctrl+C pour arreter)")
    if not DASH_PASSWORD:
        print("ATTENTION : DASH_PASSWORD non defini, le dashboard est ouvert "
              "a tout le reseau local.")

    gardien.journal("DEMARRAGE", f"Systeme demarre ({nom_materiel})")
    t_prec = time.time()

    try:
        while True:
            debut = time.time()
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1)
                continue

            while not gardien.cmd.empty():
                gardien.traiter_commande(gardien.cmd.get())

            gardien.mise_a_jour(frame)

            now = time.time()
            fps = 1 / max(now - t_prec, 1e-3)
            t_prec = now
            gardien.dessiner_infos(frame, fps)

            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with verrou:
                    dernier_jpeg = buf.tobytes()
                    statut.update(etat=gardien.etat,
                                  dist=round(hw.distance_cm(), 1),
                                  porte=bool(hw.porte_ouverte()),
                                  ir=bool(hw.obstacle_proche()),
                                  en_ligne=True,
                                  fps=round(fps, 1),
                                  message=gardien.message,
                                  materiel=nom_materiel)

            reste = 1 / FPS_MAX - (time.time() - debut)
            if reste > 0:
                time.sleep(reste)
    except KeyboardInterrupt:
        print("\nArret...")
    finally:
        cap.release()
        hw.nettoyer()
        gardien.journal("ARRET", "Systeme arrete")
        gardien.db.close()


if __name__ == "__main__":
    demarrer()
