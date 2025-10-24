import cv2
import easyocr
import numpy as np
import os
import time

# -----------------------
# CONFIGURATION
# -----------------------
CARD_KEYWORDS = {
    'START': ['start', 'commencer'],
    'LEFT': ['turn left', 'gauche', 'tourner a gauche', 'tourne à gauche'],
    'RIGHT': ['turn right', 'droite', 'tourner a droite', 'tourne à droite'],
    'FORWARD': ['forward', 'avancer', 'en avant'],
    'BACK': ['backward', 'reculer', 'en arriere', 'en arrière'],
    'FOR': ['begin of loop', 'debut de boucle', 'début de boucle'],
    'END': ['end of loop', 'fin de boucle', 'end'],
    'BEGIN': ['begin of function', 'debut de fonction', 'début de fonction'],
    'FUNCTION': ['function', 'fonction'],
    '2': ['two','deux'],
    '3': ['three','trois'],
    '4': ['four','quatre'],
    '5': ['five','cinq'],
    '6': ['six','six'],
    '7': ['seven','sept'],
    '8': ['eight','huit'],
    '9': ['nine','neuf']
}

OCR_INTERVAL = 3
OCR_WIDTH = 640
CARD_IMG_SIZE = (80, 100)
CARD_IMAGES_PATH = r"C:\Users\laloy\Desktop\Script\cartes"
NEIGHBOR_FRAMES_TOLERANCE = 50  # ← augmenté pour mémoire plus longue

# -----------------------
# OCR
# -----------------------
reader = easyocr.Reader(['en','fr'], gpu=True)

# -----------------------
# UTILS
# -----------------------
def normalize_text(text):
    return text.lower().strip()

def match_keyword(text):
    text = normalize_text(text)
    for key, variants in CARD_KEYWORDS.items():
        for v in variants:
            if v in text:
                return key.upper()
    return None

# -----------------------
# DÉTECTION
# -----------------------
def detect_cards(frame):
    results = reader.readtext(frame)
    detected = []
    for bbox, text, conf in results:
        key = match_keyword(text)
        if key:
            bbox_int = [(int(pt[0]), int(pt[1])) for pt in bbox]
            x_center = (bbox_int[0][0] + bbox_int[2][0]) // 2
            y_center = (bbox_int[0][1] + bbox_int[2][1]) // 2
            detected.append({
                "key": key,
                "pos": (x_center, y_center),
                "bbox": bbox_int,
                "is_number": key.isdigit(),
                "last_seen": 0,
                "active": True
            })
    return detected

# -----------------------
# MÉMOIRE
# -----------------------
def update_memory(detected_cards, memory_nodes, frame_index):
    # Met à jour les cartes existantes ou en ajoute de nouvelles
    for card in detected_cards:
        found = False
        for node in memory_nodes:
            if node["key"] == card["key"] and abs(node["pos"][0] - card["pos"][0]) < 100:
                node["pos"] = card["pos"]
                node["last_seen"] = frame_index
                node["active"] = True
                found = True
                break
        if not found:
            card["last_seen"] = frame_index
            card["active"] = True
            memory_nodes.append(card)

    # Marquer comme inactives les cartes non vues récemment
    for node in memory_nodes:
        if frame_index - node["last_seen"] > NEIGHBOR_FRAMES_TOLERANCE:
            node["active"] = False

# -----------------------
# LIGNE LOGIQUE
# -----------------------
def get_logical_line(memory_nodes, permanent_line):
    # Màj positions avec les cartes encore actives
    active_cards = [n for n in memory_nodes if not n["is_number"] and n["active"]]
    active_cards = sorted(active_cards, key=lambda n: n["pos"][0])

    # Met à jour la ligne permanente
    for c in active_cards:
        keys = [n["key"] for n in permanent_line]
        if c["key"] not in keys:
            permanent_line.append(c)

    # Met à jour les positions si la carte existe déjà
    for p in permanent_line:
        for c in active_cards:
            if c["key"] == p["key"]:
                p["pos"] = c["pos"]
                p["active"] = True
                break

    # Trie la ligne permanente par position (quand dispo)
    permanent_line.sort(key=lambda n: n["pos"][0] if n["active"] else 99999)
    return permanent_line

def associate_numbers(memory_nodes, logical_line):
    lower_line = [''] * len(logical_line)
    numbers = [n for n in memory_nodes if n["is_number"] and n["active"]]
    for num in numbers:
        closest_idx = np.argmin([abs(num["pos"][0] - c["pos"][0]) for c in logical_line]) if logical_line else None
        if closest_idx is not None:
            lower_line[closest_idx] = num["key"]
    return lower_line

# -----------------------
# CHARGEMENT DES IMAGES
# -----------------------
card_images = {}
for file in os.listdir(CARD_IMAGES_PATH):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        name = os.path.splitext(file)[0].lower()
        img = cv2.imread(os.path.join(CARD_IMAGES_PATH, file))
        if img is not None:
            card_images[name] = cv2.resize(img, CARD_IMG_SIZE)

# -----------------------
# AFFICHAGE
# -----------------------
def draw_line(frame, logical_line, lower_line):
    overlay = frame.copy()
    img_w, img_h = CARD_IMG_SIZE
    x_cursor = 10
    y_top = 10

    for i, node in enumerate(logical_line):
        key = node["key"].lower()
        if key not in card_images:
            continue
        overlay[y_top:y_top+img_h, x_cursor:x_cursor+img_w] = card_images[key]
        if i < len(lower_line) and lower_line[i] != '':
            num_key = lower_line[i].lower()
            if num_key in card_images:
                overlay[y_top+img_h+5:y_top+2*img_h+5, x_cursor:x_cursor+img_w] = card_images[num_key]
        x_cursor += img_w + 5

    return cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

# -----------------------
# MAIN
# -----------------------
def main():
    cap = cv2.VideoCapture(0)
    frame_index = 0
    memory_nodes = []
    permanent_line = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        detected_cards = []
        if frame_index % OCR_INTERVAL == 0:
            scale = OCR_WIDTH / frame.shape[1]
            small = cv2.resize(frame, (OCR_WIDTH, int(frame.shape[0]*scale)))
            detected_cards = detect_cards(small)
            for c in detected_cards:
                c['pos'] = (int(c['pos'][0]/scale), int(c['pos'][1]/scale))

        update_memory(detected_cards, memory_nodes, frame_index)
        logical_line = get_logical_line(memory_nodes, permanent_line)
        lower_line = associate_numbers(memory_nodes, logical_line)
        frame = draw_line(frame, logical_line, lower_line)

        cv2.imshow("Cards Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n=== LIGNE FINALE ===")
    print("Cartes :", [n["key"] for n in permanent_line])
    print("Nombres :", lower_line)

if __name__ == "__main__":
    main()
