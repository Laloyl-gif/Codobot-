import cv2
import easyocr
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
from PIL import Image, ImageTk
import random
import time
import math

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
    'FUNCTION': ['fct', '{}', 'fct{}'],
    '2': ['two', 'deux'],
    '3': ['three', 'trois'],
    '4': ['four', 'quatre'],
    '5': ['five', 'cinq'],
    '6': ['six', 'six'],
    '7': ['seven', 'sept'],
    '8': ['eight', 'huit'],
    '9': ['nine', 'neuf']
}

OCR_WIDTH = 400
CARD_IMG_SIZE = (60, 80)
CARD_IMAGES_PATH = r"C:\Users\laloy\Desktop\Codobot_clean\OCR\cartes"
GRID_SIZE = 9
MIN_DISTANCE = 300  # Distance minimale pour considérer deux cartes identiques comme séparées
TIME_THRESHOLD = 1.0  # Temps minimal entre deux détections pour éviter doublons

# -----------------------
# OCR
# -----------------------
reader = easyocr.Reader(['en', 'fr'], gpu=False)

# -----------------------
# UTILITAIRES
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

def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

# -----------------------
# DÉTECTION
# -----------------------
def detect_cards(frame):
    results = reader.readtext(frame)
    detected = []
    current_time = time.time()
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
                "last_seen": current_time,
                "active": True,
                "fixed": False  # cartes ajoutées manuellement resteront fixées
            })
    return detected

# -----------------------
# MÉMOIRE
# -----------------------
def update_memory(detected, memory_nodes):
    current_time = time.time()
    for card in detected:
        if card["is_number"]:
            memory_nodes.append(card)
            continue
        duplicates = [n for n in memory_nodes if n["key"] == card["key"] and not n["is_number"] and not n.get("fixed", False)]
        found = False
        for dup in duplicates:
            d = distance(card["pos"], dup["pos"])
            t = current_time - dup.get("last_seen", 0)
            if d < MIN_DISTANCE and t < TIME_THRESHOLD:
                found = True
                break
            elif d < MIN_DISTANCE:
                dup["pos"] = ((dup["pos"][0]+card["pos"][0])//2, (dup["pos"][1]+card["pos"][1])//2)
                dup["last_seen"] = current_time
                dup["active"] = True
                found = True
                break
        if not found:
            memory_nodes.append(card)

def get_logical_line(memory_nodes):
    active_cards = [n for n in memory_nodes if not n["is_number"]]
    start_nodes = [c for c in active_cards if c["key"] == "START"]
    other_nodes = [c for c in active_cards if c["key"] != "START"]
    other_nodes.sort(key=lambda c: c["pos"][0] if isinstance(c["pos"], tuple) else 0)
    return start_nodes + other_nodes

def associate_numbers(memory_nodes, logical_line):
    lower_line = [''] * len(logical_line)
    numbers = [n for n in memory_nodes if n["is_number"]]
    for num in numbers:
        if logical_line:
            distances = [abs(num["pos"][0] - c["pos"][0]) for c in logical_line]
            idx = np.argmin(distances)
            if logical_line[idx]["key"] != "START":
                lower_line[idx] = num["key"]
    return lower_line

# -----------------------
# CHARGEMENT IMAGES
# -----------------------
card_images = {}
for file in os.listdir(CARD_IMAGES_PATH):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        name = os.path.splitext(file)[0].lower()
        img = cv2.imread(os.path.join(CARD_IMAGES_PATH, file))
        if img is not None:
            card_images[name] = cv2.resize(img, CARD_IMG_SIZE)

# -----------------------
# INTERFACE TKINTER
# -----------------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Codobot OCR + Simulation + Edition")
        self.memory_nodes = []
        self.function_memory = []
        self.scanning = False
        self.cap = cv2.VideoCapture(1)
        self.logical_line = []
        self.lower_line = []
        self.tk_images = []

        self.video_frame = tk.Label(root)
        self.video_frame.grid(row=0, column=0, padx=5, pady=5)
        self.sim_canvas = tk.Canvas(root, width=GRID_SIZE*40, height=GRID_SIZE*40, bg="white")
        self.sim_canvas.grid(row=0, column=1, padx=5, pady=5)
        self.editor_canvas = tk.Canvas(root, width=1200, height=120, bg="white")
        self.editor_canvas.grid(row=1, column=0, columnspan=2, padx=5, pady=5)

        btn_frame = tk.Frame(root)
        btn_frame.grid(row=2, column=0, columnspan=2)
        tk.Button(btn_frame, text="Début Scan", command=self.start_scan).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Fin Scan", command=self.stop_scan).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Valider", command=self.validate_line).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Ajouter Carte", command=self.add_card_menu).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Supprimer Carte", command=self.remove_selected_card).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Déplacer Carte", command=self.select_move_card).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Terminer", command=self.quit).pack(side=tk.LEFT)

        self.robot_pos = [GRID_SIZE//2, GRID_SIZE//2]
        self.robot_dir = 0
        self.obj_pos = [random.randint(0, GRID_SIZE-1), random.randint(0, GRID_SIZE-1)]
        self.selected_index = None
        self.editor_canvas.bind("<Button-1>", self.on_editor_click)
        self.editor_canvas.bind("<Double-1>", self.on_editor_double_click)
        self.root.after(10, self.update_frame)

    def start_scan(self):
        self.memory_nodes = [n for n in self.memory_nodes if n.get("fixed", False)]
        self.scanning = True

    def stop_scan(self):
        self.scanning = False
        self.logical_line = get_logical_line(self.memory_nodes)
        self.lower_line = associate_numbers(self.memory_nodes, self.logical_line)
        self.draw_editor_line()

    def validate_line(self):
        if any(c["key"] == "BEGIN" for c in self.logical_line):
            self.function_memory = self.logical_line.copy()
            messagebox.showinfo("Fonction sauvegardée", "Fonction enregistrée avec succès.")
        else:
            self.simulate_robot()

    def quit(self):
        self.cap.release()
        self.root.destroy()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            if self.scanning:
                scale = OCR_WIDTH / frame.shape[1]
                small = cv2.resize(frame, (OCR_WIDTH, int(frame.shape[0]*scale)))
                detected = detect_cards(small)
                for c in detected:
                    c['pos'] = (int(c['pos'][0]/scale), int(c['pos'][1]/scale))
                update_memory(detected, self.memory_nodes)
                self.logical_line = get_logical_line(self.memory_nodes)
                self.lower_line = associate_numbers(self.memory_nodes, self.logical_line)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            img_pil = img_pil.resize((OCR_WIDTH, int(OCR_WIDTH*frame.shape[0]/frame.shape[1])))
            imgtk = ImageTk.PhotoImage(img_pil)
            self.video_frame.imgtk = imgtk
            self.video_frame.configure(image=imgtk)

            self.draw_editor_line()
            self.draw_sim_grid()

        self.root.after(30, self.update_frame)

    def draw_editor_line(self):
        self.editor_canvas.delete("all")
        self.tk_images.clear()
        x = 10
        y = 50
        for i, node in enumerate(self.logical_line):
            key = node["key"].lower()
            if key in card_images:
                img = cv2.cvtColor(card_images[key], cv2.COLOR_BGR2RGB)
                im_pil = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(im_pil)
                self.tk_images.append(imgtk)
                self.editor_canvas.create_image(x, y, image=imgtk, anchor=tk.NW)
            if i < len(self.lower_line) and self.lower_line[i] != '' and self.logical_line[i]["key"] != "START":
                num_key = self.lower_line[i].lower()
                if num_key in card_images:
                    num_img = cv2.cvtColor(card_images[num_key], cv2.COLOR_BGR2RGB)
                    num_pil = Image.fromarray(num_img)
                    num_tk = ImageTk.PhotoImage(num_pil)
                    self.tk_images.append(num_tk)
                    y_num = max(0, y - num_img.shape[0] - 5)
                    self.editor_canvas.create_image(x, y_num, image=num_tk, anchor=tk.NW)
            x += CARD_IMG_SIZE[0] + 5

    def draw_sim_grid(self):
        self.sim_canvas.delete("all")
        width = self.sim_canvas.winfo_width()
        height = self.sim_canvas.winfo_height()
        cell_w = width // GRID_SIZE
        cell_h = height // GRID_SIZE
        for i in range(GRID_SIZE+1):
            self.sim_canvas.create_line(0, i*cell_h, width, i*cell_h)
            self.sim_canvas.create_line(i*cell_w, 0, i*cell_w, height)
        self.sim_canvas.create_rectangle(
            self.obj_pos[0]*cell_w, self.obj_pos[1]*cell_h,
            (self.obj_pos[0]+1)*cell_w, (self.obj_pos[1]+1)*cell_h, fill="green")
        x0 = self.robot_pos[0]*cell_w + cell_w//2
        y0 = self.robot_pos[1]*cell_h + cell_h//2
        size = min(cell_w, cell_h)//3
        if self.robot_dir == 0: points = [x0, y0-size, x0+size, y0+size, x0-size, y0+size]
        elif self.robot_dir == 1: points = [x0+size, y0, x0-size, y0-size, x0-size, y0+size]
        elif self.robot_dir == 2: points = [x0, y0+size, x0+size, y0-size, x0-size, y0-size]
        elif self.robot_dir == 3: points = [x0-size, y0, x0+size, y0-size, x0+size, y0+size]
        self.sim_canvas.create_polygon(points, fill="red")

    def simulate_robot(self):
        i = 0
        line = self.logical_line.copy()
        if any(c["key"] == "FUNCTION" for c in line) and self.function_memory:
            line = self.function_memory
        while i < len(line):
            node = line[i]
            count = 1
            if i < len(self.lower_line) and self.lower_line[i].isdigit():
                count = int(self.lower_line[i])
            for _ in range(count):
                if node["key"] == "FORWARD": self.move_robot(1)
                elif node["key"] == "BACK": self.move_robot(-1)
                elif node["key"] == "LEFT": self.robot_dir = (self.robot_dir - 1) % 4
                elif node["key"] == "RIGHT": self.robot_dir = (self.robot_dir + 1) % 4
                if self.robot_pos == self.obj_pos:
                    self.draw_sim_grid()
                    messagebox.showinfo("Victoire!", "Le robot a atteint l'objectif !")
                    self.quit()
                    return
            i += 1
        self.draw_sim_grid()

    def move_robot(self, step):
        dx, dy = 0, 0
        if self.robot_dir == 0: dy = -1
        elif self.robot_dir == 1: dx = 1
        elif self.robot_dir == 2: dy = 1
        elif self.robot_dir == 3: dx = -1
        self.robot_pos[0] = max(0, min(GRID_SIZE-1, self.robot_pos[0]+dx*step))
        self.robot_pos[1] = max(0, min(GRID_SIZE-1, self.robot_pos[1]+dy*step))

    def on_editor_click(self, event):
        self.selected_index = None
        x = 10
        for i, node in enumerate(self.logical_line):
            if x <= event.x <= x+CARD_IMG_SIZE[0]:
                self.selected_index = i
                break
            x += CARD_IMG_SIZE[0]+5

    def on_editor_double_click(self, event):
        x = 10
        for i, node in enumerate(self.logical_line):
            if x <= event.x <= x+CARD_IMG_SIZE[0]:
                if node["key"] != "START":
                    if self.lower_line[i] == '':
                        self.lower_line[i] = simpledialog.askstring("Nombre", "Entrez un nombre (1-9)")
                    else:
                        self.lower_line[i] = ''
                    self.draw_editor_line()
                break
            x += CARD_IMG_SIZE[0]+5

    def add_card_menu(self):
        win = tk.Toplevel(self.root)
        win.title("Ajouter Carte")
        tk.Label(win, text="Carte :").pack()
        choices = [c for c in CARD_KEYWORDS.keys() if not c.isdigit()]
        var = tk.StringVar(value=choices[0])
        dropdown = ttk.Combobox(win, textvariable=var, values=choices, state="readonly")
        dropdown.pack()

        def add_card():
            card = var.get()
            x_pos = len(self.logical_line) * CARD_IMG_SIZE[0]
            y_pos = 50  # hauteur fixe
            node = {"key": card, "pos": (x_pos, y_pos), "is_number": False,
                    "last_seen": time.time(), "active": True, "fixed": True}
            self.memory_nodes.append(node)
            self.logical_line = get_logical_line(self.memory_nodes)
            self.lower_line = associate_numbers(self.memory_nodes, self.logical_line)
            self.draw_editor_line()
            win.destroy()
        tk.Button(win, text="Valider", command=add_card).pack()

    def remove_selected_card(self):
        if self.selected_index is not None:
            key_to_remove = self.logical_line[self.selected_index]["key"]
            for i, node in enumerate(self.memory_nodes):
                if node["key"] == key_to_remove and not node["is_number"]:
                    del self.memory_nodes[i]
                    break
            self.logical_line = get_logical_line(self.memory_nodes)
            self.lower_line = associate_numbers(self.memory_nodes, self.logical_line)
            self.draw_editor_line()
            self.selected_index = None

    def select_move_card(self):
        if self.selected_index is None:
            return
        def move_left():
            if self.selected_index > 0:
                self.logical_line[self.selected_index], self.logical_line[self.selected_index-1] = \
                    self.logical_line[self.selected_index-1], self.logical_line[self.selected_index]
                self.lower_line[self.selected_index], self.lower_line[self.selected_index-1] = \
                    self.lower_line[self.selected_index-1], self.lower_line[self.selected_index]
                self.selected_index -= 1
                self.draw_editor_line()
        def move_right():
            if self.selected_index < len(self.logical_line)-1:
                self.logical_line[self.selected_index], self.logical_line[self.selected_index+1] = \
                    self.logical_line[self.selected_index+1], self.logical_line[self.selected_index]
                self.lower_line[self.selected_index], self.lower_line[self.selected_index+1] = \
                    self.lower_line[self.selected_index+1], self.lower_line[self.selected_index]
                self.selected_index += 1
                self.draw_editor_line()
        win = tk.Toplevel(self.root)
        win.title("Déplacer Carte")
        tk.Button(win, text="←", command=move_left).pack(side=tk.LEFT)
        tk.Button(win, text="→", command=move_right).pack(side=tk.LEFT)

# -----------------------
# LANCEMENT
# -----------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
