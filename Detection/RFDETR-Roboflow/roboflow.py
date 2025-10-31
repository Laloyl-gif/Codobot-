import cv2
import numpy as np
import math
import os
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from inference import get_model

# -----------------------
# CONFIGURATION ROBOFLOW
# -----------------------
API_KEY = "rf_SMK8VFGp0CZCGadk4qlVwf2X7fs1"
MODEL_ID = "data__up_1-fwfzo/2"
CONF_THRESHOLD = 0.7
FRAME_INTERVAL = 10
GRID_SIZE = 9
OCR_WIDTH = 400
CARD_IMG_SIZE = (60, 80)
CARD_IMAGES_PATH = r"C:\Users\laloy\Desktop\Codobot_clean\OCR\cartes"

CLASS_MAPPING = {
    0: "3",
    1: "7",
    2: "Start",
    3: "For",
    4: "Forward",
    5: "Right",
    6: "Left"
}
CARD_KEYWORDS = list(CLASS_MAPPING.values())

# -----------------------
# CHARGEMENT DU MODÈLE ROBOFLOW
# -----------------------
print("🚀 Chargement du modèle Roboflow...")
model = get_model(model_id=MODEL_ID, api_key=API_KEY)
print("✅ Modèle Roboflow prêt !")

# -----------------------
# CHARGEMENT IMAGES CARTES
# -----------------------
card_images = {}
if os.path.isdir(CARD_IMAGES_PATH):
    for file in os.listdir(CARD_IMAGES_PATH):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            name = os.path.splitext(file)[0].lower()
            img = cv2.imread(os.path.join(CARD_IMAGES_PATH, file))
            if img is not None:
                card_images[name] = cv2.resize(img, CARD_IMG_SIZE)
else:
    print("⚠️ CARD_IMAGES_PATH introuvable, les images de cartes ne seront pas affichées.")

# -----------------------
# UTILITAIRES
# -----------------------
def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def update_memory(detected, memory_nodes, frame_counter):
    for card in detected:
        duplicates = [n for n in memory_nodes if n['key'] == card['key']]
        found = False
        for dup in duplicates:
            if frame_counter - dup.get('frame',0) < FRAME_INTERVAL:
                found = True
                break
            if distance(card['pos'], dup['pos']) < 20:
                dup['pos'] = ((dup['pos'][0]+card['pos'][0])//2,(dup['pos'][1]+card['pos'][1])//2)
                dup['bbox'] = card.get('bbox', dup.get('bbox'))
                dup['frame'] = frame_counter
                found = True
                break
        if not found:
            card['frame'] = frame_counter
            memory_nodes.append(card)

def get_logical_line(memory_nodes):
    nodes = sorted(memory_nodes, key=lambda x: x['pos'][0])
    start_nodes = [n for n in nodes if n['key'].lower() == "start"]
    other_nodes = [n for n in nodes if n['key'].lower() != "start"]
    return start_nodes + other_nodes

def associate_numbers(memory_nodes, logical_line, current_upper=None):
    upper_line = current_upper.copy() if current_upper else ['rien']*len(logical_line)
    lower_line = [node['key'] for node in logical_line]
    numbers = [n for n in memory_nodes if n['key'].isdigit()]
    actions = [c for c in logical_line if not c['key'].isdigit()]
    for num in numbers:
        if not actions: continue
        dists = [abs(num['pos'][0]-a['pos'][0]) for a in actions]
        idx_action = int(np.argmin(dists))
        action_node = actions[idx_action]
        idx_in_logical = next((i for i, nd in enumerate(logical_line) if nd is action_node), None)
        if idx_in_logical is not None and logical_line[idx_in_logical]['key'].lower() != "start":
            upper_line[idx_in_logical] = num['key']
    return upper_line, lower_line

# -----------------------
# APPLICATION TKINTER
# -----------------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Codobot - Détection Roboflow + Éditeur")
        self.memory_nodes = []
        self.frame_counter = 0
        self.scanning = False
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Erreur", "Impossible d'ouvrir la webcam.")
            raise RuntimeError("Impossible d'ouvrir la webcam.")
        self.logical_line = []
        self.upper_line = []
        self.lower_line = []
        self.selected_index = None
        self.tk_images = []
        self.robot_pos = [GRID_SIZE//2, GRID_SIZE//2]
        self.robot_dir = 0

        # UI
        self.video_frame = tk.Label(root)
        self.video_frame.grid(row=0, column=0, padx=5, pady=5)
        self.sim_canvas = tk.Canvas(root, width=GRID_SIZE*40, height=GRID_SIZE*40, bg="white")
        self.sim_canvas.grid(row=0, column=1, padx=5, pady=5)
        self.editor_canvas = tk.Canvas(root, width=1000, height=140, bg="white")
        self.editor_canvas.grid(row=1, column=0, columnspan=2, padx=5, pady=5)

        btn_frame = tk.Frame(root)
        btn_frame.grid(row=2, column=0, columnspan=2, pady=4)
        tk.Button(btn_frame, text="Début Scan", command=self.start_scan).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Fin Scan", command=self.stop_scan).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Ajouter Carte", command=self.add_card_menu).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Déplacer Carte", command=self.open_move_window).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Supprimer Carte", command=self.delete_selected_card).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Simulation Robot", command=self.simulate_robot).pack(side=tk.LEFT, padx=3)
        tk.Button(btn_frame, text="Terminer", command=self.quit).pack(side=tk.LEFT, padx=3)

        self.editor_canvas.bind("<Button-1>", self.on_editor_click)
        self.root.after(30, self.update_frame)

    # ---------- UI actions ----------
    def start_scan(self):
        self.scanning = True
    def stop_scan(self):
        self.scanning = False

    def add_card_menu(self):
        if not any(n['key'].lower()=="start" for n in self.logical_line):
            messagebox.showwarning("Attention", "La ligne doit contenir 'Start' avant d'ajouter une carte.")
            return
        win = tk.Toplevel(self.root)
        win.title("Ajouter Carte / Nombre")
        tk.Label(win, text="Choisir une carte ou un nombre :").pack(pady=6)
        var = tk.StringVar(value=CARD_KEYWORDS[0])
        dropdown = ttk.Combobox(win, textvariable=var, values=CARD_KEYWORDS, state="readonly", width=20)
        dropdown.pack(pady=4)

        def confirm_add():
            choice = var.get()
            if choice.isdigit():
                if self.selected_index is None:
                    messagebox.showwarning("Attention", "Sélectionner une carte pour placer le nombre.")
                    return
                if self.lower_line[self.selected_index].lower()=="start":
                    messagebox.showwarning("Attention", "Impossible de placer un nombre au-dessus de 'Start'.")
                    return
                self.upper_line[self.selected_index] = choice
            else:
                new_node = {'key': choice, 'pos': self.memory_nodes[self.selected_index]['pos'] if self.selected_index is not None else (len(self.logical_line)*80+50,50)}
                if choice.lower()=="start":
                    if any(n['key'].lower()=="start" for n in self.memory_nodes):
                        messagebox.showinfo("Info", "'Start' existe déjà.")
                        win.destroy()
                        return
                    self.memory_nodes.insert(0, new_node)
                else:
                    if self.selected_index is not None:
                        ref_node = self.logical_line[self.selected_index]
                        insert_pos = next((i for i,n in enumerate(self.memory_nodes) if n is ref_node), len(self.memory_nodes))
                        self.memory_nodes.insert(insert_pos+1,new_node)
                    else:
                        self.memory_nodes.append(new_node)
            self.logical_line = get_logical_line(self.memory_nodes)
            self.upper_line, self.lower_line = associate_numbers(self.memory_nodes, self.logical_line, self.upper_line)
            self.draw_editor_line()
            win.destroy()
        tk.Button(win, text="Valider", command=confirm_add).pack(pady=6)

    def open_move_window(self):
        if not self.logical_line:
            return
        win = tk.Toplevel(self.root)
        win.title("Déplacer Carte")
        tk.Label(win, text="Sélectionnez une carte puis utilisez ← → ci-dessous").pack(pady=6)
        frm = tk.Frame(win)
        frm.pack()
        tk.Button(frm, text="←", width=6, command=lambda:self.move_card(-1)).pack(side=tk.LEFT, padx=5)
        tk.Button(frm, text="→", width=6, command=lambda:self.move_card(1)).pack(side=tk.LEFT, padx=5)

    def move_card(self, direction):
        if self.selected_index is None:
            return
        node = self.logical_line[self.selected_index]
        idx_mem = next((i for i,n in enumerate(self.memory_nodes) if n is node), None)
        if idx_mem is None:
            return
        new_idx = idx_mem + direction
        if new_idx<0 or new_idx>=len(self.memory_nodes):
            return
        if self.memory_nodes[idx_mem]['key'].lower()=="start" or self.memory_nodes[new_idx]['key'].lower()=="start":
            return
        # Swap cartes
        self.memory_nodes[idx_mem], self.memory_nodes[new_idx] = self.memory_nodes[new_idx], self.memory_nodes[idx_mem]
        self.logical_line = get_logical_line(self.memory_nodes)
        self.upper_line, self.lower_line = associate_numbers(self.memory_nodes, self.logical_line, self.upper_line)
        # Reposition selection
        self.selected_index = self.logical_line.index(node)
        self.draw_editor_line()

    def delete_selected_card(self):
        if self.selected_index is None:
            messagebox.showinfo("Info", "Aucune carte sélectionnée.")
            return
        node_to_delete = self.logical_line[self.selected_index]
        self.memory_nodes = [n for n in self.memory_nodes if n is not node_to_delete]
        self.logical_line = get_logical_line(self.memory_nodes)
        self.upper_line, self.lower_line = associate_numbers(self.memory_nodes, self.logical_line, self.upper_line)
        self.selected_index=None
        self.draw_editor_line()
        messagebox.showinfo("Info", "Carte supprimée.")

    # ---------- interaction éditeur ----------
    def on_editor_click(self, event):
        x = 10
        self.selected_index = None
        for i, node in enumerate(self.logical_line):
            if x <= event.x <= x+CARD_IMG_SIZE[0] and 10 <= event.y <= 10+CARD_IMG_SIZE[1]+40:
                self.selected_index=i
                break
            x += CARD_IMG_SIZE[0]+5
        self.draw_editor_line()

    # ---------- frame update ----------
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            self.frame_counter += 1
            if self.scanning:
                detected = self.detect_cards(frame)
                update_memory(detected, self.memory_nodes, self.frame_counter)
                self.logical_line = get_logical_line(self.memory_nodes)
                self.upper_line, self.lower_line = associate_numbers(self.memory_nodes, self.logical_line, self.upper_line)
            # Draw detection
            for node in self.memory_nodes:
                x1, y1, x2, y2 = node.get('bbox',(node['pos'][0]-20,node['pos'][1]-20,node['pos'][0]+20,node['pos'][1]+20))
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(frame,node['key'],(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            img_pil = img_pil.resize((OCR_WIDTH,int(OCR_WIDTH*frame.shape[0]/frame.shape[1])))
            imgtk = ImageTk.PhotoImage(img_pil)
            self.video_frame.imgtk = imgtk
            self.video_frame.configure(image=imgtk)
            self.draw_editor_line()
            self.draw_sim_grid()
        self.root.after(30,self.update_frame)

    # ---------- détection ----------
    def detect_cards(self, frame):
        detected=[]
        results = model.infer(frame)
        if not results:
            return detected
        preds = results[0].predictions if isinstance(results,list) else results.predictions
        for p in preds:
            conf = getattr(p,"confidence",0)
            if conf<CONF_THRESHOLD: continue
            class_id = getattr(p,"class_id",None)
            if class_id is None:
                cname = getattr(p,"class_name",None)
                if cname:
                    found = None
                    for k,v in CLASS_MAPPING.items():
                        if v.lower()==cname.lower():
                            found=k
                            break
                    class_id=found
                else:
                    continue
            try:
                class_id=int(class_id)
            except Exception:
                continue
            key = CLASS_MAPPING.get(class_id,f"id_{class_id}")
            x = getattr(p,"x",None)
            y = getattr(p,"y",None)
            w = getattr(p,"width",None)
            h = getattr(p,"height",None)
            if None in (x,y,w,h):
                continue
            x1,y1=int(x-w/2),int(y-h/2)
            x2,y2=int(x+w/2),int(y+h/2)
            detected.append({'key':key,'pos':((x1+x2)//2,(y1+y2)//2),'bbox':(x1,y1,x2,y2)})
        return detected

    # ---------- éditeur ----------
    def draw_editor_line(self):
        self.editor_canvas.delete("all")
        self.tk_images.clear()
        x=10
        y=10
        for i,node in enumerate(self.logical_line):
            key=node['key'].lower()
            if key in card_images:
                img=cv2.cvtColor(card_images[key],cv2.COLOR_BGR2RGB)
                im_pil=Image.fromarray(img)
                imgtk=ImageTk.PhotoImage(im_pil)
                self.tk_images.append(imgtk)
                self.editor_canvas.create_image(x,y,image=imgtk,anchor=tk.NW)
            else:
                self.editor_canvas.create_rectangle(x,y,x+CARD_IMG_SIZE[0],y+CARD_IMG_SIZE[1],outline="gray",width=1)
                self.editor_canvas.create_text(x+CARD_IMG_SIZE[0]//2,y+CARD_IMG_SIZE[1]//2,text=node['key'],font=("Arial",10))
            if i<len(self.upper_line) and self.upper_line[i]!='rien':
                self.editor_canvas.create_text(x+10,y-10,text=self.upper_line[i],anchor=tk.NW,font=("Arial",10,"bold"))
            if self.selected_index==i:
                self.editor_canvas.create_rectangle(x-2,y-2,x+CARD_IMG_SIZE[0]+2,y+CARD_IMG_SIZE[1]+2,outline="red",width=3)
            self.editor_canvas.create_text(x,y+CARD_IMG_SIZE[1]+10,text=f"{node['key']}",anchor=tk.NW,font=("Arial",8))
            x+=CARD_IMG_SIZE[0]+5

    # ---------- simulation ----------
    def draw_sim_grid(self):
        self.sim_canvas.delete("all")
        w,h=self.sim_canvas.winfo_width(),self.sim_canvas.winfo_height()
        cell_w,cell_h=w//GRID_SIZE,h//GRID_SIZE
        for i in range(GRID_SIZE+1):
            self.sim_canvas.create_line(0,i*cell_h,w,i*cell_h)
            self.sim_canvas.create_line(i*cell_w,0,i*cell_w,h)
        x0=self.robot_pos[0]*cell_w+cell_w//2
        y0=self.robot_pos[1]*cell_h+cell_h//2
        size=min(cell_w,cell_h)//3
        if self.robot_dir==0: points=[x0,y0-size,x0+size,y0+size,x0-size,y0+size]
        elif self.robot_dir==1: points=[x0+size,y0,x0-size,y0-size,x0-size,y0+size]
        elif self.robot_dir==2: points=[x0,y0+size,x0+size,y0-size,x0-size,y0-size]
        else: points=[x0-size,y0,x0+size,y0-size,x0+size,y0+size]
        self.sim_canvas.create_polygon(points,fill="red")

    def simulate_robot(self):
        for i,node in enumerate(self.logical_line):
            key=node['key']
            repeat=1
            if i<len(self.upper_line) and self.upper_line[i].isdigit():
                repeat=int(self.upper_line[i])
            for _ in range(repeat):
                if key.lower() in ["forward","for"]: self.move_robot(1)
                elif key.lower()=="left": self.robot_dir=(self.robot_dir-1)%4
                elif key.lower()=="right": self.robot_dir=(self.robot_dir+1)%4
            self.draw_sim_grid()

    def move_robot(self, step):
        dx,dy=0,0
        if self.robot_dir==0: dy=-1
        elif self.robot_dir==1: dx=1
        elif self.robot_dir==2: dy=1
        elif self.robot_dir==3: dx=-1
        self.robot_pos[0]=max(0,min(GRID_SIZE-1,self.robot_pos[0]+dx*step))
        self.robot_pos[1]=max(0,min(GRID_SIZE-1,self.robot_pos[1]+dy*step))

    def quit(self):
        self.cap.release()
        self.root.destroy()

# -----------------------
# LANCEMENT
# -----------------------
if __name__=="__main__":
    root=tk.Tk()
    app=App(root)
    root.mainloop()
