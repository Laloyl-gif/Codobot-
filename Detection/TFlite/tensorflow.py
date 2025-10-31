import cv2
import numpy as np
import tensorflow as tf
import math
import os
import tkinter as tk
from tkinter import ttk, simpledialog
from PIL import Image, ImageTk

# -----------------------
# CONFIGURATION
# -----------------------
MODEL_PATH = "mobilenetv2_codobot.h5"
MODEL_IMG_SIZE = 224
CONF_THRESHOLD = 0.4
AREA_THRESHOLD = 0.01
CARD_KEYWORDS = ['3','7','For','Start','Forward','Left','Right']
CARD_IMAGES_PATH = r"C:\Users\laloy\Desktop\Codobot_clean\OCR\cartes"
OCR_WIDTH = 400
CARD_IMG_SIZE = (60,80)
GRID_SIZE = 9
FRAME_INTERVAL = 10  # Intervalle minimal entre cartes du même nom

# -----------------------
# CHARGEMENT DU MODELE
# -----------------------
model = tf.keras.models.load_model(MODEL_PATH)
last_conv_layer_name = None
for layer in reversed(model.layers):
    if len(layer.output_shape) == 4:
        last_conv_layer_name = layer.name
        break
if last_conv_layer_name is None:
    raise RuntimeError("Impossible de trouver une couche conv pour Grad-CAM.")

# -----------------------
# FONCTIONS GRAD-CAM
# -----------------------
def get_gradcam_bboxes(model, img_input, class_idx, area_threshold=AREA_THRESHOLD):
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model([model.inputs],[last_conv_layer.output, model.output])
    img_tensor = tf.convert_to_tensor(img_input, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, class_idx]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    cam = tf.zeros(conv_outputs.shape[:2], dtype=tf.float32)
    for i in range(pooled_grads.shape[0]):
        cam += pooled_grads[i]*conv_outputs[:,:,i]
    cam = tf.maximum(cam,0)
    cam = (cam - tf.reduce_min(cam))/(tf.reduce_max(cam)-tf.reduce_min(cam)+1e-8)
    cam_resized = cv2.resize(cam.numpy(), (MODEL_IMG_SIZE,MODEL_IMG_SIZE))
    _, thresh = cv2.threshold((cam_resized*255).astype(np.uint8),128,255,cv2.THRESH_BINARY)
    contours,_ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    min_area = area_threshold*(MODEL_IMG_SIZE*MODEL_IMG_SIZE)
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x,y,w,h = cv2.boundingRect(c)
        boxes.append((x,y,x+w,y+h))
    return boxes

# -----------------------
# CHARGEMENT IMAGES CARTES
# -----------------------
card_images = {}
for file in os.listdir(CARD_IMAGES_PATH):
    if file.lower().endswith((".jpg",".png",".jpeg")):
        name = os.path.splitext(file)[0].lower()
        img = cv2.imread(os.path.join(CARD_IMAGES_PATH,file))
        if img is not None:
            card_images[name] = cv2.resize(img,CARD_IMG_SIZE)

# -----------------------
# UTILITAIRES
# -----------------------
def distance(p1,p2):
    return math.hypot(p1[0]-p2[0],p1[1]-p2[1])

def update_memory(detected,memory_nodes,frame_counter):
    for card in detected:
        duplicates = [n for n in memory_nodes if n['key']==card['key']]
        found=False
        for dup in duplicates:
            if frame_counter - dup.get('frame',0) < FRAME_INTERVAL:
                found=True
                break
            if distance(card['pos'],dup['pos'])<20:
                dup['pos'] = ((dup['pos'][0]+card['pos'][0])//2,(dup['pos'][1]+card['pos'][1])//2)
                dup['frame'] = frame_counter
                found=True
                break
        if not found:
            card['frame']=frame_counter
            memory_nodes.append(card)

def get_logical_line(memory_nodes):
    memory_nodes.sort(key=lambda x:x['pos'][0])
    return memory_nodes.copy()

def associate_numbers(memory_nodes, logical_line):
    upper_line = ['rien']*len(logical_line)
    lower_line = ['rien']*len(logical_line)
    numbers = [n for n in memory_nodes if n['key'].isdigit()]
    for num in numbers:
        distances = [abs(num["pos"][0]-c["pos"][0]) for c in logical_line if not c["key"].isdigit()]
        if distances:
            idx = np.argmin(distances)
            upper_line[idx] = num["key"]
    for i,node in enumerate(logical_line):
        lower_line[i] = node['key']
    return upper_line, lower_line

# -----------------------
# APPLICATION TKINTER
# -----------------------
class App:
    def __init__(self,root):
        self.root=root
        self.root.title("Codobot Grad-CAM + Simulation")
        self.memory_nodes=[]
        self.frame_counter=0
        self.scanning=False
        self.cap=cv2.VideoCapture(0)
        self.tk_images=[]
        self.logical_line=[]
        self.upper_line=[]
        self.lower_line=[]
        self.selected_index=None
        self.robot_pos=[GRID_SIZE//2,GRID_SIZE//2]
        self.robot_dir=0

        # Widgets
        self.video_frame=tk.Label(root)
        self.video_frame.grid(row=0,column=0,padx=5,pady=5)
        self.sim_canvas=tk.Canvas(root,width=GRID_SIZE*40,height=GRID_SIZE*40,bg="white")
        self.sim_canvas.grid(row=0,column=1,padx=5,pady=5)
        self.editor_canvas=tk.Canvas(root,width=1000,height=120,bg="white")
        self.editor_canvas.grid(row=1,column=0,columnspan=2,padx=5,pady=5)

        btn_frame=tk.Frame(root)
        btn_frame.grid(row=2,column=0,columnspan=2)
        tk.Button(btn_frame,text="Début Scan",command=self.start_scan).pack(side=tk.LEFT)
        tk.Button(btn_frame,text="Fin Scan",command=self.stop_scan).pack(side=tk.LEFT)
        tk.Button(btn_frame,text="Ajouter Carte",command=self.add_card_menu).pack(side=tk.LEFT)
        tk.Button(btn_frame,text="Déplacer Carte",command=self.select_move_card).pack(side=tk.LEFT)
        tk.Button(btn_frame,text="Simulation Robot",command=self.simulate_robot).pack(side=tk.LEFT)
        tk.Button(btn_frame,text="Terminer",command=self.quit).pack(side=tk.LEFT)

        self.editor_canvas.bind("<Button-1>",self.on_editor_click)
        self.root.after(30,self.update_frame)

    def start_scan(self):
        self.scanning=True

    def stop_scan(self):
        self.scanning=False

    def detect_cards(self,frame):
        img_resized=cv2.resize(frame,(MODEL_IMG_SIZE,MODEL_IMG_SIZE))
        img_rgb=cv2.cvtColor(img_resized,cv2.COLOR_BGR2RGB)
        img_input=np.expand_dims(img_rgb/255.0,axis=0).astype(np.float32)
        preds=model(img_input,training=False)[0].numpy()[:len(CARD_KEYWORDS)]
        detected=[]
        for class_idx,conf in enumerate(preds):
            if conf>=CONF_THRESHOLD:
                boxes=get_gradcam_bboxes(model,img_input,class_idx)
                scale_x=frame.shape[1]/MODEL_IMG_SIZE
                scale_y=frame.shape[0]/MODEL_IMG_SIZE
                for x1,y1,x2,y2 in boxes:
                    x1=int(x1*scale_x); y1=int(y1*scale_y)
                    x2=int(x2*scale_x); y2=int(y2*scale_y)
                    detected.append({'key':CARD_KEYWORDS[class_idx],'pos':((x1+x2)//2,(y1+y2)//2),'bbox':(x1,y1,x2,y2)})
        return detected

    def update_frame(self):
        ret,frame=self.cap.read()
        if ret:
            self.frame_counter+=1
            if self.scanning:
                detected=self.detect_cards(frame)
                update_memory(detected,self.memory_nodes,self.frame_counter)
                self.logical_line=get_logical_line(self.memory_nodes)
                self.upper_line,self.lower_line=associate_numbers(self.memory_nodes,self.logical_line)

            # Affichage des cartes détectées
            for node in self.memory_nodes:
                x1,y1,x2,y2=node.get('bbox',(node['pos'][0]-20,node['pos'][1]-20,node['pos'][0]+20,node['pos'][1]+20))
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.circle(frame,node['pos'],3,(0,0,255),-1)
                cv2.putText(frame,f"{node['key']} ({node['pos'][0]},{node['pos'][1]})",(x1,y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)

            frame_rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            img_pil=Image.fromarray(frame_rgb)
            img_pil=img_pil.resize((OCR_WIDTH,int(OCR_WIDTH*frame.shape[0]/frame.shape[1])))
            imgtk=ImageTk.PhotoImage(img_pil)
            self.video_frame.imgtk=imgtk
            self.video_frame.configure(image=imgtk)
            self.draw_editor_line()
            self.draw_sim_grid()
        self.root.after(30,self.update_frame)

    def draw_editor_line(self):
        self.editor_canvas.delete("all")
        self.tk_images.clear()
        x=10; y=50
        for i,node in enumerate(self.logical_line):
            key=node['key'].lower()
            if key in card_images:
                img=cv2.cvtColor(card_images[key],cv2.COLOR_BGR2RGB)
                im_pil=Image.fromarray(img)
                imgtk=ImageTk.PhotoImage(im_pil)
                self.tk_images.append(imgtk)
                self.editor_canvas.create_image(x,y,image=imgtk,anchor=tk.NW)
            if i<len(self.upper_line) and self.upper_line[i]!='rien':
                num_key=self.upper_line[i].lower()
                if num_key in card_images:
                    num_img=cv2.cvtColor(card_images[num_key],cv2.COLOR_BGR2RGB)
                    num_pil=Image.fromarray(num_img)
                    num_tk=ImageTk.PhotoImage(num_pil)
                    self.tk_images.append(num_tk)
                    self.editor_canvas.create_image(x,max(0,y-CARD_IMG_SIZE[1]-5),image=num_tk,anchor=tk.NW)
            if self.selected_index==i:
                self.editor_canvas.create_rectangle(x-2,y-2,x+CARD_IMG_SIZE[0]+2,y+CARD_IMG_SIZE[1]+2,outline="red",width=2)
            x+=CARD_IMG_SIZE[0]+5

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
        points=[]
        if self.robot_dir==0: points=[x0,y0-size,x0+size,y0+size,x0-size,y0+size]
        elif self.robot_dir==1: points=[x0+size,y0,x0-size,y0-size,x0-size,y0+size]
        elif self.robot_dir==2: points=[x0,y0+size,x0+size,y0-size,x0-size,y0-size]
        elif self.robot_dir==3: points=[x0-size,y0,x0+size,y0-size,x0+size,y0+size]
        self.sim_canvas.create_polygon(points,fill="red")

    def add_card_menu(self):
        win=tk.Toplevel(self.root)
        win.title("Ajouter Carte")
        tk.Label(win,text="Carte :").pack()
        var=tk.StringVar(value=CARD_KEYWORDS[0])
        dropdown=ttk.Combobox(win,textvariable=var,values=CARD_KEYWORDS,state="readonly")
        dropdown.pack()
        def add_card():
            key=var.get()
            if key.isdigit():  # Nombre toujours au-dessus
                if self.selected_index is None:
                    tk.messagebox.showwarning("Attention","Sélectionner une carte pour placer le nombre")
                    return
                self.upper_line[self.selected_index]=key
            else:
                x_pos=len(self.logical_line)*CARD_IMG_SIZE[0]
                y_pos=50
                node={'key':key,'pos':(x_pos,y_pos)}
                self.memory_nodes.append(node)
                self.logical_line=get_logical_line(self.memory_nodes)
                self.upper_line,self.lower_line=associate_numbers(self.memory_nodes,self.logical_line)
            self.draw_editor_line()
            win.destroy()
        tk.Button(win,text="Valider",command=add_card).pack()

    def on_editor_click(self,event):
        x=10
        self.selected_index=None
        for i,node in enumerate(self.logical_line):
            if x<=event.x<=x+CARD_IMG_SIZE[0]:
                self.selected_index=i
                break
            x+=CARD_IMG_SIZE[0]+5
        self.draw_editor_line()

    def select_move_card(self):
        if not self.logical_line: return
        win=tk.Toplevel(self.root)
        win.title("Déplacer Carte")
        tk.Label(win,text="Cliquez sur une carte puis utilisez ← → pour déplacer").pack()
        tk.Button(win,text="←",command=self.move_left).pack(side=tk.LEFT)
        tk.Button(win,text="→",command=self.move_right).pack(side=tk.LEFT)

    def move_left(self):
        if self.selected_index is not None and self.selected_index>0:
            i=self.selected_index
            self.logical_line[i],self.logical_line[i-1]=self.logical_line[i-1],self.logical_line[i]
            self.upper_line[i],self.upper_line[i-1]=self.upper_line[i-1],self.upper_line[i]
            self.lower_line[i],self.lower_line[i-1]=self.lower_line[i-1],self.lower_line[i]
            self.selected_index-=1
            self.draw_editor_line()

    def move_right(self):
        if self.selected_index is not None and self.selected_index<len(self.logical_line)-1:
            i=self.selected_index
            self.logical_line[i],self.logical_line[i+1]=self.logical_line[i+1],self.logical_line[i]
            self.upper_line[i],self.upper_line[i+1]=self.upper_line[i+1],self.upper_line[i]
            self.lower_line[i],self.lower_line[i+1]=self.lower_line[i+1],self.lower_line[i]
            self.selected_index+=1
            self.draw_editor_line()

    def simulate_robot(self):
        for i,node in enumerate(self.logical_line):
            key=node['key']
            repeat=int(self.upper_line[i]) if self.upper_line[i].isdigit() else 1
            for _ in range(repeat):
                if key=="Forward": self.move_robot(1)
                elif key=="Back": self.move_robot(-1)
                elif key=="Left": self.robot_dir=(self.robot_dir-1)%4
                elif key=="Right": self.robot_dir=(self.robot_dir+1)%4
        self.draw_sim_grid()

    def move_robot(self,step):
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
