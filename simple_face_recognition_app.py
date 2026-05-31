
"""
Simple Face Recognition GUI

Uses the original FacePipeline and FaceVectorDB classes from capture.py
but replaces the large dashboard with a minimal Tkinter interface.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageTk

from logic import FacePipeline, FaceVectorDB


class SimpleFaceApp(tk.Tk):
    TARGET_EMBEDDINGS = 25

    def __init__(self):
        super().__init__()
        self.title("Simple Face Recognition")
        self.geometry("640x360")
        self.db = FaceVectorDB()
        self.pipeline = None
        self.mode = "idle"
        self.collected_embeddings = []
        self.cap = cv2.VideoCapture(0)
        self.running = True
        self.photo = None
        self._last_recog_time = 0
        self.person_id = None
        self.build_ui()
        threading.Thread(target=self.load_pipeline, daemon=True).start()
        threading.Thread(target=self.camera_loop, daemon=True).start()

    def build_ui(self):
        self.preview = tk.Label(self, bg="black")
        self.preview.pack(pady=10)
        row = ttk.Frame(self)
        row.pack(fill="x", padx=10)
        ttk.Label(row, text="Name").pack(side="left")
        self.name_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.name_var).pack(
            side="left", fill="x", expand=True, padx=5
        )
        btns = ttk.Frame(self)
        btns.pack(pady=10)
        ttk.Button(btns, text="Register", command=self.start_register).pack(side="left", padx=5)
        ttk.Button(btns, text="Recognize", command=self.start_recognize).pack(side="left", padx=5)
        ttk.Button(btns, text="Stop", command=self.stop_mode).pack(side="left", padx=5)
        self.progress = ttk.Progressbar(self, maximum=self.TARGET_EMBEDDINGS)
        self.progress.pack(fill="x", padx=10)
        ttk.Label(self, text="Registered Identities").pack(anchor="w", padx=10)
        self.identity_list = tk.Listbox(self, height=8)
        self.identity_list.pack(fill="both", expand=True, padx=10, pady=5)
        ttk.Button(self, text="Delete Selected", command=self.delete_identity).pack(pady=5)
        self.result_label = ttk.Label(self, text="No match")
        self.result_label.pack(pady=5)
        self.status = ttk.Label(self, text="Loading...")
        self.status.pack(fill="x", padx=10, pady=10)
        self.refresh_identity_list()

    def load_pipeline(self):
        self.pipeline = FacePipeline()
        self.status.config(text="Pipeline Ready")

    def start_register(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Name Required", "Enter a name.")
            return

        self.person_name = name
        self.collected_embeddings = []
        self.progress["value"] = 0
        self.mode = "register"
        self.status.config(text=f"Registering {name}")

    def start_recognize(self):
        self.mode = "recognize"
        self.status.config(text="Recognition Mode")

    def stop_mode(self):
        self.mode = "idle"
        self.status.config(text="Idle")

    def camera_loop(self):
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue

                display = frame.copy()

                if self.pipeline:
                    result = self.pipeline.process_frame(frame)

                    if result and result["box"]:
                        x1, y1, x2, y2 = result["box"]

                        # Bounding box + corners + landmarks (same as before)
                        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        
                        l = 15
                        for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                            cv2.line(display, (cx,cy), (cx+dx*l, cy), (0,255,255), 3)
                            cv2.line(display, (cx,cy), (cx, cy+dy*l), (0,255,255), 3)

                        if result["landmarks"] is not None:
                            for lx, ly in result["landmarks"].astype(int):
                                cv2.circle(display, (lx, ly), 3, (255, 0, 255), -1)

                        emb = result["embedding"]
                        if emb is not None:
                            if self.mode == "register":
                                self.collect_embedding(emb)
                            elif self.mode == "recognize":
                                self.recognize_embedding(emb)

                # === OPTIMIZED DISPLAY ===
                rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb).resize((640, 420))   # Smaller + consistent size

                self.photo = ImageTk.PhotoImage(img)

                self.preview.after(0, self._update_image, self.photo)

                time.sleep(0.033)   # ~30 FPS - much smoother
                
    def _update_image(self, photo):
        """Safe image update"""
        self.preview.configure(image=photo)

    def collect_embedding(self, emb):
        if len(self.collected_embeddings) >= self.TARGET_EMBEDDINGS:
            return
        self.collected_embeddings.append(emb)
        n = len(self.collected_embeddings)
        self.progress.after(0, lambda: self.progress.configure(value=n))
        if n >= self.TARGET_EMBEDDINGS:
            embeddings = np.stack(self.collected_embeddings, axis=0)
            norms = (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
            embeddings = embeddings / norms
            added, pid = self.db.add_embeddings(self.person_name, embeddings)
            self.mode = "idle"
            self.after(0, lambda: messagebox.showinfo("Registration Complete", f"{self.person_name}\n"
                    f"ID: {pid}\n"
                    f"Embeddings: {added}"))
            self.after(0, self.refresh_identity_list)
            self.progress.after(0, lambda: self.progress.configure(value=0))
            self.collected_embeddings=[]

    def recognize_embedding(self, emb):
        now=time.time()
        # throttle recognition
        if now-self._last_recog_time<0.5:
            return
        self._last_recog_time=now
        matches=self.db.search(emb, top_k=3, threshold=0.35)
        if matches:
            name,pid,score=matches[0]
            txt=(
                f"{name}\n"
                f"{pid}\n"
                f"Score:{score:.3f}")
        else:
            txt="UNKNOWN"
        self.result_label.after(0, lambda t=txt: self.result_label.config(text=t))

    def refresh_identity_list(self):
        self.identity_list.delete(0, "end")
        for item in self.db.list_identities():
            self.identity_list.insert("end", f"{item['name']} [{item['person_id']}]")

    def delete_identity(self):
        sel=self.identity_list.curselection()
        if not sel:
            return
        item=self.identity_list.get(sel[0])
        name=item.split("[")[0].strip()
        confirm=messagebox.askyesno("Delete", f"Delete {name} ?")
        if confirm:
            self.db.delete_identity(name)
            self.refresh_identity_list()
            self.result_label.config(text="Deleted")

    def on_close(self):
        self.running=False
        if self.cap:
            self.cap.release()

        if (self.pipeline and self.pipeline.face_landmarker):
            self.pipeline.face_landmarker.close()
        self.destroy()


if __name__ == "__main__":
    app = SimpleFaceApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
