import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageOps, ImageEnhance
import numpy as np
import os
import math

# Optional recommended libraries for fast/advanced processing
try:
    from scipy import ndimage
except Exception:
    ndimage = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# Path to example image (placeholder/if present)
EXAMPLE_IMAGE = '/mnt/data/a75484a7-de9a-4b56-9f41-80249f64afd2.png'

# ---------------- Helpers ----------------

def pil_to_np(img):
    return np.array(img)


def np_to_pil(arr):
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(arr)


def ensure_rgb(img):
    if img.mode not in ('RGB','RGBA'):
        return img.convert('RGB')
    return img


def ensure_gray(img):
    if img.mode != 'L':
        return img.convert('L')
    return img


def clamp(arr):
    return np.clip(arr, 0, 255).astype(np.uint8)

# Helper function for naive 2D convolution (fallback for scipy)
def _conv2d(channel, kernel):
    kh,kw = kernel.shape; ph,pw = kh//2, kw//2
    h,w = channel.shape; padded = np.pad(channel, ((ph,ph),(pw,pw)), mode='reflect')
    out = np.zeros_like(channel, dtype=float)
    for i in range(h):
        for j in range(w): out[i,j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return out

# Slider dialog for numeric input
class SliderDialog(tk.Toplevel):
    def __init__(self, master, title, from_, to_, step=1, initial=None, label=None):
        super().__init__(master)
        self.value = None
        self.title(title)
        self.resizable(False, False)
        if label:
            tk.Label(self, text=label).pack(padx=10, pady=(10,0))
        self.scale = tk.Scale(self, from_=from_, to=to_, orient='horizontal', resolution=step, length=360)
        if initial is not None:
            self.scale.set(initial)
        self.scale.pack(padx=10, pady=10)
        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=(0,10))
        tk.Button(btn_frame, text='OK', width=10, command=self.on_ok).pack(side='left', padx=5)
        tk.Button(btn_frame, text='Cancel', width=10, command=self.on_cancel).pack(side='left', padx=5)
        self.transient(master)
        self.grab_set()
        self.wait_window(self)

    def on_ok(self):
        self.value = self.scale.get()
        self.destroy()

    def on_cancel(self):
        self.value = None
        self.destroy()

# ---------------- Main App ----------------
class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Aplikasi Pengolahan Citra Digital - Copyrigth © ImagiTech (2025)')
        self.root.geometry('1200x800')

        self.orig = None
        self.img = None
        self.current_disp = None
        self.tkimg = None
        self.save_path = None

        self.undo_stack = []
        self.redo_stack = []

        # crop controls
        self.crop_mode = False
        self.crop_start = None
        self.crop_rect = None

        self.build_ui()
        # try example
        if os.path.exists(EXAMPLE_IMAGE):
            try:
                self.orig = Image.open(EXAMPLE_IMAGE).convert('RGB')
                self.img = self.orig.copy(); self.redraw(); self.status.config(text=f'Loaded example {os.path.basename(EXAMPLE_IMAGE)}')
            except Exception:
                pass

    def build_ui(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File
        filem = tk.Menu(menubar, tearoff=0)
        filem.add_command(label='Open...', command=self.open_image)
        filem.add_command(label='Save', command=self.save_image)
        filem.add_command(label='Save As...', command=self.save_image_as)
        filem.add_separator()
        filem.add_command(label='Exit', command=self.root.quit)
        menubar.add_cascade(label='File', menu=filem)

        # Basic Ops
        basicm = tk.Menu(menubar, tearoff=0)
        basicm.add_command(label='Negative', command=self.op_negative)

        arithm = tk.Menu(basicm, tearoff=0)
        arithm.add_command(label='Add (scalar)', command=lambda: self.arith_scalar('add'))
        arithm.add_command(label='Subtract (scalar)', command=lambda: self.arith_scalar('sub'))
        arithm.add_command(label='Multiply (scalar)', command=lambda: self.arith_scalar('mul'))
        arithm.add_command(label='Divide (scalar)', command=lambda: self.arith_scalar('div'))
        arithm.add_separator()
        arithm.add_command(label='Add (image)', command=lambda: self.arith_image('add'))
        arithm.add_command(label='Subtract (image)', command=lambda: self.arith_image('sub'))
        arithm.add_command(label='Multiply (image)', command=lambda: self.arith_image('mul'))
        arithm.add_command(label='Divide (image)', command=lambda: self.arith_image('div'))
        basicm.add_cascade(label='Arithmetic', menu=arithm)

        boolm = tk.Menu(basicm, tearoff=0)
        boolm.add_command(label='NOT', command=self.op_not)
        boolm.add_command(label='AND (image)', command=lambda: self.op_bitwise('and'))
        boolm.add_command(label='OR (image)', command=lambda: self.op_bitwise('or'))
        boolm.add_command(label='XOR (image)', command=lambda: self.op_bitwise('xor'))
        basicm.add_cascade(label='Boolean', menu=boolm)

        geom = tk.Menu(basicm, tearoff=0)
        geom.add_command(label='Translation', command=self.dialog_translate)
        geom.add_command(label='Rotation', command=self.dialog_rotate)
        geom.add_command(label='Zooming', command=self.dialog_zoom)
        geom.add_command(label='Flipping', command=self.dialog_flip)
        geom.add_command(label='Cropping (interactive)', command=self.enable_crop_mode)
        basicm.add_cascade(label='Geometrics', menu=geom)

        basicm.add_command(label='Thresholding (slider)', command=self.dialog_threshold)
        basicm.add_command(label='Thresholding (Otsu)', command=self.op_otsu)
        basicm.add_command(label='Convolution', command=self.dialog_conv)
        basicm.add_command(label='Fourier Transform', command=self.show_fourier)
        basicm.add_cascade(label='Colouring', menu=self._colour_menu())
        menubar.add_cascade(label='Basic Ops', menu=basicm)

        # Enhancement
        enh = tk.Menu(menubar, tearoff=0)
        enh.add_command(label='Brightness', command=self.dialog_brightness)
        enh.add_command(label='Contrast', command=self.dialog_contrast)
        enh.add_command(label='Histogram Equalization', command=self.op_hist_eq)
        smoothm = tk.Menu(enh, tearoff=0)
        smoothm.add_command(label='Spatial Domain (LPF/Median)', command=self.dialog_smooth_spatial)
        smoothm.add_command(label='Frequency Domain (ILPF/BLPF)', command=self.dialog_smooth_freq)
        enh.add_cascade(label='Smoothing', menu=smoothm)
        sharpm = tk.Menu(enh, tearoff=0)
        sharpm.add_command(label='Spatial Domain (Highboost)', command=self.op_sharpen_spatial)
        sharpm.add_command(label='Frequency Domain (IHPF/BHPF)', command=self.dialog_sharpen_freq)
        enh.add_cascade(label='Sharpening', menu=sharpm)
        enh.add_separator()
        enh.add_command(label='Geometric Correction (Affine)', command=self.dialog_geometric_correction)
        menubar.add_cascade(label='Enhancement', menu=enh)

        # Noise
        noisem = tk.Menu(menubar, tearoff=0)
        noisem.add_command(label='Gaussian', command=lambda: self.dialog_add_noise('gaussian'))
        noisem.add_command(label='Rayleigh', command=lambda: self.dialog_add_noise('rayleigh'))
        noisem.add_command(label='Erlang (Gamma)', command=lambda: self.dialog_add_noise('erlang'))
        noisem.add_command(label='Exponential', command=lambda: self.dialog_add_noise('exponential'))
        noisem.add_command(label='Uniform', command=lambda: self.dialog_add_noise('uniform'))
        noisem.add_command(label='Impulse (salt & pepper)', command=lambda: self.dialog_add_noise('impulse'))
        menubar.add_cascade(label='Noise', menu=noisem)

        # Edge Detection
        edgem = tk.Menu(menubar, tearoff=0)
        edgem.add_command(label='Sobel', command=self.op_sobel)
        edgem.add_command(label='Prewitt', command=self.op_prewitt)
        edgem.add_command(label='Roberts', command=self.op_roberts)
        edgem.add_command(label='Laplacian', command=self.op_laplacian)
        edgem.add_command(label='LoG', command=self.op_log)
        edgem.add_command(label='Canny', command=self.op_canny) # FUNGSI DIPERBAIKI
        edgem.add_command(label='Compass (Kirsch)', command=self.op_kirsch)
        menubar.add_cascade(label='Edge Detection', menu=edgem)

        # Segmentation
        segm = tk.Menu(menubar, tearoff=0)
        segm.add_command(label='Thresholding', command=self.dialog_threshold)
        segm.add_command(label='Region Growing', command=self.dialog_region_growing)
        segm.add_command(label='Watershed', command=self.op_watershed) # FUNGSI DIPERBAIKI
        menubar.add_cascade(label='Segmentation', menu=segm)

        # About
        aboutm = tk.Menu(menubar, tearoff=0)
        aboutm.add_command(label='Info', command=self.show_about)
        aboutm.add_separator()
        aboutm.add_command(label='Tutorial: GitHub', command=lambda: self.open_link('https://github.com/rayhanzrmn/aplikasi_pcd'))
        aboutm.add_command(label='Tutorial: YouTube', command=lambda: self.open_link('https://youtu.be/cRmwNeMaFYQ'))
        menubar.add_cascade(label='About', menu=aboutm)

        # Toolbar
        toolbar = tk.Frame(self.root, bd=1, relief='raised')
        toolbar.pack(side='top', fill='x')
        ttk.Button(toolbar, text='Open', command=self.open_image).pack(side='left')
        ttk.Button(toolbar, text='Save', command=self.save_image).pack(side='left')
        ttk.Button(toolbar, text='Undo', command=self.undo).pack(side='left')
        ttk.Button(toolbar, text='Redo', command=self.redo).pack(side='left')

        # Display Frame with two canvases
        self.display_frame = tk.Frame(self.root)
        self.display_frame.pack(fill='both', expand=True)

        # Original Image Side
        self.orig_frame = tk.Frame(self.display_frame)
        self.orig_frame.pack(side='left', fill='both', expand=True)
        self.label_orig = tk.Label(self.orig_frame, text='Original', bg='#333', fg='white')
        self.label_orig.pack(side='top', fill='x')
        self.canvas_orig = tk.Canvas(self.orig_frame, bg='#222')
        self.canvas_orig.pack(fill='both', expand=True)

        # Result Image Side
        self.result_frame = tk.Frame(self.display_frame)
        self.result_frame.pack(side='left', fill='both', expand=True)
        self.label_result = tk.Label(self.result_frame, text='Result', bg='#333', fg='white')
        self.label_result.pack(side='top', fill='x')
        self.canvas_result = tk.Canvas(self.result_frame, bg='#222')
        self.canvas_result.pack(fill='both', expand=True)
        self.canvas_result.bind('<Configure>', lambda e: self.redraw())
        self.canvas_result.bind('<ButtonPress-1>', self.on_mouse_down)
        self.canvas_result.bind('<B1-Motion>', self.on_mouse_drag)
        self.canvas_result.bind('<ButtonRelease-1>', self.on_mouse_up)
        self.canvas_result.bind('<Motion>', self.on_mouse_move)

        # status
        self.status = tk.Label(self.root, text='Ready', anchor='w')
        self.status.pack(side='bottom', fill='x')

    def _colour_menu(self):
        colm = tk.Menu(self.root, tearoff=0)
        colm.add_command(label='Binary', command=self.op_binary)
        colm.add_command(label='Grayscale', command=self.op_grayscale)
        colm.add_command(label='RGB', command=lambda: self.convert_mode('RGB'))
        colm.add_command(label='HSV', command=self.visualize_hsv)
        colm.add_command(label='CMY', command=self.visualize_cmy)
        colm.add_command(label='YUV', command=self.visualize_yuv)
        colm.add_command(label='YIQ', command=self.visualize_yiq)
        colm.add_command(label='Pseudo', command=self.op_pseudo)
        return colm

    # ---------- File ops ----------
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images','*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff')])
        if not path: return
        self.orig = Image.open(path).convert('RGB')
        self.img = self.orig.copy(); self.save_path = path
        self.undo_stack.clear(); self.redo_stack.clear()
        self.redraw(); self.status.config(text=f'Loaded {os.path.basename(path)}')

    def save_image(self):
        if self.img is None: return
        if self.save_path:
            self.img.save(self.save_path)
            self.status.config(text=f'Saved {os.path.basename(self.save_path)}')
        else:
            self.save_image_as()

    def save_image_as(self):
        if self.img is None: return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG','*.png'),('JPEG','*.jpg')])
        if not path: return
        self.save_path = path; self.img.save(path); self.status.config(text=f'Saved {os.path.basename(path)}')

    # --- UNDO/REDO FIX ---
    def push_undo(self):
        if self.img is not None:
            self.undo_stack.append(self.img.copy())
            if len(self.undo_stack) > 30: self.undo_stack.pop(0)
            self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack: messagebox.showinfo('Info','Nothing to undo'); return
        self.redo_stack.append(self.img.copy()) 
        self.img = self.undo_stack.pop(); self.redraw(); self.status.config(text='Undo')

    def redo(self):
        if not self.redo_stack: messagebox.showinfo('Info','Nothing to redo'); return
        self.undo_stack.append(self.img.copy());
        if len(self.undo_stack) > 30: self.undo_stack.pop(0) 
        self.img = self.redo_stack.pop(); 
        self.redraw(); self.status.config(text='Redo')
    # ---------------------

    # ---------- Display ----------
    def redraw(self):
        # Clear both canvases
        self.canvas_orig.delete('all')
        self.canvas_result.delete('all')

        # Display original image on left canvas
        if self.orig is not None:
            cw_orig = max(1, self.canvas_orig.winfo_width()); ch_orig = max(1, self.canvas_orig.winfo_height())
            disp_orig = self.orig.copy(); disp_orig.thumbnail((cw_orig-10, ch_orig-10), Image.LANCZOS)
            self.tkimg_orig = ImageTk.PhotoImage(disp_orig)
            self.canvas_orig.create_image(cw_orig//2, ch_orig//2, image=self.tkimg_orig, anchor='center', tags='IMG_ORIG')

        # Display result image on right canvas
        if self.img is not None:
            cw_result = max(1, self.canvas_result.winfo_width()); ch_result = max(1, self.canvas_result.winfo_height())
            disp_result = self.img.copy(); disp_result.thumbnail((cw_result-10, ch_result-10), Image.LANCZOS)
            self.current_disp = disp_result
            self.tkimg_result = ImageTk.PhotoImage(disp_result)
            self.canvas_result.create_image(cw_result//2, ch_result//2, image=self.tkimg_result, anchor='center', tags='IMG_RESULT')

    # ---------- Mouse / interactive crop / pixel inspector ----------
    def enable_crop_mode(self):
        if self.img is None: return
        self.crop_mode = True; self.status.config(text='Crop mode: drag to select area')

    def on_mouse_down(self, event):
        if not self.crop_mode: return
        self.crop_start = (event.x, event.y)
        if self.crop_rect: self.canvas_result.delete(self.crop_rect); self.crop_rect = None

    def on_mouse_drag(self, event):
        if not self.crop_mode or not self.crop_start: return
        x0,y0 = self.crop_start; x1,y1 = event.x, event.y
        if self.crop_rect: self.canvas_result.delete(self.crop_rect)
        self.crop_rect = self.canvas_result.create_rectangle(x0,y0,x1,y1, outline='red', width=2, stipple='gray25')

    def on_mouse_up(self, event):
        if not self.crop_mode or not self.crop_start: return
        x0,y0 = self.crop_start; x1,y1 = event.x, event.y
        if abs(x1-x0)<5 or abs(y1-y0)<5:
            if self.crop_rect: self.canvas_result.delete(self.crop_rect); self.crop_rect=None
            self.crop_mode=False; self.status.config(text='Crop cancelled (too small)'); return
        img_w,img_h = self.img.size; cw,ch = self.canvas_result.winfo_width(), self.canvas_result.winfo_height()
        disp = self.current_disp; dw,dh = disp.size
        off_x = (cw - dw)//2; off_y = (ch - dh)//2
        rx0 = int((x0 - off_x) * img_w / dw); ry0 = int((y0 - off_y) * img_h / dh)
        rx1 = int((x1 - off_x) * img_w / dw); ry1 = int((y1 - off_y) * img_h / dh)
        rx0,rx1 = max(0,min(rx0,rx1)), min(img_w, max(rx0,rx1))
        ry0,ry1 = max(0,min(ry0,ry1)), min(img_h, max(ry0,ry1))
        self.push_undo(); self.img = self.img.crop((rx0,ry0,rx1,ry1)); self.crop_mode=False
        if self.crop_rect: self.canvas_result.delete(self.crop_rect); self.crop_rect=None
        self.redraw(); self.status.config(text=f'Cropped to ({rx0},{ry0})-({rx1},{ry1})')

    def on_mouse_move(self, event):
        # show pixel info only (no small preview)
        self.canvas_result.delete('pixel_info')
        if self.img is None or not hasattr(self,'current_disp'): return
        cw,ch = self.canvas_result.winfo_width(), self.canvas_result.winfo_height()
        disp = self.current_disp; dw,dh = disp.size
        off_x = (cw - dw)//2; off_y = (ch - dh)//2
        x = event.x - off_x; y = event.y - off_y
        if x<0 or y<0 or x>=dw or y>=dh: return
        img_w,img_h = self.img.size
        px = int(x * img_w / dw); py = int(y * img_h / dh)
        try: val = self.img.getpixel((px,py))
        except Exception: val = None
        if val is not None:
            self.canvas_result.create_text(event.x+12, event.y+12, text=str(val), fill='white', anchor='nw', tag='pixel_info')

    # ---------- Basic Ops implementations ----------
    def op_negative(self):
        if self.img is None: return
        self.push_undo(); arr = pil_to_np(self.img); out = 255 - arr; self.img = np_to_pil(out); self.redraw(); self.status.config(text='Negative')

    # Arithmetic scalar
    def arith_scalar(self, op):
        if self.img is None: return
        dlg = SliderDialog(self.root, f'{op} scalar', -255, 255, step=1, initial=0, label='Use slider').value
        if dlg is None: return
        v = dlg
        self.push_undo(); a = pil_to_np(self.img).astype(float)
        if op=='add': out = a + v
        elif op=='sub': out = a - v
        elif op=='mul': out = a * v
        elif op=='div': out = a / (v if v!=0 else 1e-9)
        else: return
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text=f'Arithmetic {op} scalar {v}')

    # Arithmetic image
    def arith_image(self, op):
        if self.img is None: return
        path = filedialog.askopenfilename(filetypes=[('Images','*.png;*.jpg;*.bmp')])
        if not path: return
        other = Image.open(path).convert('RGB').resize(self.img.size)
        a = pil_to_np(self.img).astype(float); b = pil_to_np(other).astype(float)
        self.push_undo()
        if op=='add': out = a + b
        elif op=='sub': out = a - b
        elif op=='mul': out = a * b / 255.0
        elif op=='div': out = a / (b + 1e-9)
        else: return
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text=f'Arithmetic {op} with image')

    # Boolean
    def op_not(self):
        if self.img is None: return
        self.push_undo(); out = np.bitwise_not(pil_to_np(self.img)); self.img = np_to_pil(out); self.redraw(); self.status.config(text='NOT')

    def op_bitwise(self, op):
        if self.img is None: return
        path = filedialog.askopenfilename(filetypes=[('Images','*.png;*.jpg;*.bmp')])
        if not path: return
        other = Image.open(path).convert('RGB').resize(self.img.size)
        a = pil_to_np(self.img).astype(np.uint8); b = pil_to_np(other).astype(np.uint8)
        if op=='and': out = np.bitwise_and(a,b)
        elif op=='or': out = np.bitwise_or(a,b)
        elif op=='xor': out = np.bitwise_xor(a,b)
        else: return
        self.push_undo(); self.img = np_to_pil(out); self.redraw(); self.status.config(text=f'BITWISE {op.upper()}')

    # Geometrics
    def dialog_translate(self):
        if self.img is None: return
        dx = SliderDialog(self.root, 'dx (px)', -1000, 1000, step=1, initial=0, label='Horizontal shift').value
        if dx is None: return
        dy = SliderDialog(self.root, 'dy (px)', -1000, 1000, step=1, initial=0, label='Vertical shift').value
        if dy is None: return
        self.push_undo(); w,h = self.img.size; new = Image.new(self.img.mode, (w,h)); new.paste(self.img, (dx,dy)); self.img=new; self.redraw(); self.status.config(text=f'Translated ({dx},{dy})')

    def dialog_rotate(self):
        if self.img is None: return
        ang = SliderDialog(self.root, 'Rotate (deg)', -360, 360, step=1, initial=0, label='Clockwise degrees').value
        if ang is None: return
        self.push_undo(); self.img = self.img.rotate(-ang, expand=True); self.redraw(); self.status.config(text=f'Rotated {ang}°')

    def dialog_zoom(self):
        if self.img is None: return
        pct = SliderDialog(self.root, 'Zoom %', 10, 500, step=1, initial=100, label='100 = original').value
        if pct is None: return
        factor = pct/100.0
        self.push_undo(); w,h = self.img.size; self.img = self.img.resize((max(1,int(w*factor)), max(1,int(h*factor))), Image.LANCZOS); self.redraw(); self.status.config(text=f'Zoom x{factor:.2f}')

    def dialog_flip(self):
        if self.img is None: return
        choice = messagebox.askquestion('Flip','Flip horizontally? (No = vertically)')
        self.push_undo()
        if choice=='yes': self.img = ImageOps.mirror(self.img); self.redraw(); self.status.config(text='Flipped Horizontal')
        else: self.img = ImageOps.flip(self.img); self.redraw(); self.status.config(text='Flipped Vertical')

    # Thresholding
    def dialog_threshold(self):
        if self.img is None: return
        val = SliderDialog(self.root, 'Threshold', 0, 255, step=1, initial=128, label='Move slider then OK').value
        if val is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g); out = (arr>=val).astype(np.uint8)*255; self.img = Image.fromarray(out); self.redraw(); self.status.config(text=f'Threshold {val}')

    def op_otsu(self):
        if self.img is None: return
        g = ensure_gray(self.img); arr = pil_to_np(g)
        hist,_ = np.histogram(arr.flatten(), bins=256, range=(0,256))
        total = arr.size
        sum_all = np.dot(np.arange(256), hist)
        weight_bg = 0; sum_bg = 0; var_max = 0; thresh = 0
        for t in range(256):
            weight_bg += hist[t]
            if weight_bg==0: continue
            weight_fg = total - weight_bg
            if weight_fg==0: break
            sum_bg += t*hist[t]
            mean_bg = sum_bg/weight_bg
            mean_fg = (sum_all - sum_bg)/weight_fg
            var_between = weight_bg*weight_fg*(mean_bg-mean_fg)**2
            if var_between > var_max:
                var_max = var_between; thresh = t
        self.push_undo(); out = (arr>=thresh).astype(np.uint8)*255; self.img = Image.fromarray(out); self.redraw(); self.status.config(text=f'Otsu threshold {thresh}')

    # --- CONVOLUTION FIX ---
    def dialog_conv(self):
        if self.img is None: return
        s = tk.simpledialog.askstring('Kernel','Enter kernel rows separated by ; e.g. 1,1,1;1,1,1;1,1,1')
        if not s: return
        try:
            rows = [r.strip() for r in s.split(';') if r.strip()]
            kernel = np.array([[float(x.strip()) for x in r.split(',')] for r in rows], dtype=float)
            # Perbaikan: Menghapus normalisasi otomatis. 
        except Exception as e:
            messagebox.showerror('Error', f'Kernel parse failed: {e}'); return
        self.push_undo(); arr = pil_to_np(self.img).astype(float)
        out = self.apply_conv(arr, kernel)
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text=f'Applied convolution {kernel.shape}')

    def apply_conv(self, arr, kernel):
        if ndimage is not None:
            if arr.ndim==2: return ndimage.convolve(arr, kernel, mode='reflect')
            out = np.zeros_like(arr, dtype=float)
            for c in range(arr.shape[2]): out[...,c] = ndimage.convolve(arr[...,c], kernel, mode='reflect')
            return out
        # naive fallback
        if arr.ndim==2: return _conv2d(arr, kernel)
        out = np.zeros_like(arr, dtype=float)
        for c in range(arr.shape[2]): out[...,c] = _conv2d(arr[...,c], kernel)
        return out
    # -----------------------

    # Fourier and frequency filters (ILPF, BLPF, IHPF, BHPF)
    def show_fourier(self):
        if self.img is None: return
        g = ensure_gray(self.img); arr = pil_to_np(g).astype(float)
        f = np.fft.fft2(arr); fshift = np.fft.fftshift(f)
        mag = np.log1p(np.abs(fshift))
        mag = 255*(mag - mag.min())/(mag.ptp()+1e-9)
        mag_img = Image.fromarray(mag.astype(np.uint8))
        w = tk.Toplevel(self.root); w.title('Fourier Magnitude')
        disp = ImageTk.PhotoImage(mag_img.resize((512,512), Image.LANCZOS)); tk.Label(w, image=disp).pack(); w.image = disp
        self.status.config(text='Displayed Fourier magnitude')

    def freq_lowpass_ilpf(self):
        if self.img is None: return
        r = SliderDialog(self.root, 'ILPF radius', 1, 500, step=1, initial=30).value
        if r is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g).astype(float)
        rows,cols = arr.shape; crow,ccol = rows//2, cols//2
        f = np.fft.fft2(arr); fshift = np.fft.fftshift(f)
        y,x = np.ogrid[:rows,:cols]; mask = (y-crow)**2 + (x-ccol)**2 <= r*r
        fshift[~mask] = 0
        img_back = np.fft.ifft2(np.fft.ifftshift(fshift)); img_back = np.abs(img_back)
        self.img = Image.fromarray(clamp(img_back)); self.redraw(); self.status.config(text=f'ILPF r={r}')

    def freq_lowpass_butterworth(self):
        if self.img is None: return
        r = SliderDialog(self.root, 'BHPF cutoff', 1, 500, step=1, initial=30).value
        n = SliderDialog(self.root, 'Order n', 1, 8, step=1, initial=2).value
        if r is None or n is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g).astype(float)
        rows,cols = arr.shape; crow,ccol = rows//2, cols//2
        f = np.fft.fft2(arr); fshift = np.fft.fftshift(f)
        y,x = np.ogrid[:rows,:cols]; D = np.sqrt((y-crow)**2 + (x-ccol)**2)
        H = 1 / (1 + (D / (r+1e-9))**(2*n))
        fshift = fshift * H
        img_back = np.fft.ifft2(np.fft.ifftshift(fshift)); img_back = np.abs(img_back)
        self.img = Image.fromarray(clamp(img_back)); self.redraw(); self.status.config(text=f'Butterworth LPF r={r} n={n}')

    def freq_highpass_ideal(self):
        if self.img is None: return
        r = SliderDialog(self.root, 'IHPF radius', 1, 500, step=1, initial=20).value
        if r is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g).astype(float)
        rows,cols = arr.shape; crow,ccol = rows//2, cols//2
        f = np.fft.fft2(arr); fshift = np.fft.fftshift(f)
        y,x = np.ogrid[:rows,:cols]; mask = (y-crow)**2 + (x-ccol)**2 > r*r
        fshift[~mask] = 0
        img_back = np.fft.ifft2(np.fft.ifftshift(fshift)); img_back = np.abs(img_back)
        self.img = Image.fromarray(clamp(img_back)); self.redraw(); self.status.config(text=f'IHPF r={r}')

    def freq_highpass_butterworth(self):
        if self.img is None: return
        r = SliderDialog(self.root, 'BHPF cutoff', 1, 500, step=1, initial=20).value
        n = SliderDialog(self.root, 'Order n', 1, 8, step=1, initial=2).value
        if r is None or n is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g).astype(float)
        rows,cols = arr.shape; crow,ccol = rows//2, cols//2
        f = np.fft.fft2(arr); fshift = np.fft.fftshift(f)
        y,x = np.ogrid[:rows,:cols]; D = np.sqrt((y-crow)**2 + (x-ccol)**2)
        H = 1 / (1 + (r / (D+1e-9))**(2*n))
        fshift = fshift * H
        img_back = np.fft.ifft2(np.fft.ifftshift(fshift)); img_back = np.abs(img_back)
        self.img = Image.fromarray(clamp(img_back)); self.redraw(); self.status.config(text=f'Butterworth HPF r={r} n={n}')

    # Colouring and visualization
    def op_binary(self):
        if self.img is None: return
        self.push_undo(); g = ensure_gray(self.img); arr = pil_to_np(g); th = arr.mean(); out = (arr>=th).astype(np.uint8)*255; self.img = Image.fromarray(out); self.redraw(); self.status.config(text='Binary')

    def op_grayscale(self):
        if self.img is None: return
        self.push_undo(); self.img = ensure_gray(self.img); self.redraw(); self.status.config(text='Grayscale')

    def convert_mode(self, mode):
        if self.img is None: return
        self.push_undo(); self.img = self.img.convert(mode); self.redraw(); self.status.config(text=f'Converted to {mode}')

    def visualize_hsv(self):
        if self.img is None: return
        self.push_undo(); arr = pil_to_np(self.img.convert('RGB')).astype(float)/255.0
        import colorsys
        out = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                r,g,b = arr[i,j]
                h,s,v = colorsys.rgb_to_hsv(r,g,b)
                out[i,j] = [h*255, s*255, v*255]
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='HSV visualized')

    def visualize_cmy(self):
        if self.img is None: return
        self.push_undo(); arr = pil_to_np(self.img.convert('RGB')).astype(float)
        out = 255 - arr
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='CMY visualized')

    def visualize_yuv(self):
        if self.img is None: return
        self.push_undo(); arr = pil_to_np(self.img.convert('RGB')).astype(float)
        R,G,B = arr[...,0],arr[...,1],arr[...,2]
        Y = 0.299*R + 0.587*G + 0.114*B
        U = -0.14713*R -0.28886*G +0.436*B
        V = 0.615*R -0.51499*G -0.10001*B
        out = np.stack([Y, U+128, V+128], axis=-1)
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='YUV visualized')

    def visualize_yiq(self):
        if self.img is None: return
        self.push_undo(); arr = pil_to_np(self.img.convert('RGB')).astype(float)
        R,G,B = arr[...,0],arr[...,1],arr[...,2]
        Y = 0.299*R + 0.587*G + 0.114*B
        I = 0.596*R -0.274*G -0.322*B
        Q = 0.211*R -0.523*G +0.312*B
        out = np.stack([Y, I+128, Q+128], axis=-1)
        self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='YIQ visualized')

    def op_pseudo(self):
        if self.img is None or plt is None: messagebox.showinfo('Info','Matplotlib required'); return
        g = ensure_gray(self.img); arr = pil_to_np(g)
        plt.figure(); plt.imshow(arr, cmap='viridis'); plt.axis('off'); plt.show(); self.status.config(text='Pseudo color displayed')

    # Enhancement
    def dialog_brightness(self):
        if self.img is None: return
        v = SliderDialog(self.root, 'Brightness x100%', 10, 300, step=1, initial=100, label='100=original').value
        if v is None: return
        f = v/100.0; self.push_undo(); enhancer = ImageEnhance.Brightness(self.img); self.img = enhancer.enhance(f); self.redraw(); self.status.config(text=f'Brightness x{f:.2f}')

    def dialog_contrast(self):
        if self.img is None: return
        v = SliderDialog(self.root, 'Contrast x100%', 10, 300, step=1, initial=100, label='100=original').value
        if v is None: return
        f = v/100.0; self.push_undo(); enhancer = ImageEnhance.Contrast(self.img); self.img = enhancer.enhance(f); self.redraw(); self.status.config(text=f'Contrast x{f:.2f}')

    def op_hist_eq(self):
        if self.img is None: return
        self.push_undo(); g = ensure_gray(self.img); a = pil_to_np(g)
        hist,_ = np.histogram(a.flatten(),256,[0,256]); cdf = hist.cumsum(); cdf_norm = 255 * cdf / cdf[-1]
        out = cdf_norm[a]
        self.img = Image.fromarray(out.astype(np.uint8)); self.redraw(); self.status.config(text='Histogram equalization')

    def dialog_smooth_spatial(self):
        if self.img is None: return
        k = SliderDialog(self.root, 'Kernel size (odd)', 1, 25, step=2, initial=3, label='Odd kernel size').value
        if k is None: return
        kernel = np.ones((k,k), dtype=float)/(k*k)
        self.push_undo(); out = self.apply_conv(pil_to_np(self.img), kernel); self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text=f'Spatial smoothing k={k}')

    def dialog_smooth_freq(self):
        if self.img is None: return
        choice = messagebox.askquestion('Lowpass','Use Ideal LPF? (Yes) or Butterworth? (No)')
        if choice=='yes': self.freq_lowpass_ilpf()
        else: self.freq_lowpass_butterworth()

    def op_sharpen_spatial(self):
        if self.img is None: return
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        self.push_undo(); out = self.apply_conv(pil_to_np(self.img), kernel); self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='Sharpen spatial')

    def dialog_sharpen_freq(self):
        choice = messagebox.askquestion('HPF','Use Ideal HPF? (Yes) or Butterworth HPF? (No)')
        if choice=='yes': self.freq_highpass_ideal()
        else: self.freq_highpass_butterworth()

    def dialog_geometric_correction(self):
        if self.img is None: return
        # simple affine params: sx, sy, tx, ty (scale and translate)
        sx = SliderDialog(self.root, 'Scale X %', 10, 300, step=1, initial=100, label='Scale X (%)').value
        if sx is None: return
        sy = SliderDialog(self.root, 'Scale Y %', 10, 300, step=1, initial=100, label='Scale Y (%)').value
        if sy is None: return
        tx = SliderDialog(self.root, 'Translate X px', -500, 500, step=1, initial=0, label='Translate X').value
        if tx is None: return
        ty = SliderDialog(self.root, 'Translate Y px', -500, 500, step=1, initial=0, label='Translate Y').value
        if ty is None: return
        self.push_undo(); w,h = self.img.size
        new_w = max(1, int(w * sx/100.0)); new_h = max(1, int(h * sy/100.0))
        new = self.img.resize((new_w,new_h), Image.LANCZOS)
        canvas = Image.new(self.img.mode, (new_w, new_h)); canvas.paste(new, (tx,ty))
        self.img = canvas; self.redraw(); self.status.config(text='Geometric correction applied')

    # Noise
    def dialog_add_noise(self, typ):
        if self.img is None: return
        arr = pil_to_np(self.img).astype(float); h,w = arr.shape[:2]
        self.push_undo()
        if typ=='gaussian':
            sigma = SliderDialog(self.root, 'Gaussian sigma', 0, 100, step=1, initial=20, label='Sigma').value
            if sigma is None: return
            noise = np.random.normal(0, sigma, arr.shape)
        elif typ=='rayleigh':
            scale = SliderDialog(self.root, 'Rayleigh scale', 0, 100, step=1, initial=20, label='Scale').value
            if scale is None: return
            noise = np.random.rayleigh(scale, arr.shape)
        elif typ=='erlang':
            k = SliderDialog(self.root, 'Erlang k', 1, 10, step=1, initial=2, label='k(shape)').value
            theta = SliderDialog(self.root, 'Erlang theta', 0, 100, step=1, initial=20, label='theta(scale)').value
            if k is None or theta is None: return
            noise = np.random.gamma(k, theta, arr.shape)
        elif typ=='exponential':
            scale = SliderDialog(self.root, 'Exp scale', 0, 100, step=1, initial=20, label='Scale').value
            if scale is None: return
            noise = np.random.exponential(scale, arr.shape)
        elif typ=='uniform':
            a = SliderDialog(self.root, 'Uniform amplitude', 0, 255, step=1, initial=20, label='Amplitude').value
            if a is None: return
            noise = np.random.uniform(-a, a, arr.shape)
        elif typ=='impulse':
            amt = SliderDialog(self.root, 'Impulse %', 0, 100, step=1, initial=1, label='Percent').value
            if amt is None: return
            amt = amt/100.0; out = arr.copy(); mask = np.random.choice([0,1,2], size=(h,w), p=[1-amt, amt/2, amt/2])
            if out.ndim==3:
                out[mask==1] = 0; out[mask==2] = 255
            else:
                out[mask==1] = 0; out[mask==2] = 255
            self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text='Impulse noise added'); return
        else:
            return
        out = arr + noise; self.img = np_to_pil(clamp(out)); self.redraw(); self.status.config(text=f'Added {typ} noise')

    # Edge detection
    def op_sobel(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]]); ky = kx.T
        gx = ndimage.convolve(g,kx) if ndimage else _conv2d(g,kx); gy = ndimage.convolve(g,ky) if ndimage else _conv2d(g,ky)
        mag = np.hypot(gx,gy); self.img = Image.fromarray(clamp(mag)); self.redraw(); self.status.config(text='Sobel')

    def op_prewitt(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        kx = np.array([[-1,0,1],[-1,0,1],[-1,0,1]]); ky = kx.T
        gx = ndimage.convolve(g,kx) if ndimage else _conv2d(g,kx); gy = ndimage.convolve(g,ky) if ndimage else _conv2d(g,ky)
        mag = np.hypot(gx,gy); self.img = Image.fromarray(clamp(mag)); self.redraw(); self.status.config(text='Prewitt')

    def op_roberts(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        kx = np.array([[1,0],[0,-1]]); ky = np.array([[0,1],[-1,0]])
        gx = ndimage.convolve(g,kx) if ndimage else _conv2d(g,kx); gy = ndimage.convolve(g,ky) if ndimage else _conv2d(g,ky)
        mag = np.hypot(gx,gy); self.img = Image.fromarray(clamp(mag)); self.redraw(); self.status.config(text='Roberts')

    def op_laplacian(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        k = np.array([[0,1,0],[1,-4,1],[0,1,0]])
        out = ndimage.convolve(g,k) if ndimage else _conv2d(g,k)
        self.img = Image.fromarray(clamp(np.abs(out))); self.redraw(); self.status.config(text='Laplacian')

    # --- LOG FIX (Improved Fallback) ---
    def op_log(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        k = np.array([[0,1,0],[1,-4,1],[0,1,0]])
        if ndimage: 
            sm = ndimage.gaussian_filter(g, sigma=1.0)
            out = ndimage.convolve(sm,k)
        else: 
            # Fallback: Apply Laplacian (without Gaussian smoothing)
            out = _conv2d(g, k)
        self.img = Image.fromarray(clamp(np.abs(out))); self.redraw(); self.status.config(text='LoG')
    # -----------------------------------

    # --- CANNY FIX (Improved Approximation) ---
    def op_canny(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        
        # 1. Gaussian Smoothing (using scipy or naive conv approximation)
        if ndimage: 
            g_smooth = ndimage.gaussian_filter(g, sigma=1.0)
        else: 
            # Naive 3x3 Gaussian kernel approximation
            gauss_k = np.array([[1,2,1],[2,4,2],[1,2,1]], dtype=float) / 16.0
            g_smooth = _conv2d(g, gauss_k)
            
        # 2. Gradient Calculation (Sobel)
        kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]]); ky = kx.T
        gx = ndimage.convolve(g_smooth,kx) if ndimage else _conv2d(g_smooth,kx)
        gy = ndimage.convolve(g_smooth,ky) if ndimage else _conv2d(g_smooth,ky)
        mag = np.hypot(gx,gy)
        ang = np.arctan2(gy, gx) * 180 / np.pi # Angle in degrees
        
        # 3. Non-Maximum Suppression (NMS) - simplified
        H, W = mag.shape
        nms = np.zeros_like(mag)
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                q = 255.0
                r = 255.0
                angle = ang[i, j]
                
                # Cek 0 (horizontal)
                if (-22.5 <= angle <= 22.5) or (157.5 <= angle <= 180) or (-180 <= angle <= -157.5):
                    q = mag[i, j+1]; r = mag[i, j-1]
                # Cek 45 (diagonal)
                elif (22.5 < angle <= 67.5) or (-157.5 < angle <= -112.5):
                    q = mag[i+1, j-1]; r = mag[i-1, j+1]
                # Cek 90 (vertical)
                elif (67.5 < angle <= 112.5) or (-112.5 < angle <= -67.5):
                    q = mag[i+1, j]; r = mag[i-1, j]
                # Cek 135 (diagonal)
                elif (112.5 < angle <= 157.5) or (-67.5 < angle <= -22.5):
                    q = mag[i-1, j-1]; r = mag[i+1, j+1]

                if mag[i, j] >= q and mag[i, j] >= r:
                    nms[i, j] = mag[i, j]
                else:
                    nms[i, j] = 0
                    
        # 4. Hysteresis Thresholding (simplified two-level)
        high_t = nms.mean() * 1.5
        low_t = high_t * 0.5
        
        strong = 255
        weak = 50 
        
        out = np.zeros_like(mag, dtype=np.uint8)
        
        out[nms >= high_t] = strong
        out[(nms >= low_t) & (nms < high_t)] = weak
        
        # Trace weak edges connected to strong edges (simplified)
        for i in range(1, H-1):
            for j in range(1, W-1):
                if out[i, j] == weak:
                    if ((out[i+1, j-1] == strong) or (out[i+1, j] == strong) or (out[i+1, j+1] == strong)
                        or (out[i, j-1] == strong) or (out[i, j+1] == strong)
                        or (out[i-1, j-1] == strong) or (out[i-1, j] == strong) or (out[i-1, j+1] == strong)):
                        out[i, j] = strong
                    else:
                        out[i, j] = 0
        
        self.img = Image.fromarray(out); self.redraw(); self.status.config(text='Canny Edge Detection (Improved)')
    # ----------------------------------------
    
    def op_kirsch(self):
        if self.img is None: return
        self.push_undo(); g = pil_to_np(ensure_gray(self.img)).astype(float)
        kernels = [
            np.array([[-3,-3,5],[-3,0,5],[-3,-3,5]]),
            np.array([[-3,5,5],[-3,0,5],[-3,-3,-3]]),
            np.array([[5,5,5],[-3,0,-3],[-3,-3,-3]]),
            np.array([[5,5,-3],[5,0,-3],[-3,-3,-3]]),
            np.array([[5,-3,-3],[5,0,-3],[5,-3,-3]]),
            np.array([[-3,-3,-3],[5,0,-3],[5,5,-3]]),
            np.array([[-3,-3,-3],[-3,0,-3],[5,5,5]]),
            np.array([[-3,-3,-3],[-3,0,5],[-3,5,5]])
        ]
        responses = [ndimage.convolve(g,k) if ndimage else _conv2d(g,k) for k in kernels]
        mag = np.max(np.stack(responses, axis=0), axis=0)
        self.img = Image.fromarray(clamp(mag)); self.redraw(); self.status.config(text='Kirsch (compass)')

    # Segmentation
    def dialog_region_growing(self):
        if self.img is None: return
        sx = SliderDialog(self.root, 'Seed X', 0, max(1,self.img.size[0]-1), step=1, initial=10, label='Seed X').value
        if sx is None: return
        sy = SliderDialog(self.root, 'Seed Y', 0, max(1,self.img.size[1]-1), step=1, initial=10, label='Seed Y').value
        if sy is None: return
        thresh = SliderDialog(self.root, 'Threshold', 0, 255, step=1, initial=10, label='Intensity difference').value
        if thresh is None: return
        self.push_undo()
        arr = pil_to_np(ensure_gray(self.img))
        h,w = arr.shape; visited = np.zeros((h,w), dtype=bool)
        seed_val = int(arr[sy,sx])
        stack = [(sy,sx)]; out = np.zeros_like(arr)
        while stack:
            y,x = stack.pop()
            if visited[y,x]: continue
            visited[y,x] = True
            if abs(int(arr[y,x]) - seed_val) <= thresh:
                out[y,x] = 255
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        ny, nx = y+dy, x+dx
                        if 0<=ny<h and 0<=nx<w and not visited[ny,nx]: stack.append((ny,nx))
        self.img = Image.fromarray(out); self.redraw(); self.status.config(text=f'Region growing seed({sx},{sy})')

    # --- WATERSHED FIX (Simple Marker-based Approximation) ---
    def op_watershed(self):
        if self.img is None: return
        if ndimage is None: messagebox.showerror('Error', 'Scipy/ndimage required for Watershed'); return
        
        self.push_undo()
        g = ensure_gray(self.img); arr = pil_to_np(g)
        
        # 1. Binary Threshold (simple foreground)
        th = arr.mean() 
        fg = arr > th
        
        # 2. Distance Transform
        dist = ndimage.distance_transform_edt(fg)
        
        # 3. Local Maxima (Seed/Marker generation)
        local_max = ndimage.maximum_filter(dist, size=3) == dist
        markers, n = ndimage.label(local_max)
        
        # 4. Watershed Segmentation
        ws = ndimage.watershed_ift(arr, markers)
        
        # Visualization: Use random colors for each segment (if matplotlib is available)
        if plt:
            # Generate a random color map for visualization
            cmap = plt.cm.get_cmap('Spectral', n + 1)
            colored_ws = cmap(ws / (n + 1))[:, :, :3] * 255
            colored_ws[ws == 0] = [0, 0, 0] # Background to black
            self.img = np_to_pil(colored_ws.astype(np.uint8))
        else:
            # Fallback visualization: grayscale label map
            self.img = np_to_pil(ws.astype(np.uint8) * (255 // (n+1)))
            
        self.redraw(); self.status.config(text=f'Watershed (Found {n} segments)')
    # -----------------------------------------------------------

    # Histogram
    def show_histogram(self):
        if self.img is None: return
        if plt is None: messagebox.showinfo('Info','Matplotlib required'); return
        arr = pil_to_np(self.img)
        plt.figure()
        if arr.ndim==2: plt.hist(arr.flatten(), bins=256)
        else:
            plt.hist(arr[...,0].flatten(), bins=256, alpha=0.5, label='R')
            plt.hist(arr[...,1].flatten(), bins=256, alpha=0.5, label='G')
            plt.hist(arr[...,2].flatten(), bins=256, alpha=0.5, label='B')
            plt.legend()
        plt.show(); self.status.config(text='Histogram')

    def show_about(self):
        messagebox.showinfo('About','Aplikasi Pengolahan Citra - Final Developer: ImagiTech')

    def open_link(self, url):
        import webbrowser; webbrowser.open(url)
    
# ---------------- Run ----------------
if __name__ == '__main__':
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()