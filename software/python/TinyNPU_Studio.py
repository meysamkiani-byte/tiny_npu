import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading, queue, csv, time
import serial
from serial.tools import list_ports

class App:

    # Build the dashboard and initialize thread-safe application state.
    def __init__(self, root):
        self.root = root
        root.title('TinyNPU Studio')
        root.geometry('1160x850')
        root.minsize(1000, 760)
        bg = '#0b1424'
        panel = '#142238'
        fg = '#e5eef9'
        accent = '#39d9c5'
        root.configure(bg=bg)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', background=bg, foreground=fg, font=('Segoe UI', 10))
        style.configure('TFrame', background=bg)
        style.configure('TLabel', background=bg, foreground=fg)
        style.configure('TButton', background=panel, foreground=fg, padding=7)
        style.map('TButton', background=[('active', '#25445a')])
        style.configure('TEntry', fieldbackground=panel, foreground=fg, insertcolor=fg)
        style.configure('TCombobox', fieldbackground=panel, foreground=fg)
        style.configure('Horizontal.TProgressbar', background=accent, troughcolor=panel, bordercolor=bg)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.running = False
        self.port = tk.StringVar(value='COM5')
        self.data = tk.StringVar(value=str(Path(__file__).resolve().parents[1] / 'data'))
        self.count = tk.StringVar(value='100')
        self.output = tk.StringVar(value=str(Path(__file__).resolve().parent / 'fpga_gui_predictions.csv'))
        # Branding and chip logo.
        header = ttk.Frame(root, padding=16)
        header.pack(fill='x')
        logo = tk.Canvas(header, width=64, height=64, bg=bg, highlightthickness=0)
        logo.pack(side='left', padx=(0, 14))
        logo.create_rectangle(12, 12, 52, 52, outline=accent, width=2)
        for k in (20, 32, 44):
            for x, y, X, Y in [(4, k, 12, k), (52, k, 60, k), (k, 4, k, 12), (k, 52, k, 60)]:
                logo.create_line(x, y, X, Y, fill=accent, width=2)
        for x in (19, 34):
            for y in (19, 34):
                logo.create_rectangle(x, y, x + 11, y + 11, fill=accent, outline='')
        icon = tk.PhotoImage(width=32, height=32)
        icon.put(bg, to=(0, 0, 32, 32))
        icon.put(accent, to=(5, 5, 27, 27))
        icon.put(bg, to=(7, 7, 25, 25))
        for x in (9, 18):
            for y in (9, 18):
                icon.put(accent, to=(x, y, x + 5, y + 5))
        self.icon = icon
        root.iconphoto(True, icon)
        brand = ttk.Frame(header)
        brand.pack(side='left')
        ttk.Label(brand, text='TinyNPU Studio', font=('Segoe UI', 24, 'bold')).pack(anchor='w')
        ttk.Label(brand, text='FPGA INFERENCE LAB  /  AX309  /  LeNet-5', foreground=accent).pack(anchor='w')
        # Serial and dataset configuration controls.
        top = ttk.Frame(root, padding=(16, 0))
        top.pack(fill='x')
        ttk.Label(top, text='Serial port').grid(row=0, column=0, sticky='w')
        self.ports = ttk.Combobox(top, textvariable=self.port, width=12)
        self.ports.grid(row=0, column=1, sticky='w')
        ttk.Button(top, text='Refresh', command=self.refresh).grid(row=0, column=2)
        ttk.Label(top, text='Images').grid(row=0, column=3)
        ttk.Entry(top, textvariable=self.count, width=10).grid(row=0, column=4)
        for row, label, var, cmd in [(1, 'Data folder', self.data, self.browse), (2, 'CSV output', self.output, self.savepath)]:
            ttk.Label(top, text=label).grid(row=row, column=0, sticky='w')
            ttk.Entry(top, textvariable=var).grid(row=row, column=1, columnspan=3, sticky='ew', pady=3)
            ttk.Button(top, text='Browse', command=cmd).grid(row=row, column=4)
        top.columnconfigure(3, weight=1)
        bar = ttk.Frame(root, padding=16)
        bar.pack(fill='x')
        self.startbtn = ttk.Button(bar, text='Start inference', command=self.start)
        self.startbtn.pack(side='left')
        self.stopbtn = ttk.Button(bar, text='Stop safely', command=self.stop.set, state='disabled')
        self.stopbtn.pack(side='left', padx=8)
        self.status = tk.StringVar(value='Ready — reset FPGA before each new test')
        ttk.Label(bar, textvariable=self.status).pack(side='left', padx=8)
        self.progress = ttk.Progressbar(root, maximum=100)
        self.progress.pack(fill='x', padx=16)
        # Live performance indicators.
        cards = ttk.Frame(root, padding=16)
        cards.pack(fill='x')
        self.kpis = []
        for name in ('ACCURACY', 'LATENCY / IMAGE', 'CLOCK CYCLES', 'COMPUTE FPS'):
            f = tk.Frame(cards, bg=panel, padx=12, pady=9)
            f.pack(side='left', fill='both', expand=True, padx=3)
            tk.Label(f, text=name, bg=panel, fg='#9db2c9', font=('Segoe UI', 9)).pack(anchor='w')
            v = tk.StringVar(value='—')
            self.kpis.append(v)
            tk.Label(f, textvariable=v, bg=panel, fg=accent, font=('Segoe UI', 20, 'bold')).pack(anchor='w')
        # Image preview, accuracy history and confusion matrix.
        body = ttk.Frame(root, padding=(16, 0))
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body)
        left.pack(side='left', fill='y')
        right = ttk.Frame(body)
        right.pack(side='left', fill='both', expand=True, padx=(20, 0))
        ttk.Label(left, text='LIVE INPUT  /  32 × 32', foreground=accent).pack(anchor='w')
        self.image = tk.Canvas(left, width=256, height=256, bg='black', highlightthickness=0)
        self.image.pack()
        self.result = tk.Label(left, text='Waiting for image', bg=bg, fg=fg, font=('Segoe UI', 18, 'bold'))
        self.result.pack(pady=8)
        self.metrics = tk.StringVar(value='Waiting for inference')
        ttk.Label(left, textvariable=self.metrics, font=('Segoe UI', 11), justify='left').pack(anchor='w')
        ttk.Label(right, text='Running accuracy (%)', font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        self.chart = tk.Canvas(right, height=125, bg=panel, highlightthickness=0)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>', lambda e: self.draw_chart())
        ttk.Label(right, text='Confusion matrix  /  true × predicted', font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(8, 0))
        self.matrix = tk.Canvas(right, height=255, bg=panel, highlightthickness=0)
        self.matrix.pack(fill='both', expand=True)
        self.matrix.bind('<Configure>', lambda e: self.draw_matrix())
        # Reset running statistics for a new session.
        self.history = []
        self.cm = [[0] * 10 for _ in range(10)]
        self.correct = 0
        self.total = 0
        self.refresh()
        root.after(40, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    # Discover serial ports without opening a connection.
    def refresh(self):
        self.ports['values'] = [p.device for p in list_ports.comports()]

    def browse(self):
        p = filedialog.askdirectory()
        if p:
            self.data.set(p)

    def savepath(self):
        p = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if p:
            self.output.set(p)

    # Validate user input and launch the background inference worker.
    def start(self):
        try:
            n = int(self.count.get())
            assert n > 0
            args = (self.port.get(), Path(self.data.get()), n, Path(self.output.get()))
            if not args[0]:
                raise ValueError('Select a serial port')
        except Exception:
            messagebox.showerror('Input', 'Enter a valid port and positive image count')
            return
        if args[3].exists() and (not messagebox.askyesno('Overwrite', 'Replace existing CSV?')):
            return
        self.started = None
        [v.set('—') for v in self.kpis]
        self.running = True
        self.stop.clear()
        self.history = []
        self.cm = [[0] * 10 for _ in range(10)]
        self.correct = self.total = 0
        self.progress['value'] = 0
        self.startbtn['state'] = 'disabled'
        self.stopbtn['state'] = 'normal'
        self.draw_chart()
        self.draw_matrix()
        self.status.set('Loading data...')
        threading.Thread(target=self.worker, args=args, daemon=True).start()

    # Perform serial I/O and CSV logging off the Tk main thread.
    def worker(self, port, data, n, out):
        try:

            def load(name):
                return [int(x, 16) for x in (data / name).read_text().split()]
            # Read unpacked weight bytes and test labels.
            weights = load('weights.mem')
            labels = load('labels.hex')
            with (data / 'images.hex').open() as image_file:
                images = bytes((int(x, 16) for line in image_file for x in line.split()))
            if len(weights) != 61470 or any((not 0 <= x <= 255 for x in weights)):
                raise ValueError('Expected 61470 weight bytes')
            if len(images) < 1024 * n or len(labels) < n:
                raise ValueError('Insufficient images or labels')
            if any((not 0 <= x <= 9 for x in labels[:n])):
                raise ValueError('Invalid labels')
            images = bytes(images[:1024 * n])
            weights = bytes(weights)
            # Upload weights before sending image frames; B1 is an acknowledgment, not readback verification.
            with serial.Serial(port, 115200, timeout=10, write_timeout=10) as s, out.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['image', 'label', 'prediction', 'cycles', 'latency_ms', 'correct'])
                s.reset_input_buffer()
                s.write(b'\xb0')
                s.flush()
                for pos in range(0, len(weights), 512):
                    s.write(weights[pos:pos + 512])
                    s.flush()
                    self.q.put(('progress', 100 * min(pos + 512, len(weights)) / len(weights), 'Uploading weights'))
                if s.read(1) != b'\xb1':
                    raise RuntimeError('Weight upload failed; reset FPGA')
                self.q.put(('progress', 0, 'Weights acknowledged — inference'))
                # Send one 1024-byte image and decode the six-byte reply.
                for i in range(n):
                    if self.stop.is_set():
                        break
                    img = images[i * 1024:(i + 1) * 1024]
                    s.write(b'\xa5' + img)
                    s.flush()
                    reply = s.read(6)
                    if len(reply) != 6 or reply[0] != 90 or reply[1] > 9:
                        raise RuntimeError('Invalid FPGA reply: ' + reply.hex() + '; reset FPGA')
                    pred = reply[1]
                    cycles = int.from_bytes(reply[2:], 'big')
                    label = labels[i]
                    w.writerow([i, label, pred, cycles, cycles / 50000, int(pred == label)])
                    f.flush()
                    self.q.put(('image', i, n, img, label, pred, cycles))
                    time.sleep(0.01)
            self.q.put(('done', 'Stopped' if self.stop.is_set() else 'Test complete'))
        except Exception as e:
            self.q.put(('error', str(e)))

    # Consume worker events on the Tk main thread; never update widgets from the worker.
    def poll(self):
        try:
            while True:
                event = self.q.get_nowait()
                kind = event[0]
                if kind == 'progress':
                    self.progress['value'] = event[1]
                    self.status.set(event[2])
                elif kind == 'image':
                    self.show(*event[1:])
                else:
                    self.running = False
                    self.startbtn['state'] = 'normal'
                    self.stopbtn['state'] = 'disabled'
                    self.status.set(event[1])
                    if kind == 'error':
                        messagebox.showerror('Test error', event[1])
        except queue.Empty:
            pass
        self.root.after(40, self.poll)

    # Update per-image metrics, live input and accumulated classification statistics.
    def show(self, i, n, img, label, pred, cycles):
        if self.started is None:
            self.started = time.monotonic()
        self.total += 1
        self.correct += int(label == pred)
        self.cm[label][pred] += 1
        acc = 100 * self.correct / self.total
        self.history.append(acc)
        for var, val in zip(self.kpis, (f'{acc:.2f}%', f'{cycles / 50000:.3f} ms', f'{cycles:,}', f'{50000000 / cycles:.2f}' if cycles else '—')):
            var.set(val)
        self.image.delete('all')
        for k, v in enumerate(img):
            signed = v if v < 128 else v - 256
            g = max(0, min(255, round(signed * 255 / 64)))
            x = k % 32 * 8
            y = k // 32 * 8
            self.image.create_rectangle(x, y, x + 8, y + 8, fill=f'#{g:02x}{g:02x}{g:02x}', outline='')
        self.result.config(text=f'True: {label}   FPGA: {pred}', fg='#39d9c5' if label == pred else '#ff7474')
        self.metrics.set(f'Image: {i + 1}/{n}\nAccuracy: {acc:.2f}% ({self.correct}/{self.total})\nCycles: {cycles:,}\nIncorrect: {self.total - self.correct}\nETA: {max(0, (time.monotonic() - self.started) * (n - self.total) / max(1, self.total - 1)):.0f} s')
        self.progress['value'] = 100 * (i + 1) / n
        self.status.set(f'Inference {i + 1}/{n}')
        self.draw_chart()
        self.draw_matrix()

    # Render running accuracy, downsampling points to fit the canvas.
    def draw_chart(self):
        c = self.chart
        c.delete('all')
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 100)
        for v in (0, 25, 50, 75, 100):
            y = 10 + (100 - v) * (h - 30) / 100
            c.create_line(35, y, w - 10, y, fill='#30445e')
            c.create_text(18, y, text=str(v), fill='#a9bfd5')
        if self.history:
            step = max(1, len(self.history) // max(1, w - 45))
            ids = list(range(0, len(self.history), step))
            if ids[-1] != len(self.history) - 1:
                ids.append(len(self.history) - 1)
            pts = [(35 + i * (w - 45) / max(1, len(self.history) - 1), 10 + (100 - self.history[i]) * (h - 30) / 100) for i in ids]
            if len(pts) > 1:
                c.create_line(*[a for p in pts for a in p], fill='#39d9c5', width=2)
            else:
                x, y = pts[0]
                c.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#39d9c5')

    # Render true-label rows and predicted-label columns.
    def draw_matrix(self):
        c = self.matrix
        c.delete('all')
        cell = min(22, (max(c.winfo_height(), 100) - 30) / 10, (max(c.winfo_width(), 100) - 30) / 10)
        peak = max(1, max(map(max, self.cm)))
        for i in range(10):
            c.create_text(15, 25 + (i + 0.5) * cell, text=str(i), fill='#e5eef9')
            c.create_text(30 + (i + 0.5) * cell, 13, text=str(i), fill='#e5eef9')
            for j in range(10):
                v = self.cm[i][j]
                x = 30 + j * cell
                y = 25 + i * cell
                shade = int(245 - 155 * v / peak)
                color = f'#{shade:02x}{245:02x}{shade:02x}' if i == j else f'#f5{shade:02x}{shade:02x}'
                c.create_rectangle(x, y, x + cell, y + cell, fill=color, outline='white')
                c.create_text(x + cell / 2, y + cell / 2, text=str(v), font=('Segoe UI', 8))

    # Request a safe stop before destroying the GUI.
    def close(self):
        if self.running:
            self.stop.set()
            messagebox.showinfo('Test running', 'Stopping safely after upload/current image. Close again when finished.')
            return
        self.root.destroy()
if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
