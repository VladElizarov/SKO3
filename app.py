"""Демонстрация сети на файлах, тестовых примерах и рисунках мышью."""
import tkinter as tk
from tkinter import filedialog, messagebox

import torch
from PIL import Image, ImageDraw, ImageTk, ImageOps

from model import TEST, load_model, prepare

INK, MUTED, ACCENT = "#152840", "#536780", "#007667"
BG, PAPER = "#edf2f7", "#ffffff"
SIDE = 256


class Demo:
    def __init__(self, window):
        self.model = load_model()
        self.samples = sorted((TEST / "images").glob("*.png"))
        self.index = 0
        self.last = None
        window.title("ЛР 3  •  Распознавание цифр")
        window.configure(bg=BG, padx=26, pady=22)
        window.resizable(False, False)
        tk.Label(window, text="Распознавание рукописных цифр", bg=BG, fg=INK,
                 font=("Segoe UI", 19, "bold")).pack(anchor="w")
        tk.Label(window, text="Нарисуйте одну цифру мышью или откройте изображение.",
                 font=("Segoe UI", 11), bg=BG, fg=MUTED).pack(anchor="w", pady=(1, 16))
        card = tk.Frame(window, bg=PAPER, padx=20, pady=18)
        card.pack()
        self.source = tk.Label(card, bg=PAPER, fg=MUTED, font=("Segoe UI", 11))
        self.source.grid(row=0, column=0, sticky="w", pady=(0, 10))
        self.canvas = tk.Canvas(card, width=SIDE, height=SIDE, bg="black",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=1, column=0)
        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.recognize())
        self.title = tk.Label(card, bg=PAPER, fg=ACCENT, font=("Segoe UI", 13, "bold"))
        self.title.grid(row=0, column=1, sticky="w", padx=(28, 0), pady=(0, 10))
        self.bars = tk.Canvas(card, width=306, height=SIDE, bg=PAPER, highlightthickness=0)
        self.bars.grid(row=1, column=1, padx=(28, 0))
        bottom = tk.Frame(window, bg=BG)
        bottom.pack(fill="x", pady=(16, 0))
        buttons = [("Открыть файл", self.open_file), ("Очистить", self.clear),
                   ("‹  Назад", lambda: self.sample(-1)),
                   ("Далее  ›", lambda: self.sample(1))]
        for i, (name, action) in enumerate(buttons):
            tk.Button(bottom, text=name, command=action, bg=ACCENT if i == 0 else PAPER,
                      fg=PAPER if i == 0 else INK, padx=14, pady=6, cursor="hand2",
                      font=("Segoe UI", 11), relief="flat").pack(
                          side="left", padx=(0, 10 if i < 3 else 0), expand=True, fill="x")
        self.sample(0)

    def show(self):
        preview = ImageOps.pad(self.image, (SIDE, SIDE), Image.Resampling.NEAREST,
                               color=self.image.getpixel((0, 0)))
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

    def sample(self, step):
        self.index = (self.index + step) % len(self.samples)
        path = self.samples[self.index]
        with Image.open(path) as image:
            self.image = image.copy()
        self.source.config(text=f"Тест UCI   /   {path.name}")
        self.show()
        self.recognize()

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            try:
                with Image.open(path) as image:
                    self.image = image.convert("L")
            except OSError as error:
                messagebox.showerror("Ошибка чтения", str(error))
                return
            self.source.config(text="Изображение из файла")
            self.show()
            self.recognize()

    def clear(self):
        self.image = Image.new("L", (SIDE, SIDE))
        self.source.config(text="Рисунок")
        self.show()
        self.bars.delete("all")
        self.title.config(text="Ожидание ввода")

    def start(self, event):
        if self.source["text"] != "Рисунок":
            self.clear()
        self.last = (event.x, event.y)
        self.draw(event)

    def draw(self, event):
        x, y = event.x, event.y
        pen = ImageDraw.Draw(self.image)
        pen.line([self.last, (x, y)], fill=255, width=18)
        pen.ellipse((x - 9, y - 9, x + 9, y + 9), fill=255)
        self.last = (x, y)
        self.show()

    @torch.inference_mode()
    def recognize(self):
        self.bars.delete("all")
        try:
            x = prepare(self.image)
        except ValueError as error:
            self.title.config(text=str(error))
            return
        probabilities = self.model(x[None]).softmax(1)[0]
        digit = probabilities.argmax().item()
        self.title.config(text=f"Ответ сети   {digit}")
        for i, value in enumerate(probabilities):
            y = 13 + 25 * i
            color = ACCENT if i == digit else MUTED
            self.bars.create_text(8, y, text=str(i), fill=color, font=("Segoe UI", 11, "bold"))
            self.bars.create_rectangle(26, y - 6, 226, y + 6, fill=BG, width=0)
            self.bars.create_rectangle(26, y - 6, 26 + 200 * value.item(), y + 6,
                                       fill=color, width=0)
            self.bars.create_text(304, y, text=f"{value:.2%}", anchor="e",
                                  fill=color, font=("Segoe UI", 10))


if __name__ == "__main__":
    root = tk.Tk()
    Demo(root)
    root.mainloop()
