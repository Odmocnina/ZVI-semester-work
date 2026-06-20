import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

class MatrixEditor:
    def __init__(self, root):
        self.root = root
        self.saved_matrix_array = np.ones((3, 3), dtype=int)
        self.matrix_entries = []

    def open_editor(self):
        self.window = tk.Toplevel(self.root)
        self.window.title("Úprava matice")

        tk.Label(self.window, text="Velikost matice (liché číslo):").pack()
        self.size_entry = tk.Entry(self.window, width=5)
        self.size_entry.insert(0, str(self.saved_matrix_array.shape[0]))
        self.size_entry.pack()

        ttk.Button(self.window, text="Vytvořit matici", command=self.vytvor_matici).pack(pady=5)
        self.inner_frame = tk.Frame(self.window)
        self.inner_frame.pack(pady=5)
        ttk.Button(self.window, text="Uložit", command=self.ulozit).pack(pady=5)

    def vytvor_matici(self):
        velikost = int(self.size_entry.get())
        for widget in self.inner_frame.winfo_children():
            widget.destroy()
        self.matrix_entries = []
        for i in range(velikost):
            row = []
            for j in range(velikost):
                e = tk.Entry(self.inner_frame, width=5)
                e.grid(row=i, column=j)
                val = self.saved_matrix_array[i][j] if self.saved_matrix_array.shape == (velikost, velikost) else 1
                e.insert(0, str(val))
                row.append(e)
            self.matrix_entries.append(row)

    def ulozit(self):
        try:
            mat = []
            for row in self.matrix_entries:
                mat.append([int(cell.get()) for cell in row])
            self.saved_matrix_array = np.array(mat)
            self.window.destroy()
        except Exception as e:
            messagebox.showerror("Chyba", f"Nastala chyba při ukládání: {e}")

    def get_matrix(self):
        return self.saved_matrix_array
    
    def set_matrix(self, filter):
        self.saved_matrix_array = np.array(filter, dtype=int)