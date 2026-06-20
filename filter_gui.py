import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
from time import time

from matrix_editor import MatrixEditor
from image_filters import (
    matrix_filter_linear, matrix_filter_nonlinear, apply_frequency_filter_manual, apply_frequency_filter_manual_fft, apply_frequency_filter_lib, apply_frequency_filter_lib_fft, apply_frequency_filter_manual_color, apply_frequency_filter_lib_color, combine_picures, apply_frequency_filter_lib_fft_new
)

class FilterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Filtrace obrázku")

        self.image_path = None
        self.image_label = None
        self.current_image = None

        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill="both", expand=True)

        self.controls_frame = tk.Frame(self.main_frame)
        self.controls_frame.pack(side="left", fill="y", padx=10, pady=10)

        self.image_frame = tk.Frame(self.main_frame, width=500, height=500)
        self.image_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.image_frame.pack_propagate(False)

        self.upload_button = ttk.Button(self.controls_frame, text="Nahrát obrázek", command=self.nahrat_obrazek)
        self.upload_button.pack(pady=10)

        self.upload_button2 = ttk.Button(self.controls_frame, text="Nahrát 2. obrázek (sled)", command=self.nahrat_obrazek2)
        self.upload_button2.pack(pady=5)

        self.domain_var = tk.StringVar()
        ttk.Label(self.controls_frame, text="Doména:").pack()
        self.domain_combo = ttk.Combobox(self.controls_frame, textvariable=self.domain_var, state="readonly")
        self.domain_combo['values'] = ("Prostorová", "Frekvenční", "Sled snímků", "Frekvenční - fft")
        self.domain_combo.pack()

        self.filter_type_var = tk.StringVar()
        ttk.Label(self.controls_frame, text="Typ filtru:").pack()
        self.filter_type_combo = ttk.Combobox(self.controls_frame, textvariable=self.filter_type_var, state="readonly")
        self.filter_type_combo['values'] = ("Lineární", "Nelineární")
        self.filter_type_combo.pack()

        self.apply_button = ttk.Button(self.controls_frame, text="Použít filtr", command=self.pouzit_filtr)
        self.apply_button.pack(pady=10)

        self.edit_matrix_button = ttk.Button(self.controls_frame, text="Upravit matici", command=self.otevrit_okno_matice)
        self.edit_matrix_button.pack(pady=5)
        self.matrix_editor = MatrixEditor(root)
        self.saved_matrix_array = self.matrix_editor.saved_matrix_array

        self.common_filters_button = ttk.Button(self.controls_frame, text="Časté filtry", command=self.otevrit_casto_pouzivane_filtry)
        self.common_filters_button.pack(pady=5)

        self.divisor_label = ttk.Label(self.controls_frame, text="Dělitel:")
        self.divisor_label.pack()
        self.divisor_entry = tk.Entry(self.controls_frame, width=10)
        self.divisor_entry.insert(0, "8")
        self.divisor_entry.pack()

        self.stat_function_label = ttk.Label(self.controls_frame, text="Statistická funkce (pro nelineární):")
        self.stat_function_label.pack()
        self.stat_function_combo = ttk.Combobox(self.controls_frame, state="readonly")
        self.stat_function_combo['values'] = ("Medián", "Minimum", "Maximum", "Průměr", "Modus")
        self.stat_function_combo.current(0)
        self.stat_function_combo.pack()

        self.use_lib = tk.BooleanVar()
        self.use_lib_checkbox = tk.Checkbutton(self.controls_frame, text='Použít knihovnu', variable=self.use_lib, onvalue=True, offvalue=False)
        self.use_lib_checkbox.pack()

        self.bw = tk.BooleanVar()
        self.bw_checkbox = tk.Checkbutton(self.controls_frame, text='Černobíle', variable=self.bw, onvalue=True, offvalue=False)
        self.bw_checkbox.pack()

        self.hl_label = ttk.Label(self.controls_frame, text="Šířka pásma filtru:")
        self.hl_label.pack()
        self.hl_combo = ttk.Combobox(self.controls_frame, state="readonly")
        self.hl_combo['values'] = ("low", "high")
        self.hl_combo.current(0)
        self.hl_combo.pack()

        self.f_width_label = ttk.Label(self.controls_frame, text="Pásmo šířky filtru:")
        self.f_width_label.pack()
        self.f_width_entry = tk.Entry(self.controls_frame, width=10)
        self.f_width_entry.insert(0, "20")
        self.f_width_entry.pack()

        self.reset_button = ttk.Button(self.controls_frame, text="Reset obrázku", command=self.reset_image)
        self.reset_button.pack(pady=5)

        self.reset_button = ttk.Button(self.controls_frame, text="Stáhnout filtrovaný obrázek", command=self.download_image)
        self.reset_button.pack(pady=5)

        self.filter_type_var.trace_add("write", self.aktualizuj_viditelnost)
        self.domain_var.trace_add("write", self.aktualizuj_viditelnost)

        self.filter_type_combo.current(0)
        self.domain_combo.current(0)

    def otevrit_okno_matice(self):
        self.matrix_editor.open_editor()

    def otevrit_casto_pouzivane_filtry(self):
        okno = tk.Toplevel(self.root)
        okno.title("Často používané filtry")
        okno.geometry("300x300")

        ttk.Label(okno, text="Vyber filtr:").pack(pady=10)

        def nastav_matici_a_otevri(matice, delitel):
            self.matrix_editor.set_matrix(matice)
            self.divisor_entry.delete(0, tk.END)
            self.divisor_entry.insert(0, str(delitel))
            #self.matrix_editor.open_editor()
            okno.destroy()

        # Předdefinované matice
        mat_rozmazani = np.ones((3, 3))
        mat_gauss = np.array([[1, 2, 1],
                            [2, 4, 2],
                            [1, 2, 1]])
        mat_laplace = np.array([[0, 1, 0],
                                [1, -4, 1],
                                [0, 1, 0]])
        mat_median = np.array([[0, 0, 1, 0, 0],
                               [0, 0, 1, 0, 0],
                               [1, 1, 1, 1, 1],
                               [0, 0, 1, 0, 0],
                               [0, 0, 1, 0, 0]])
                                #[1, -4, 1],
                                #[0, 1, 0]])

        # Tlačítka pro filtry
        ttk.Button(okno, text="Rozmazání", command=lambda: nastav_matici_a_otevri(mat_rozmazani, 9)).pack(pady=5)
        ttk.Button(okno, text="Gaussův filtr", command=lambda: nastav_matici_a_otevri(mat_gauss, 16)).pack(pady=5)
        ttk.Button(okno, text="Laplaceův filtr", command=lambda: nastav_matici_a_otevri(mat_laplace, 1)).pack(pady=5)
        ttk.Button(okno, text="5x5 kříž filtr", command=lambda: nastav_matici_a_otevri(mat_median, 1)).pack(pady=5)

    def reset_image(self):
        if hasattr(self, 'original_image'):
            self.current_image = self.original_image.copy()
            photo = ImageTk.PhotoImage(self.current_image)
            self.image_label.config(image=photo)
            self.image_label.image = photo
            if hasattr(self, 'filtered_label'):
                self.filtered_label.destroy()
                del self.filtered_label

    def nahrat_obrazek(self):
        path = filedialog.askopenfilename(filetypes=[("Obrázky", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.image_path = path
            image = Image.open(path)
            image.thumbnail((500, 500))
            photo = ImageTk.PhotoImage(image)

            self.original_image = image.copy()
            self.current_image = image.copy()

            if self.image_label:
                self.image_label.config(image=photo)
                self.image_label.image = photo
            else:
                self.image_label = tk.Label(self.image_frame, image=photo)
                self.image_label.image = photo
                self.image_label.pack()

            if hasattr(self, 'filtered_label'):
                self.filtered_label.destroy()
                del self.filtered_label

    def download_image(self):
        if self.current_image is None:
            messagebox.showwarning("Upozornění", "Žádný filtrovaný obrázek není k dispozici.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
            title="Uložit obrázek jako"
        )

        if file_path:
            try:
                self.current_image.save(file_path)
                messagebox.showinfo("Hotovo", f"Obrázek byl úspěšně uložen do:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Chyba", f"Nastala chyba při ukládání obrázku:\n{e}")

    def nahrat_obrazek2(self):
        paths = filedialog.askopenfilenames(filetypes=[("Obrázky", "*.png *.jpg *.jpeg *.bmp")])
        if paths:
            self.sequence_images = []  # vyčistit předchozí obrázky
            for path in paths:
                image = Image.open(path)
                image.thumbnail((500, 500))
                self.sequence_images.append(image.copy())
            messagebox.showinfo("Načtení", f"Načteno {len(self.sequence_images)} obrázků pro sled snímků.")

            # Náhled v pomocném okně
            """pomocne_okno = tk.Toplevel(self.root)
            pomocne_okno.title("Náhled obrázků (sled)")
            pomocne_okno.geometry("520x520")

            canvas = tk.Canvas(pomocne_okno)
            scrollbar = ttk.Scrollbar(pomocne_okno, orient="vertical", command=canvas.yview)
            scrollable_frame = ttk.Frame(canvas)

            scrollable_frame.bind(
                "<Configure>",
                lambda e: canvas.configure(
                    scrollregion=canvas.bbox("all")
                )
            )

            canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
            canvas.configure(yscrollcommand=scrollbar.set)

            canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")

            for img in self.sequence_images:
                photo = ImageTk.PhotoImage(img)
                label = tk.Label(scrollable_frame, image=photo)
                label.image = photo  # udržet referenci
                label.pack(padx=10, pady=5)"""

    def pouzit_filtr(self):
        if self.current_image is None:
            messagebox.showwarning("Chyba", "Nejprve nahraj obrázek.")
            return

        typ = self.filter_type_var.get()
        domena = self.domain_var.get()

        if self.bw.get():
            image_array = np.array(self.current_image.convert("L"))
        elif not self.bw.get():
            image_array = np.array(self.current_image.convert("RGB"))

        try:
            matrix = self.matrix_editor.get_matrix()
            divisor = int(self.divisor_entry.get())
        except Exception as e:
            messagebox.showerror("Chybný vstup", str(e))
            return

        if domena == "Prostorová":
            if typ == "Lineární":
                filtered_array = matrix_filter_linear(image_array, matrix, divisor)
            elif typ == "Nelineární":
                stat_func_map = {
                    "Medián": np.median,
                    "Minimum": np.min,
                    "Maximum": np.max,
                    "Průměr": np.mean,
                    "Modus": lambda x: np.bincount(x.flatten()).argmax()
                }
                selected = self.stat_function_combo.get()
                filtered_array = matrix_filter_nonlinear(image_array, matrix, stat_func_map[selected])
        elif domena == "Sled snímků":
            if not self.sequence_images:
                messagebox.showwarning("Chyba", "Musíš nahrát více obrázků pro sled snímků.")
                return

            img_arrays = [np.array(img.resize(self.current_image.size)) for img in self.sequence_images]
            base_img = np.array(self.current_image)

            all_imgs = [base_img] + img_arrays

            if not all(img.shape == base_img.shape for img in all_imgs):
                messagebox.showerror("Chyba", "Všechny obrázky musí mít stejnou velikost.")
                return

            combined = np.mean([img.astype(np.float32) for img in all_imgs], axis=0).astype(np.uint8)
            filtered_array = combined
        elif domena == "Frekvenční":
            try:
                cutoff = int(self.f_width_entry.get())
            except Exception as e:
                messagebox.showerror("Chybný vstup")
            try:
                # knihovnová verze
                if self.use_lib.get():
                    milliseconds = int(time() * 1000)
                    filtered_array = apply_frequency_filter_lib(image_array, cutoff, filter_type=self.hl_combo.get())
                    print(int(time() * 1000) - milliseconds)
                
                # ruční verze
                else:
                    milliseconds = int(time() * 1000)
                    filtered_array = apply_frequency_filter_manual(image_array, cutoff, filter_type=self.hl_combo.get())
                    print(int(time() * 1000) - milliseconds)
            except Exception as e:
                messagebox.showerror("Chyba při filtru", str(e))
                return
            
        elif domena == "Frekvenční - fft":
            try:
                cutoff = int(self.f_width_entry.get())
            except Exception as e:
                messagebox.showerror("Chybný vstup")
            try:
                # knihovnová verze
                if self.use_lib.get():
                    milliseconds = int(time() * 1000)
                    filtered_array = apply_frequency_filter_lib_fft_new(image_array, cutoff, filter_type=self.hl_combo.get())
                    print(int(time() * 1000) - milliseconds)
                
                # ruční verze
                else:
                    print("tu jsem")
                    milliseconds = int(time() * 1000)
                    filtered_array = apply_frequency_filter_manual_fft(image_array, cutoff, filter_type=self.hl_combo.get())
                    print(int(time() * 1000) - milliseconds)
            except Exception as e:
                messagebox.showerror("Chyba při filtru", str(e))
                return

        self.current_image = Image.fromarray(filtered_array.astype(np.uint8))
        display_image = self.current_image.copy()
        display_image.thumbnail((500, 500))
        filtered_photo = ImageTk.PhotoImage(display_image)

        if hasattr(self, 'filtered_label'):
            self.filtered_label.config(image=filtered_photo)
            self.filtered_label.image = filtered_photo
        else:
            self.filtered_label = tk.Label(self.image_frame, image=filtered_photo)
            self.filtered_label.image = filtered_photo
            self.filtered_label.pack()

    def aktualizuj_viditelnost(self, *args):
        typ_filtru = self.filter_type_var.get()
        domena = self.domain_var.get()

        for widget in [self.edit_matrix_button, self.divisor_label, self.divisor_entry,
                       self.stat_function_label, self.stat_function_combo, self.hl_label, self.hl_combo, self.upload_button2, self.f_width_label, self.f_width_entry, self.filter_type_combo, self.common_filters_button, self.use_lib_checkbox, self.bw_checkbox]:
            widget.pack_forget()

        if domena == "Frekvenční" or domena == "Frekvenční - fft":
            self.bw_checkbox.pack()
            self.use_lib_checkbox.pack()
            self.hl_label.pack()
            self.hl_combo.pack()
            self.f_width_label.pack()
            self.f_width_entry.pack()

        if domena == "Sled snímků":
            self.upload_button2.pack()

        if domena == "Prostorová":
            self.bw_checkbox.pack()
            self.filter_type_combo.pack()
            self.edit_matrix_button.pack()
            self.common_filters_button.pack()
            if typ_filtru == "Lineární":
                self.divisor_label.pack()
                self.divisor_entry.pack()
            elif typ_filtru == "Nelineární":
                self.stat_function_label.pack()
                self.stat_function_combo.pack()