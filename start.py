import tkinter as tk
from filter_gui import FilterGUI

if __name__ == "__main__":
    print("Program started")
    root = tk.Tk()
    app = FilterGUI(root)
    root.mainloop()