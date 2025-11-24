import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tkinter import ttk


class ImageFilterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Beka Filter Application")
        self.root.geometry("1000x700")

        # Variables
        self.original_image = None
        self.filtered_image = None
        self.current_image_array = None

        # UI Setup
        self.setup_ui()

    def setup_ui(self):
        # Title
        title_label = tk.Label(self.root, text="Image Filter Application",
                               font=("Arial", 20, "bold"))
        title_label.pack(pady=10)

        # Button Frame
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        # Buttons
        load_btn = tk.Button(button_frame, text="Load Image",
                             command=self.load_image, width=15, height=2)
        load_btn.grid(row=0, column=0, padx=5)

        grayscale_btn = tk.Button(button_frame, text="Grayscale Filter",
                                  command=self.apply_grayscale, width=15, height=2)
        grayscale_btn.grid(row=0, column=1, padx=5)

        blur_btn = tk.Button(button_frame, text="Blur Filter",
                             command=self.apply_blur, width=15, height=2)
        blur_btn.grid(row=0, column=2, padx=5)

        edge_btn = tk.Button(button_frame, text="Edge Detection",
                             command=self.apply_edge_detection, width=15, height=2)
        edge_btn.grid(row=0, column=3, padx=5)

        reset_btn = tk.Button(button_frame, text="Reset Image",
                              command=self.reset_image, width=15, height=2)
        reset_btn.grid(row=0, column=4, padx=5)

        save_btn = tk.Button(button_frame, text="Save Image",
                             command=self.save_image, width=15, height=2)
        save_btn.grid(row=0, column=5, padx=5)

        # Image Display Frame
        display_frame = tk.Frame(self.root)
        display_frame.pack(pady=10, fill=tk.BOTH, expand=True)

        # Original Image Label
        self.original_label = tk.Label(display_frame, text="Original Image",
                                       font=("Arial", 12))
        self.original_label.grid(row=0, column=0, padx=10)

        # Filtered Image Label
        self.filtered_label = tk.Label(display_frame, text="Filtered Image",
                                       font=("Arial", 12))
        self.filtered_label.grid(row=0, column=1, padx=10)

        # Canvas for images
        self.original_canvas = tk.Label(display_frame, bg="gray")
        self.original_canvas.grid(row=1, column=0, padx=10, pady=5)

        self.filtered_canvas = tk.Label(display_frame, bg="gray")
        self.filtered_canvas.grid(row=1, column=1, padx=10, pady=5)

        # Status Bar
        self.status_label = tk.Label(self.root, text="Ready",
                                     relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")])

        if file_path:
            self.original_image = Image.open(file_path)
            self.current_image_array = np.array(self.original_image)
            self.display_image(self.original_image, self.original_canvas)
            self.filtered_canvas.config(image='', bg="gray")
            self.status_label.config(text=f"Loaded: {file_path}")

    def display_image(self, image, canvas):
        # Resize image to fit canvas
        display_size = (400, 400)
        image.thumbnail(display_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        canvas.config(image=photo, bg="white")
        canvas.image = photo

    def apply_grayscale(self):
        if self.current_image_array is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        # Grayscale conversion using luminosity method
        if len(self.current_image_array.shape) == 3:
            grayscale = np.dot(self.current_image_array[..., :3],
                               [0.2989, 0.5870, 0.1140])
            grayscale = grayscale.astype(np.uint8)
            # Convert back to RGB for display
            grayscale_rgb = np.stack([grayscale, grayscale, grayscale], axis=2)
            self.filtered_image = Image.fromarray(grayscale_rgb)
        else:
            self.filtered_image = Image.fromarray(self.current_image_array)

        self.display_image(self.filtered_image, self.filtered_canvas)
        self.status_label.config(text="Grayscale filter applied")

    def apply_blur(self):
        if self.current_image_array is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        # Box blur filter using convolution
        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)

        img_array = self.current_image_array.copy()
        height, width = img_array.shape[:2]
        pad = kernel_size // 2

        # Handle both grayscale and color images
        if len(img_array.shape) == 3:
            channels = img_array.shape[2]
            blurred = np.zeros_like(img_array)

            for c in range(channels):
                padded = np.pad(img_array[:, :, c], pad, mode='edge')
                for i in range(height):
                    for j in range(width):
                        region = padded[i:i + kernel_size, j:j + kernel_size]
                        blurred[i, j, c] = np.sum(region * kernel)
        else:
            padded = np.pad(img_array, pad, mode='edge')
            blurred = np.zeros_like(img_array)
            for i in range(height):
                for j in range(width):
                    region = padded[i:i + kernel_size, j:j + kernel_size]
                    blurred[i, j] = np.sum(region * kernel)

        self.filtered_image = Image.fromarray(blurred.astype(np.uint8))
        self.display_image(self.filtered_image, self.filtered_canvas)
        self.status_label.config(text="Blur filter applied")

    def apply_edge_detection(self):
        if self.current_image_array is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return

        # Sobel edge detection
        img_array = self.current_image_array.copy()

        # Convert to grayscale first
        if len(img_array.shape) == 3:
            gray = np.dot(img_array[..., :3], [0.2989, 0.5870, 0.1140])
        else:
            gray = img_array

        gray = gray.astype(np.float64)

        # Sobel kernels
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

        height, width = gray.shape
        edges = np.zeros_like(gray)
        padded = np.pad(gray, 1, mode='edge')

        for i in range(height):
            for j in range(width):
                region = padded[i:i + 3, j:j + 3]
                gx = np.sum(region * sobel_x)
                gy = np.sum(region * sobel_y)
                edges[i, j] = np.sqrt(gx ** 2 + gy ** 2)

        # Normalize to 0-255
        edges = (edges / edges.max() * 255).astype(np.uint8)

        # Convert to RGB for display
        edges_rgb = np.stack([edges, edges, edges], axis=2)
        self.filtered_image = Image.fromarray(edges_rgb)
        self.display_image(self.filtered_image, self.filtered_canvas)
        self.status_label.config(text="Edge detection applied")

    def reset_image(self):
        if self.original_image:
            self.display_image(self.original_image, self.original_canvas)
            self.filtered_canvas.config(image='', bg="gray")
            self.current_image_array = np.array(self.original_image)
            self.status_label.config(text="Image reset to original")
        else:
            messagebox.showwarning("Warning", "No image loaded!")

    def save_image(self):
        if self.filtered_image:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")])

            if file_path:
                self.filtered_image.save(file_path)
                self.status_label.config(text=f"Saved: {file_path}")
                messagebox.showinfo("Success", "Image saved successfully!")
        else:
            messagebox.showwarning("Warning", "No filtered image to save!")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageFilterApp(root)
    root.mainloop()