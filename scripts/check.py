from PIL import Image
import numpy as np

img = Image.open("images/0.png").convert("RGBA")

print("Dimensions: ", img.size)
print("Mode: ", img.mode)

pixels = np.array(img)
print("Array shape: ", pixels.shape)
print("First pixel: ", pixels[0, 0])
print("Unique colors: ", len(np.unique(pixels.reshape(-1, 4), axis=0)))
