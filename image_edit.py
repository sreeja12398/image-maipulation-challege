import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Automatically find the project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths
input_path = os.path.join(project_root, "original_images", "example.jpg")
output_folder = os.path.join(project_root, "output_images")

# Make sure output folder exists
os.makedirs(output_folder, exist_ok=True)

# 1. Load the image
image = cv2.imread(input_path)
if image is None:
 FileNotFoundError(f"Could not load image from {input_path}")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Display grayscale
plt.imshow(gray_image, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

# 4. Crop image
cropped_image = image_rgb[100:300, 200:400]
plt.imshow(cropped_image)
plt.title("Cropped Image")
plt.axis('off')
plt.show()

# 5. Rotate by 45 degrees
(h, w) = image.shape[:2]
center = (w // 2, h // 2)
rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated_image = cv2.warpAffine(image_rgb, rotation_matrix, (w, h))
plt.imshow(rotated_image)
plt.title("Rotated Image")
plt.axis('off')
plt.show()

# 6. Increase brightness
bright_image = cv2.convertScaleAbs(image_rgb, alpha=1, beta=50)
plt.imshow(bright_image)
plt.title("Brightened Image")
plt.axis('off')
plt.show()

# 7. Save outputs
cv2.imwrite(os.path.join(output_folder, "grayscale.jpg"), gray_image)
cv2.imwrite(os.path.join(output_folder, "cropped.jpg"), cv2.cvtColor(cropped_image, cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_folder, "rotated.jpg"), cv2.cvtColor(rotated_image, cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_folder, "brightened.jpg"), cv2.cvtColor(bright_image, cv2.COLOR_RGB2BGR))

print("✅ All transformed images saved in output_images folder.")
