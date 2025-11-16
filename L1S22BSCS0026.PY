import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from skimage.util import random_noise
from skimage.transform import resize

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Example: preprocess first 5 images for demonstration
sample_images = x_train[:5]

# 1. Resizing (to 32x32)
resized_images = np.array([resize(img, (32, 32)) for img in sample_images])

# 2. Normalization (0-1)
normalized_images = sample_images / 255.0

# 3. Data Augmentation (rotation)
datagen = ImageDataGenerator(rotation_range=30)
augmented_images = np.array([datagen.random_transform(img.reshape(28,28,1)).reshape(28,28) for img in sample_images])

# 4. Grayscale (MNIST already grayscale, but example of scaling)
grayscale_images = sample_images / 255.0  # normalized grayscale

# 5. Noise Addition
noisy_images = np.array([random_noise(img, mode='gaussian', var=0.01) for img in sample_images])

# Plot example of before/after
fig, axs = plt.subplots(5, 6, figsize=(12,10))
techniques = ['Original', 'Resized', 'Normalized', 'Augmented', 'Grayscale', 'Noisy']

for i in range(5):  # images
    axs[i,0].imshow(sample_images[i], cmap='gray')
    axs[i,0].set_title('Original')
    axs[i,0].axis('off')
    
    axs[i,1].imshow(resized_images[i], cmap='gray')
    axs[i,1].set_title('Resized')
    axs[i,1].axis('off')
    
    axs[i,2].imshow(normalized_images[i], cmap='gray')
    axs[i,2].set_title('Normalized')
    axs[i,2].axis('off')
    
    axs[i,3].imshow(augmented_images[i], cmap='gray')
    axs[i,3].set_title('Augmented')
    axs[i,3].axis('off')
    
    axs[i,4].imshow(grayscale_images[i], cmap='gray')
    axs[i,4].set_title('Grayscale')
    axs[i,4].axis('off')
    
    axs[i,5].imshow(noisy_images[i], cmap='gray')
    axs[i,5].set_title('Noisy')
    axs[i,5].axis('off')

plt.tight_layout()
plt.show()
