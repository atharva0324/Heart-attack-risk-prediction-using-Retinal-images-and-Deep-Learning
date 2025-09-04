import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Define the new combined dataset path
dataset_path = "C:/Users/Zaid Chikte/Downloads/diabetic retina.v2i.folder"  # Ensure all images are moved here

# Get all image file paths from the combined folder
image_paths = glob.glob(os.path.join(dataset_path, "*.jpg"))

# Check if images are found
if len(image_paths) == 0:
    raise ValueError("No images found in the dataset folder. Check the path and image format!")

print(f"Total images found: {len(image_paths)}")

# Dummy Labels (Replace with actual labels if available)
labels = np.random.randint(0, 3, size=len(image_paths))  # Assuming 3 classes (Low, Medium, High Risk)

# Create DataFrame
df = pd.DataFrame({
    "Image_Path": image_paths,
    "Risk_Label": labels
})

# Train-test split
if len(df) > 1:  # Ensure there's more than 1 image
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["Risk_Label"], random_state=42)
else:
    print("Warning: Not enough samples for train-test split. Using entire dataset for training.")
    train_df = df
    test_df = df

# Print dataset sizes
print(f"Training images: {len(train_df)}")
print(f"Test images: {len(test_df)}")