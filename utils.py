import os
import cv2
from PIL import Image
from tqdm import tqdm
import pickle


def get_image_files(data_path, extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
    """
    Get all image files from a directory.

    Args:
        data_path (str): Path to the directory containing images
        extensions (tuple): Tuple of valid image extensions

    Returns:
        list: List of image file paths
    """
    if not os.path.exists(data_path):
        raise ValueError(f"Directory {data_path} does not exist")

    image_files = []

    print(f"Scanning directory: {data_path}")
    for filename in tqdm(os.listdir(data_path), desc="Finding images"):
        if filename.lower().endswith(extensions):
            image_file = os.path.join(data_path, filename)
            image_files.append(image_file)

    print(f"Found {len(image_files)} image files")
    return image_files


def load_image_cv2(image_path):
    """
    Load image using OpenCV.

    Args:
        image_path (str): Path to image file

    Returns:
        numpy.ndarray: Image in BGR format
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    return image


def load_image_pil(image_path):
    """
    Load image using PIL.

    Args:
        image_path (str): Path to image file

    Returns:
        PIL.Image: Image object
    """
    try:
        image = Image.open(image_path).convert("RGB")
        return image
    except Exception as e:
        raise ValueError(f"Could not load image {image_path}: {str(e)}")


def save_dataset(dataset, output_path, filename_prefix="dataset"):
    """
    Save dataset to pickle file.

    Args:
        dataset (list): List of tuples (image_path, features)
        output_path (str): Directory to save the dataset
        filename_prefix (str): Prefix for the filename

    Returns:
        str: Path to saved file
    """
    os.makedirs(output_path, exist_ok=True)

    count = 0
    while True:
        filename = f"{filename_prefix}_{count}.pkl"
        file_path = os.path.join(output_path, filename)
        if not os.path.exists(file_path):
            break
        count += 1

    with open(file_path, "wb") as file:
        pickle.dump(dataset, file)

    print(f"Dataset saved to: {file_path}")
    return file_path


def load_dataset(dataset_path):
    """
    Load dataset from pickle file.

    Args:
        dataset_path (str): Path to the dataset pickle file

    Returns:
        tuple: (image_files, image_features)
    """
    if not os.path.exists(dataset_path):
        raise ValueError(f"Dataset file {dataset_path} does not exist")

    with open(dataset_path, "rb") as file:
        dataset = pickle.load(file)

    image_files, image_features = zip(*dataset)

    print(f"Loaded dataset with {len(image_files)} images from: {dataset_path}")
    return list(image_files), list(image_features)


def validate_paths(data_path=None, output_path=None, dataset_path=None):
    """
    Validate that paths exist and are accessible.

    Args:
        data_path (str, optional): Path to image directory
        output_path (str, optional): Path to output directory
        dataset_path (str, optional): Path to dataset file

    Returns:
        dict: Dictionary of validation results
    """
    results = {}

    if data_path:
        results["data_path"] = {
            "exists": os.path.exists(data_path),
            "is_dir": os.path.isdir(data_path) if os.path.exists(data_path) else False,
            "readable": (
                os.access(data_path, os.R_OK) if os.path.exists(data_path) else False
            ),
        }

    if output_path:
        results["output_path"] = {
            "exists": os.path.exists(output_path),
            "is_dir": (
                os.path.isdir(output_path) if os.path.exists(output_path) else False
            ),
            "writable": (
                os.access(output_path, os.W_OK)
                if os.path.exists(output_path)
                else False
            ),
        }

    if dataset_path:
        results["dataset_path"] = {
            "exists": os.path.exists(dataset_path),
            "is_file": (
                os.path.isfile(dataset_path) if os.path.exists(dataset_path) else False
            ),
            "readable": (
                os.access(dataset_path, os.R_OK)
                if os.path.exists(dataset_path)
                else False
            ),
        }

    return results
