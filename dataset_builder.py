import os
from tqdm import tqdm
import numpy as np

from feature_extractor import VGGFeatureExtractor
from utils import get_image_files, load_image_cv2, save_dataset, validate_paths


class DatasetBuilder:
    """
    Builds a dataset of image features for similarity search.
    """

    def __init__(self, device=None):
        """
        Initialize the dataset builder.

        Args:
            device: torch device ('cuda' or 'cpu'). If None, auto-detects.
        """
        self.feature_extractor = VGGFeatureExtractor(device=device)

    def build_dataset(
        self,
        data_path,
        output_path="./datasets",
        filename_prefix="image_dataset",
        batch_size=32,
    ):
        """
        Build dataset from images in a directory.

        Args:
            data_path (str): Path to directory containing images
            output_path (str): Directory to save the dataset
            filename_prefix (str): Prefix for the dataset filename
            batch_size (int): Number of images to process before saving (for memory management)

        Returns:
            str: Path to the saved dataset file
        """
        # Validate paths
        validation = validate_paths(data_path=data_path)
        if not validation["data_path"]["exists"]:
            raise ValueError(f"Data path {data_path} does not exist")
        if not validation["data_path"]["is_dir"]:
            raise ValueError(f"Data path {data_path} is not a directory")

        # Get image files
        image_files = get_image_files(data_path)
        if not image_files:
            raise ValueError(f"No image files found in {data_path}")

        # Extract features
        print(f"Extracting features for {len(image_files)} images...")
        dataset = self._extract_features_batch(image_files, batch_size)

        # Save dataset
        dataset_path = save_dataset(dataset, output_path, filename_prefix)

        print(f"Dataset creation completed!")
        print(f"Total images processed: {len(dataset)}")
        print(f"Feature dimension: {len(dataset[0][1]) if dataset else 'N/A'}")

        return dataset_path

    def _extract_features_batch(self, image_files, batch_size):
        """
        Extract features from images in batches.

        Args:
            image_files (list): List of image file paths
            batch_size (int): Batch size for processing

        Returns:
            list: List of tuples (image_path, features)
        """
        dataset = []
        failed_images = []

        for i in tqdm(
            range(0, len(image_files), batch_size), desc="Processing batches"
        ):
            batch_files = image_files[i : i + batch_size]

            for image_file in tqdm(
                batch_files, desc=f"Batch {i//batch_size + 1}", leave=False
            ):
                try:
                    # Load image
                    image = load_image_cv2(image_file)

                    # Extract features
                    features = self.feature_extractor.extract_features(image)

                    # Add to dataset
                    dataset.append((image_file, features))

                except Exception as e:
                    print(f"Error processing {image_file}: {str(e)}")
                    failed_images.append(image_file)

        if failed_images:
            print(f"Failed to process {len(failed_images)} images:")
            for failed_file in failed_images[:5]:  # Show first 5 failed files
                print(f"  - {failed_file}")
            if len(failed_images) > 5:
                print(f"  ... and {len(failed_images) - 5} more")

        return dataset

    def add_images_to_dataset(self, dataset_path, new_image_paths, output_path=None):
        """
        Add new images to an existing dataset.

        Args:
            dataset_path (str): Path to existing dataset
            new_image_paths (list): List of new image file paths
            output_path (str, optional): Path to save updated dataset.
                                       If None, overwrites existing dataset.

        Returns:
            str: Path to the updated dataset file
        """
        from utils import load_dataset

        # Load existing dataset
        existing_files, existing_features = load_dataset(dataset_path)

        # Extract features for new images
        print(f"Adding {len(new_image_paths)} new images to dataset...")
        new_dataset = self._extract_features_batch(new_image_paths, batch_size=32)

        # Combine datasets
        combined_dataset = list(zip(existing_files, existing_features)) + new_dataset

        # Save updated dataset
        if output_path is None:
            output_path = os.path.dirname(dataset_path)
            filename_prefix = os.path.basename(dataset_path).replace(".pkl", "_updated")
        else:
            filename_prefix = "updated_dataset"

        updated_dataset_path = save_dataset(
            combined_dataset, output_path, filename_prefix
        )

        print(f"Updated dataset saved with {len(combined_dataset)} total images")
        return updated_dataset_path


def main():
    """
    Example usage of the DatasetBuilder.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Build image feature dataset")
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to directory containing images",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./datasets",
        help="Directory to save the dataset",
    )
    parser.add_argument(
        "--filename_prefix",
        type=str,
        default="image_dataset",
        help="Prefix for the dataset filename",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for processing images"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default=None,
        help="Device to use for feature extraction",
    )

    args = parser.parse_args()

    # Create dataset builder
    builder = DatasetBuilder(device=args.device)

    # Build dataset
    try:
        dataset_path = builder.build_dataset(
            data_path=args.data_path,
            output_path=args.output_path,
            filename_prefix=args.filename_prefix,
            batch_size=args.batch_size,
        )
        print(f"\nDataset successfully created at: {dataset_path}")

    except Exception as e:
        print(f"Error creating dataset: {str(e)}")


if __name__ == "__main__":
    main()
