import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

from feature_extractor import VGGFeatureExtractor
from utils import load_dataset, load_image_cv2, validate_paths


class ImageSearchEngine:
    """
    Image similarity search engine using VGG16 features.
    """

    def __init__(self, dataset_path, device=None):
        """
        Initialize the search engine.

        Args:
            dataset_path (str): Path to the dataset pickle file
            device: torch device ('cuda' or 'cpu'). If None, auto-detects.
        """
        self.dataset_path = dataset_path
        self.feature_extractor = VGGFeatureExtractor(device=device)

        self.image_files, self.image_features = load_dataset(dataset_path)
        self.image_features = np.array(self.image_features)

        print(f"Search engine initialized with {len(self.image_files)} images")

    def search_similar(self, query_image_path, top_k=5, distance_metric="cosine"):
        """
        Search for similar images.

        Args:
            query_image_path (str): Path to query image
            top_k (int): Number of similar images to return
            distance_metric (str): Distance metric ('cosine' or 'euclidean')

        Returns:
            tuple: (similar_image_paths, distances, query_features)
        """
        if not os.path.exists(query_image_path):
            raise ValueError(f"Query image {query_image_path} does not exist")

        query_image = load_image_cv2(query_image_path)
        query_features = self.feature_extractor.extract_features(query_image)

        if distance_metric == "cosine":
            similarities = np.dot(self.image_features, query_features)
            distances = 1 - similarities
        elif distance_metric == "euclidean":
            distances = np.linalg.norm(self.image_features - query_features, axis=1)
        else:
            raise ValueError(f"Unsupported distance metric: {distance_metric}")

        sorted_indices = np.argsort(distances)

        query_basename = os.path.basename(query_image_path)
        filtered_indices = []
        for idx in sorted_indices:
            if os.path.basename(self.image_files[idx]) != query_basename:
                filtered_indices.append(idx)
            if len(filtered_indices) >= top_k:
                break

        similar_paths = [self.image_files[i] for i in filtered_indices]
        similar_distances = [distances[i] for i in filtered_indices]

        return similar_paths, similar_distances, query_features

    def visualize_results(
        self,
        query_image_path,
        top_k=5,
        figsize=(12, 8),
        distance_metric="cosine",
        save_path=None,
    ):
        """
        Visualize search results.

        Args:
            query_image_path (str): Path to query image
            top_k (int): Number of similar images to show
            figsize (tuple): Figure size for matplotlib
            distance_metric (str): Distance metric to use
            save_path (str, optional): Path to save the visualization
        """
        similar_paths, distances, _ = self.search_similar(
            query_image_path, top_k, distance_metric
        )

        fig, axes = plt.subplots(1, top_k + 1, figsize=figsize)
        if top_k == 0:
            axes = [axes]

        query_image = cv2.imread(query_image_path)
        query_image_rgb = cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB)
        axes[0].imshow(query_image_rgb)
        axes[0].set_title("Query Image", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        for i, (img_path, distance) in enumerate(zip(similar_paths, distances)):
            if i >= top_k:
                break

            try:
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[i + 1].imshow(img_rgb)
                axes[i + 1].set_title(f"#{i+1}\nDist: {distance:.3f}", fontsize=10)
                axes[i + 1].axis("off")
            except Exception as e:
                axes[i + 1].text(
                    0.5,
                    0.5,
                    f"Error loading\n{os.path.basename(img_path)}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
                axes[i + 1].set_title(f"#{i+1}\nError", fontsize=10)
                axes[i + 1].axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Visualization saved to: {save_path}")

        plt.show()

        return similar_paths, distances

    def get_statistics(self):
        """
        Get statistics about the search engine.

        Returns:
            dict: Dictionary with statistics
        """
        return {
            "total_images": len(self.image_files),
            "feature_dimension": (
                self.image_features.shape[1] if len(self.image_features) > 0 else 0
            ),
            "dataset_path": self.dataset_path,
            "memory_usage_mb": self.image_features.nbytes / (1024 * 1024),
        }

    def search_by_features(self, query_features, top_k=5, distance_metric="cosine"):
        """
        Search using pre-computed features.

        Args:
            query_features (np.ndarray): Query feature vector
            top_k (int): Number of similar images to return
            distance_metric (str): Distance metric to use

        Returns:
            tuple: (similar_image_paths, distances)
        """
        if distance_metric == "cosine":
            similarities = np.dot(self.image_features, query_features)
            distances = 1 - similarities
        elif distance_metric == "euclidean":
            distances = np.linalg.norm(self.image_features - query_features, axis=1)
        else:
            raise ValueError(f"Unsupported distance metric: {distance_metric}")

        top_indices = np.argsort(distances)[:top_k]
        similar_paths = [self.image_files[i] for i in top_indices]
        similar_distances = [distances[i] for i in top_indices]

        return similar_paths, similar_distances


def main():
    """
    Example usage of the ImageSearchEngine.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Search for similar images")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the dataset pickle file",
    )
    parser.add_argument(
        "--query_image", type=str, required=True, help="Path to query image"
    )
    parser.add_argument(
        "--top_k", type=int, default=5, help="Number of similar images to return"
    )
    parser.add_argument(
        "--distance_metric",
        type=str,
        choices=["cosine", "euclidean"],
        default="cosine",
        help="Distance metric to use",
    )
    parser.add_argument(
        "--save_visualization",
        type=str,
        default=None,
        help="Path to save visualization (optional)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default=None,
        help="Device to use for feature extraction",
    )

    args = parser.parse_args()

    try:
        search_engine = ImageSearchEngine(args.dataset_path, device=args.device)

        stats = search_engine.get_statistics()
        print("Search Engine Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print()

        similar_paths, distances = search_engine.visualize_results(
            args.query_image,
            top_k=args.top_k,
            distance_metric=args.distance_metric,
            save_path=args.save_visualization,
        )

        print("Search Results:")
        print(f"Query: {args.query_image}")
        for i, (path, dist) in enumerate(zip(similar_paths, distances)):
            print(f"  {i+1}. {os.path.basename(path)} (distance: {dist:.4f})")

    except Exception as e:
        print(f"Error during search: {str(e)}")


if __name__ == "__main__":
    main()
