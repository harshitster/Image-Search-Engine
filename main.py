"""
Image Similarity Search System - Main Example Script

This script demonstrates how to use the image similarity search system:
1. Build a dataset from images
2. Perform similarity searches
3. Visualize results

Author: Generated PyTorch conversion
"""

import os
import argparse
from pathlib import Path

from dataset_builder import DatasetBuilder
from image_search import ImageSearchEngine
from utils import validate_paths


def build_dataset_example(data_path, output_path="./datasets"):
    """
    Example: Build a dataset from images in a directory.

    Args:
        data_path (str): Path to directory containing images
        output_path (str): Directory to save the dataset

    Returns:
        str: Path to created dataset
    """
    print("=" * 60)
    print("BUILDING DATASET")
    print("=" * 60)

    builder = DatasetBuilder()

    dataset_path = builder.build_dataset(
        data_path=data_path,
        output_path=output_path,
        filename_prefix="image_features",
        batch_size=32,
    )

    return dataset_path


def search_example(dataset_path, query_image_path, top_k=5):
    """
    Example: Search for similar images.

    Args:
        dataset_path (str): Path to dataset file
        query_image_path (str): Path to query image
        top_k (int): Number of similar images to show
    """
    print("=" * 60)
    print("SEARCHING FOR SIMILAR IMAGES")
    print("=" * 60)

    search_engine = ImageSearchEngine(dataset_path)

    stats = search_engine.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        if key == "memory_usage_mb":
            print(f"  {key}: {value:.2f} MB")
        else:
            print(f"  {key}: {value}")

    print(f"\nSearching for images similar to: {query_image_path}")
    similar_paths, distances = search_engine.visualize_results(
        query_image_path, top_k=top_k, figsize=(15, 4), distance_metric="cosine"
    )

    print("\nDetailed Results:")
    print(f"Query: {os.path.basename(query_image_path)}")
    print("-" * 50)
    for i, (path, dist) in enumerate(zip(similar_paths, distances)):
        print(f"{i+1:2d}. {os.path.basename(path):30s} | Distance: {dist:.4f}")


def interactive_search(dataset_path):
    """
    Interactive search mode - allows user to input query images.

    Args:
        dataset_path (str): Path to dataset file
    """
    print("=" * 60)
    print("INTERACTIVE SEARCH MODE")
    print("=" * 60)

    search_engine = ImageSearchEngine(dataset_path)

    print("Enter image paths to search (or 'quit' to exit):")
    print("You can drag and drop image files into the terminal.")

    while True:
        query_path = input("\nQuery image path: ").strip().strip("'\"")

        if query_path.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not os.path.exists(query_path):
            print(f"Error: File '{query_path}' does not exist!")
            continue

        try:
            while True:
                try:
                    top_k = int(
                        input("Number of similar images to show (default 5): ") or "5"
                    )
                    if top_k > 0:
                        break
                    else:
                        print("Please enter a positive number!")
                except ValueError:
                    print("Please enter a valid number!")

            similar_paths, distances = search_engine.visualize_results(
                query_path, top_k=top_k, figsize=(min(15, 3 * (top_k + 1)), 4)
            )

            print(f"\nTop {len(similar_paths)} similar images:")
            for i, (path, dist) in enumerate(zip(similar_paths, distances)):
                print(f"  {i+1}. {os.path.basename(path)} (distance: {dist:.4f})")

        except Exception as e:
            print(f"Error during search: {str(e)}")


def main():
    """
    Main function with command line interface.
    """
    parser = argparse.ArgumentParser(
        description="Image Similarity Search System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build dataset and search
  python main.py --data_path /path/to/images --query_image /path/to/query.jpg
  
  # Search using existing dataset
  python main.py --dataset_path dataset.pkl --query_image /path/to/query.jpg
  
  # Interactive mode
  python main.py --dataset_path dataset.pkl --interactive
  
  # Build dataset only
  python main.py --data_path /path/to/images --build_only
        """,
    )

    parser.add_argument(
        "--data_path",
        type=str,
        help="Path to directory containing images (for building dataset)",
    )
    parser.add_argument(
        "--dataset_path", type=str, help="Path to existing dataset file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./datasets",
        help="Directory to save dataset (default: ./datasets)",
    )

    parser.add_argument(
        "--query_image", type=str, help="Path to query image for similarity search"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of similar images to return (default: 5)",
    )

    parser.add_argument(
        "--build_only",
        action="store_true",
        help="Only build dataset, don't perform search",
    )
    parser.add_argument(
        "--interactive", action="store_true", help="Enter interactive search mode"
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        help="Device to use (auto-detected if not specified)",
    )

    args = parser.parse_args()

    if not args.data_path and not args.dataset_path:
        parser.error("Must specify either --data_path or --dataset_path")

    if args.interactive and not args.dataset_path:
        parser.error("Interactive mode requires --dataset_path")

    try:
        dataset_path = args.dataset_path

        if args.data_path:
            dataset_path = build_dataset_example(args.data_path, args.output_path)

            if args.build_only:
                print(f"\nDataset built successfully: {dataset_path}")
                return

        if args.interactive:
            interactive_search(dataset_path)
            return

        if args.query_image:
            if not os.path.exists(args.query_image):
                print(f"Error: Query image '{args.query_image}' does not exist!")
                return

            search_example(dataset_path, args.query_image, args.top_k)
        else:
            print(f"Dataset ready at: {dataset_path}")
            print("Use --query_image to search or --interactive for interactive mode")

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
