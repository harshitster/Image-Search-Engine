# Image-Search-Engine

A PyTorch-based image similarity search system using VGG16 features. This system allows you to build a searchable database of images and find visually similar images using deep learning features.

## Features

- **VGG16 Feature Extraction**: Uses pretrained VGG16 model for robust image feature extraction
- **Efficient Search**: Fast similarity search using cosine or Euclidean distance
- **Batch Processing**: Memory-efficient batch processing for large image datasets
- **Visualization**: Built-in visualization of search results
- **Interactive Mode**: Command-line interactive search interface
- **GPU Support**: Automatic GPU detection and usage when available
- **Modular Design**: Clean, organized code structure for easy extension

## Installation

1. **Clone or download the repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **For GPU support** (optional, if you have CUDA installed):
   ```bash
   # Replace with appropriate CUDA version
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

## Quick Start

### 1. Basic Usage

```bash
# Build dataset and search in one command
python main.py --data_path /path/to/your/images --query_image /path/to/query.jpg

# Use existing dataset
python main.py --dataset_path dataset.pkl --query_image /path/to/query.jpg
```

### 2. Interactive Mode

```bash
python main.py --dataset_path dataset.pkl --interactive
```

### 3. Build Dataset Only

```bash
python main.py --data_path /path/to/your/images --build_only
```

## Detailed Usage

### Building a Dataset

First, you need to build a feature database from your images:

```python
from dataset_builder import DatasetBuilder

# Initialize builder
builder = DatasetBuilder()

# Build dataset
dataset_path = builder.build_dataset(
    data_path="/path/to/your/images",
    output_path="./datasets",
    filename_prefix="my_images",
    batch_size=32
)
```

**Command Line:**
```bash
python dataset_builder.py --data_path /path/to/images --output_path ./datasets
```

### Searching for Similar Images

Once you have a dataset, you can search for similar images:

```python
from image_search import ImageSearchEngine

# Initialize search engine
search_engine = ImageSearchEngine("./datasets/my_images_0.pkl")

# Search and visualize results
similar_paths, distances = search_engine.visualize_results(
    query_image_path="/path/to/query.jpg",
    top_k=5,
    distance_metric='cosine'
)
```

**Command Line:**
```bash
python image_search.py --dataset_path dataset.pkl --query_image query.jpg --top_k 5
```

### Programmatic Usage

```python
from feature_extractor import VGGFeatureExtractor
from image_search import ImageSearchEngine
import cv2

# Extract features from a single image
extractor = VGGFeatureExtractor()
image = cv2.imread("image.jpg")
features = extractor.extract_features(image)

# Search using the features
search_engine = ImageSearchEngine("dataset.pkl")
similar_paths, distances = search_engine.search_by_features(features, top_k=5)
```

## File Structure

```
image_search/
├── feature_extractor.py    # VGG16 feature extraction
├── dataset_builder.py      # Dataset creation and management
├── image_search.py         # Search engine and visualization
├── utils.py               # Utility functions
├── main.py                # Main example script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Module Descriptions

### `feature_extractor.py`
- **VGGFeatureExtractor**: Extracts normalized 4096-dimensional features using VGG16
- Handles preprocessing, GPU/CPU execution, and feature normalization
- Supports both PIL Images and OpenCV arrays

### `dataset_builder.py`
- **DatasetBuilder**: Creates feature datasets from image directories
- Batch processing for memory efficiency
- Error handling for corrupted images
- Support for adding images to existing datasets

### `image_search.py`
- **ImageSearchEngine**: Performs similarity search and visualization
- Supports cosine and Euclidean distance metrics
- Built-in matplotlib visualization
- Search statistics and performance metrics

### `utils.py`
- Image loading utilities
- Dataset save/load functions
- Path validation helpers
- File system utilities

### `main.py`
- Complete example usage
- Command-line interface
- Interactive search mode
- Integration of all components

## Configuration Options

### Distance Metrics
- **Cosine Distance** (default): Good for normalized features, focuses on direction
- **Euclidean Distance**: Standard L2 distance, considers magnitude

### Device Selection
- Automatic GPU detection
- Manual device specification: `--device cuda` or `--device cpu`
- CPU fallback for systems without GPU

### Batch Processing
- Configurable batch sizes for memory management
- Progress tracking with tqdm
- Error recovery for individual failed images

## Performance Tips

1. **GPU Usage**: Use GPU for faster feature extraction on large datasets
2. **Batch Size**: Adjust batch size based on available memory
3. **Image Format**: JPEG images are typically faster to load than PNG
4. **Feature Caching**: Build datasets once and reuse for multiple searches

## Examples

### Example 1: Fashion Dataset
```bash
# Build dataset from fashion images
python main.py --data_path ./fashion_images --output_path ./datasets --build_only

# Search for similar fashion items
python main.py --dataset_path ./datasets/image_features_0.pkl --query_image dress.jpg --top_k 10
```

### Example 2: Art Collection
```bash
# Interactive exploration of art collection
python main.py --dataset_path art_dataset.pkl --interactive
```

### Example 3: Product Catalog
```bash
# Build product dataset and search
python main.py --data_path ./products --query_image new_product.jpg --top_k 3
```

## Results

<img src="./results/result1.png" alt="output0" width="800">

<img src="./results/result2.png" alt="output0" width="800">

## Extending the System

### Custom Feature Extractors
```python
class CustomFeatureExtractor:
    def extract_features(self, image):
        # Your custom feature extraction logic
        return features
```

### Custom Distance Metrics
```python
def custom_distance(features1, features2):
    # Your custom distance calculation
    return distance
```

### Adding New Image Formats
Modify `utils.py` to support additional file extensions:
```python
extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
```

## Technical Details

- **Feature Dimension**: 4096 (VGG16 fc1 layer)
- **Supported Formats**: JPEG, PNG, BMP, TIFF
- **Memory Usage**: ~16MB per 1000 images (features only)
- **Processing Speed**: ~10-50 images/second (GPU), ~2-5 images/second (CPU)