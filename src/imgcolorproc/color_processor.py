
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Union, Any

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from sklearn.cluster import KMeans


class ColorProcessor:
    """A class for processing and analyzing colors in images."""

    def __init__(self, image_path: Union[str, Path]):
        """
        Initialize the ColorProcessor with an image.

        Args:
            image_path: Path to the image file.
        """
        self.image_path = Path(image_path)
        self.image = Image.open(self.image_path)
        self.pixels = np.array(self.image)
        self.dominant_colors = None
        self.color_distribution = None

    def get_image_size(self) -> Tuple[int, int]:
        """Get the dimensions of the image.

        Returns:
            Tuple of (width, height) in pixels.
        """
        return self.image.size

    def get_dominant_colors(self, n_colors: int = 5) -> List[Tuple[int, int, int]]:
        """
        Extract the dominant colors from the image using K-means clustering.

        Args:
            n_colors: Number of dominant colors to extract.

        Returns:
            List of RGB tuples representing the dominant colors.
        """
        # Initialize default values
        self.dominant_colors = np.array([[0, 0, 0]] * n_colors)
        self.color_distribution = np.ones(n_colors) / n_colors

        try:
            # Reshape the image to be a list of pixels
            pixels = self.pixels.reshape(-1, 3)

            # Use K-means to find the most common colors
            kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
            kmeans.fit(pixels)

            # Get the cluster centers (the dominant colors)
            self.dominant_colors = kmeans.cluster_centers_.astype(int)

            # Calculate the distribution of colors
            _, counts = np.unique(kmeans.labels_, return_counts=True)
            self.color_distribution = counts / counts.sum()

        except Exception as e:
            print(f"Warning: Could not calculate dominant colors: {str(e)}")

        return [tuple(color) for color in self.dominant_colors]

    def plot_color_distribution(self, n_colors: int = 10, figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
        """
        Plot the color distribution of the image.

        Args:
            n_colors: Number of dominant colors to display.
            figsize: Size of the figure (width, height) in inches.

        Returns:
            Matplotlib figure object.
        """
        # Ensure we have valid data
        if self.dominant_colors is None or self.color_distribution is None or len(self.dominant_colors) < n_colors:
            self.get_dominant_colors(n_colors)

        # Ensure we have valid data after getting colors
        if self.dominant_colors is None or self.color_distribution is None:
            # Create a simple error plot if we can't process the image
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'Could not process image',
                   ha='center', va='center', fontsize=12)
            ax.axis('off')
            return fig

        # Get the data we'll use for plotting
        colors = self.dominant_colors[:n_colors]
        distribution = self.color_distribution[:min(n_colors, len(self.color_distribution))]

        # Create a figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        try:
            # Plot the image
            ax1.imshow(self.image)
            ax1.axis('off')
            ax1.set_title('Original Image')

            # Plot the color distribution
            color_hex = [to_hex(np.clip(color/255, 0, 1)) for color in colors]
            bars = ax2.bar(range(len(distribution)), distribution, color=color_hex)

            # Set x-ticks and labels
            ax2.set_xticks(range(len(colors)))
            ax2.set_xticklabels([f'#{r:02x}{g:02x}{b:02x}' for r, g, b in colors],
                              rotation=45, ha='right')
            ax2.set_ylabel('Proportion')
            ax2.set_title('Color Distribution')

            # Add the RGB values as text on the bars
            for i, (rect, color) in enumerate(zip(bars, colors)):
                height = rect.get_height()
                if i < len(distribution):
                    ax2.text(rect.get_x() + rect.get_width()/2., height,
                           f'RGB{tuple(color)}',
                           ha='center', va='bottom', rotation=90, fontsize=8)

            plt.tight_layout()

        except Exception as e:
            # If plotting fails, show an error message
            for ax in [ax1, ax2]:
                ax.clear()
                ax.text(0.5, 0.5, f'Error: {str(e)}',
                       ha='center', va='center', fontsize=10)
                ax.axis('off')

        return fig

    def save_color_palette(self, output_path: Union[str, Path], n_colors: int = 5,
                          palette_size: Tuple[int, int] = (500, 100)) -> None:
        """
        Save a color palette image showing the dominant colors.

        Args:
            output_path: Path to save the palette image.
            n_colors: Number of colors to include in the palette.
            palette_size: Size of the output palette image (width, height).
        """
        try:
            if self.dominant_colors is None or len(self.dominant_colors) < n_colors:
                self.get_dominant_colors(n_colors)

            colors = self.dominant_colors[:n_colors] if self.dominant_colors is not None else [(0, 0, 0)] * n_colors
            width, height = palette_size
            color_width = max(1, width // n_colors)

            # Create a new image for the palette
            palette = Image.new('RGB', (width, height))
            draw = ImageDraw.Draw(palette)

            # Draw each color as a rectangle
            for i, color in enumerate(colors):
                x0 = i * color_width
                x1 = (i + 1) * color_width if i < n_colors - 1 else width
                draw.rectangle([x0, 0, x1, height], fill=tuple(color))

            # Ensure the output directory exists
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save the palette
            palette.save(str(output_path))
        except Exception as e:
            print(f"Error saving color palette: {str(e)}")


def process_image(image_path: Union[str, Path], n_colors: int = 5,
                 output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Process an image to extract and visualize its color distribution.

    Args:
        image_path: Path to the input image.
        n_colors: Number of dominant colors to extract.
        output_dir: Directory to save output files. If None, no files are saved.

    Returns:
        Dictionary containing the dominant colors and their distribution.
    """
    processor = ColorProcessor(image_path)

    # Get image information
    width, height = processor.get_image_size()

    # Get dominant colors
    dominant_colors = processor.get_dominant_colors(n_colors)

    # Create output dictionary
    result: Dict[str, Any] = {
        'image_path': str(image_path),
        'dimensions': {'width': width, 'height': height},
        'dominant_colors': []
    }

    # Add dominant colors information
    if processor.dominant_colors is not None and processor.color_distribution is not None:
        result['dominant_colors'] = [
            {'rgb': tuple(color), 'proportion': float(prop)}
            for color, prop in zip(processor.dominant_colors, processor.color_distribution)
            if color is not None and prop is not None
        ]

    # Save visualizations if output directory is provided
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save color distribution plot
        fig = processor.plot_color_distribution(n_colors)
        plot_path = output_dir / f"{Path(image_path).stem}_color_distribution.png"
        fig.savefig(plot_path, bbox_inches='tight', dpi=150)
        plt.close(fig)

        # Save color palette
        palette_path = output_dir / f"{Path(image_path).stem}_color_palette.png"
        processor.save_color_palette(palette_path, n_colors)

        result['output_files'] = {
            'color_distribution_plot': str(plot_path),
            'color_palette': str(palette_path)
        }

    return result
