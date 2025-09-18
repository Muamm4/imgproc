"""
Example usage of the Image Color Processor package.

This script demonstrates how to use the ColorProcessor class to analyze and visualize
the color distribution of an image.
"""
import os
from pathlib import Path
from imgcolorproc import ColorProcessor, process_image

def main():
    # Example image path (replace with your own image path)
    image_path = "example.jpg"

    # Check if the example image exists
    if not os.path.exists(image_path):
        print(f"Error: Could not find {image_path}. Please provide a valid image path.")
        print("You can download a sample image and place it in the examples directory.")
        return

    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    print(f"Analyzing image: {image_path}")

    # Option 1: Use the high-level process_image function
    print("\nUsing process_image function:")
    result = process_image(image_path, n_colors=5, output_dir=output_dir)

    print(f"\nImage dimensions: {result['dimensions']['width']}x{result['dimensions']['height']}")
    print("\nDominant colors and their proportions:")
    for i, color_info in enumerate(result['dominant_colors'], 1):
        rgb = color_info['rgb']
        prop = color_info['proportion']
        print(f"  {i}. RGB{rgb} - {prop:.1%}")

    # Option 2: Use the ColorProcessor class directly for more control
    print("\nUsing ColorProcessor class:")
    processor = ColorProcessor(image_path)

    # Get dominant colors
    n_colors = 5
    dominant_colors = processor.get_dominant_colors(n_colors)
    print(f"\nTop {n_colors} dominant colors:")
    for i, color in enumerate(dominant_colors, 1):
        print(f"  {i}. RGB{color}")

    # Plot and save the color distribution
    output_path = output_dir / "color_distribution.png"
    fig = processor.plot_color_distribution(n_colors=n_colors)
    fig.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"\nColor distribution plot saved to: {output_path}")

    # Save a color palette
    palette_path = output_dir / "color_palette.png"
    processor.save_color_palette(palette_path, n_colors=n_colors)
    print(f"Color palette saved to: {palette_path}")

    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
