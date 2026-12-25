# Daisy

An animated ASCII art scene based on an image. The program turns `pic.jpg` into a colorful, moving desktop view with a swaying landscape, floating particles, and butterflies.

## Features

- Converts an image into colorful ASCII-style artwork
- Animates the scene with wind, drifting petals and ash, and butterflies
- Supports a desktop window or terminal rendering
- Offers options for animation speed, colors, zoom, and other effects

## How to Run

### Requirements

- Python 3
- NumPy
- Pillow
- Tkinter (usually included with Python)

### Start the app

1. Open a terminal in the project folder.
2. Install the Python packages:

   ```bash
   python -m pip install numpy Pillow
   ```

3. Run the app:

   ```bash
   python daisy.py
   ```

The app uses `pic.jpg` by default. You can pass another image file as the first argument:

```bash
python daisy.py path/to/image.jpg
```

To render in the terminal instead of opening a window, add `--terminal`:

```bash
python daisy.py --terminal
```