# hex-mediapipe

Hand-controlled real-time webcam effects using Python, OpenCV, and MediaPipe. Draw a portal with your hands to apply effects only inside it, or use full-frame preview. This version extends the original [RetroLens](https://github.com/syahdanfx/Retrolens) with six creative filters, a preview mode, and support for the newer MediaPipe Tasks API.

## Setup

1. Install Python and create a virtual environment using `python -m venv .venv`.
2. Activate it, then run `python -m pip install -r requirements.txt`.
3. For MediaPipe Tasks, download the Hand Landmarker model from the [official model guide](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and save it as `hand_landmarker.task` beside `hex_mediapipe.py`. The model is not bundled here; check its terms at the source. The program can also use the legacy MediaPipe Hands API when available.
4. Run `python hex_mediapipe.py`. Allow camera access if prompted.

Tested locally on Windows with Python 3.15.3, OpenCV 5.1.0, MediaPipe 1.5.0 and NumPy 2.5.5. Availability of wheels depends on platform and Python version. Webcam behavior was not verified in the headless smoke test.

## Controls

| Input | Effect |
| --- | --- |
| Spread hands | Draw a filtered portal |
| Pinch thumb and pinky | Cycle filters |
| Two closed fists or `C` | Toggle 2D / multi-portal 3D-labelled mode |
| `N` / `P` | Next / previous filter |
| `F` | Jump to the creative filters |
| `V` | Toggle full-frame preview |
| `S` | Save a screenshot in the working directory |
| `Q` | Quit |

## Filters

Original: Dual Tone, Thermal, Sketch, Pixelate, Glitch, Invert, Red Channel, Edge, Blur, Cartoon, Rainbow Wave.

Added: Kaleidoscope, Topography, Newsprint, Cyanotype, Film Glow, Pocket Digicam.

## Verification

`python hex_mediapipe.py --self-test` initializes MediaPipe, processes synthetic frames and verifies all 17 filter outputs without accessing the webcam. Run it after placing the model file beside the script (Tasks API).

Frames are processed locally; the script has no upload or network code. Screenshots are saved only with the explicit `S` control.

## Credits and license

Derived from [RetroLens by Sy4hdan](https://github.com/syahdanfx/Retrolens). Original MIT copyright and permission notice retained in [LICENSE](LICENSE). MediaPipe and OpenCV are separate third-party dependencies. The pretrained model is downloaded separately from its provider.
