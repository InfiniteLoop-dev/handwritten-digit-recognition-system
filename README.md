# Handwritten Digit Recognition

Draw a digit or upload an image to see the predicted digit and the probability assigned to each class from 0 to 9. This Python desktop app runs locally using either a convolutional neural network (CNN) or a multilayer perceptron (MLP).

**My role was system integration.** I connected the drawing canvas and image uploads to the models, validated predictions, and integrated local history. My teammates supplied the original preprocessing routine, trained models, and history module.

![The app recognizes a drawn 2. The left panel shows the input, the middle panel shows class probabilities, and the right panel lists recent predictions.](docs/preview.png)

*The CNN running on a sample drawn with simulated mouse strokes. The desktop interface is in Chinese.*

## Why centering mattered

The CNN scored **98.84%** on the standard MNIST test set. When I passed the same digits through the app's image preprocessing, accuracy dropped to **94.89%**. The first version centered the bounding box around each digit. For a digit like 7, the heavy top stroke can leave most of the ink above the center of that box.

I added a [centering step](preprocessing.py) that uses pixel intensity to find the center of mass of the strokes. It shifts the digit toward the middle of the 28 × 28 image without clipping any ink. With the same model weights, the CNN correctly classified **334 more images** and the MLP classified **1,687 more**.

| Input to the model | CNN | MLP |
| --- | ---: | ---: |
| Standard MNIST, normalized | 98.84% | 96.97% |
| Simulated upload, bounding box centered | 94.89% | 77.96% |
| Simulated upload, ink centered (current app) | **98.23%** | **94.83%** |

All three runs used the same 10,000 MNIST test images. I used these results to refine preprocessing, so the upload comparison is exploratory. Accuracy on new handwriting or phone photos remains unmeasured.

## Run locally

Tested on Windows with 64-bit Python 3.12, Tkinter, and the Microsoft Visual C++ x64 runtime. Both model files are included. Once the dependencies are installed, recognition works offline.

```powershell
git clone https://github.com/InfiniteLoop-dev/handwritten-digit-recognition-system.git
cd handwritten-digit-recognition-system
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

Draw one digit on the left and click the blue button to recognize it. Below the canvas, the left button opens an image and the middle button clears the drawing. For uploads, use a plain background with space around a single digit. The app does not split multi-digit numbers.

The CNN runs by default. Use `.\start.cmd --model mlp` to try the MLP. The separate `--demo` mode always returns 7 and keeps its history in memory.

## How predictions reach the screen

- [The predictor](predictor.py) loads one model at startup, checks the input shape and pixel range, then validates all ten output probabilities.
- [The recognition callback](main.py) saves each successful prediction once. If saving fails, the [interface](gui.py) still shows the prediction and a warning.
- [Local history](history.py) stores the digit, confidence, and timestamp in `history.json`. It never saves the input image. Both models share the file, so run one instance at a time.

## Tests and evaluation

```powershell
.\.venv312\Scripts\python.exe -m unittest -v
.\.venv312\Scripts\python.exe evaluate.py
.\.venv312\Scripts\python.exe evaluate.py --uploads
```

The 36 tests cover prediction validation, real model inference, GUI interactions, and history persistence. GUI tests require a desktop session. Tests use temporary history files.

[The evaluation script](evaluate.py) downloads MNIST on first use and compares both models. The default run reproduces the first row of the table. `--uploads` reproduces the last row. The middle row uses `process_canvas(255 - image)` on each original MNIST image, before the ink-centering step.

The [training log](training_history.csv) records training and validation metrics for each epoch. The repository includes the two trained models but no training script.
