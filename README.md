# Handwritten Digit Recognition

Draw a digit or upload an image to see the predicted digit and the probability assigned to each class from 0 to 9. This Python desktop app runs locally using either a convolutional neural network (CNN) or a multilayer perceptron (MLP).

**My role was system integration.** I connected the Tkinter interface to the models, added adjustable brush width, undo and keyboard shortcuts, validated predictions, and integrated local history. My teammates supplied the original interface, preprocessing routine, trained models, and history module.

![The app recognizes a drawn 2. The canvas is on the left, probabilities are on the right, and the history table is below.](docs/preview.png)

*The CNN recognized a 7 and then a 2 drawn with simulated mouse strokes.*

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

If you received the project as a ZIP, extract it and open PowerShell in the folder containing `main.py`. Start at the `py -3.12` command below.

```powershell
git clone https://github.com/InfiniteLoop-dev/handwritten-digit-recognition-system.git
cd handwritten-digit-recognition-system
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

Adjust **Brush** to set the stroke width. Use **Ctrl+Z** to undo a stroke, **Ctrl+O** to upload, **Enter** to recognize and **Esc** to clear the canvas.

Draw a single digit on the black canvas or click **Upload Image**, then click **Recognize Digit**. Use a plain background with space around the digit. Uploads are limited to 20 megapixels. Drawing over a preview replaces the uploaded image.

After a prediction, the button stays disabled until the input changes. **Clear Canvas** resets the input and probabilities. **Clear History** asks for confirmation before deleting all saved predictions.

The CNN runs by default. Use `.\start.cmd --model mlp` to try the MLP. Use `.\start.cmd --demo` to test the same interface with a fixed prediction of 7 and temporary history. Demo mode uses Tkinter, Pillow and NumPy without loading a trained model.

## How predictions reach the screen

- [The predictor](predictor.py) loads one model at startup, checks the input shape and pixel range, then validates all ten output probabilities.
- [The recognition callback](main.py) saves each successful prediction once. If saving fails, the [interface](gui.py) still shows the prediction and a warning.
- [Local history](history.py) stores the digit, confidence, and timestamp in `history.json`. It never saves the input image. Both models share the file, so run one instance at a time.

## Tests and evaluation

```powershell
.\.venv312\Scripts\python.exe -m unittest -v
.\.venv312\Scripts\python.exe evaluate.py
.\.venv312\Scripts\python.exe evaluate.py --uploads
.\.venv312\Scripts\python.exe evaluate.py --compare --details
```

The 44 tests cover prediction validation, real model inference, GUI interactions, and history persistence. GUI tests require a desktop session. Tests use temporary history files.

[The evaluation script](evaluate.py) downloads MNIST on first use and compares both models. The default run reproduces the first row of the table. `--uploads` reproduces the last row. Use `--compare --details` to reproduce all three rows and print the six confusion matrices. Each row of a matrix represents the true digit and each column represents the predicted digit.

The [training log](training_history.csv) records training and validation metrics for each epoch. The repository includes the two trained models but no training script.
