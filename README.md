# Cat vs Dog Voice Recognizer 🐱🐶

This project trains a convolutional neural network (CNN) to distinguish between **cat** and **dog** sounds using their audio waveforms. Each audio clip is converted into a **spectrogram image**, and a small 2D CNN is trained on these spectrograms to perform classification.

The main logic is implemented in the Jupyter notebook:

- `cat-dog-audio-classify-conv2d.ipynb`

---

## 1. Project structure

The repository is expected to look like this:

```text
Deep Learning Projects 41 - Cat _ Dog Voice Recognizer Model/
├─ cat-dog-audio-classify-conv2d.ipynb   # main notebook with all code
├─ train_test_split.csv                  # optional: predefined train/test split (not strictly required)
├─ utils.py                              # optional helpers (not strictly required)
└─ cats_dogs/
   ├─ train/
   │  ├─ cat/
   │  │  ├─ cat_001.wav
   │  │  ├─ cat_002.wav
   │  │  └─ ...
   │  └─ dog/
   │     ├─ dog_001.wav
   │     ├─ dog_002.wav
   │     └─ ...
   └─ test/
      ├─ cat/
      │  ├─ cat_101.wav
      │  └─ ...
      └─ dog/
         ├─ dog_101.wav
         └─ ...
```

Key points:

- The notebook assumes that `cats_dogs` is in the **same directory** as the notebook.
- Training and test sets are split into `train/` and `test/`, and further into class folders (`cat/`, `dog/`).
- All audio files are `.wav` files.

---

## 2. Environment setup

This project uses **Python 3.9+** and **TensorFlow 2.x**. The instructions below are written for **Windows 11** using a virtual environment.

### 2.1. Create and activate a virtual environment

Open a terminal (PowerShell or Command Prompt) in the project root and run:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

You should see `(.venv)` at the beginning of your prompt once the environment is active.

### 2.2. Install dependencies

With the virtual environment activated, install the required packages:

```powershell
pip install --upgrade pip
pip install tensorflow numpy matplotlib scikit-learn jupyter
```

If you are on a managed / corporate laptop, you may need to follow your company's guidelines for installing Python packages or TensorFlow.

### 2.3. Start Jupyter Notebook

From the same terminal (still inside the virtual environment):

```powershell
jupyter notebook / jupyter lab
```

A browser window should open. Navigate to the file:

```text
cat-dog-audio-classify-conv2d.ipynb
```

and open it.

If the browser does not open automatically, copy the `http://localhost:8888/?token=...` URL from the terminal into your browser.

---

## 3. How the code works (high-level overview)

At a high level, the notebook implements this pipeline:

1. **Load audio file paths** from `cats_dogs/train/*/*` and `cats_dogs/test/*/*`.
2. **Build a `tf.data` input pipeline`** that:
   - Takes each filename.
   - Reads and decodes the WAV file into a **waveform**.
   - Extracts the **label** from the parent folder name (e.g. `cat` or `dog`).
3. **Convert waveforms into spectrograms** using **Short-Time Fourier Transform (STFT)**:
   - Pad/truncate waveforms to a fixed length.
   - Apply `tf.signal.stft` to produce complex-valued timefrequency representations.
   - Take the magnitude and treat this as a grayscale **spectrogram image**.
4. **Normalize** the spectrograms and feed them into a **2D CNN** built with `tf.keras`.
5. **Train** the CNN on the training spectrograms.
6. **Evaluate** the model on the test spectrograms:
   - Compute accuracy.
   - Produce a detailed `classification_report` (precision, recall, F1-score).

---

## 4. Detailed pipeline description

### 4.1. Data paths and file discovery

Inside the notebook, the data folders are defined relative to the notebook location:

```python
import os
import tensorflow as tf

# Base folder containing all audio
data_path = os.path.join('.', 'cats_dogs')

# Train/test splits
train_path = os.path.join(data_path, 'train')
test_path  = os.path.join(data_path, 'test')

# List all training and test files
train_f = tf.io.gfile.glob(train_path + '/*/*')  # e.g. train/cat/*.wav, train/dog/*.wav
train_f = tf.random.shuffle(train_f)
train_ds = train_f

test_f = tf.io.gfile.glob(test_path + '/*/*')
test_f = tf.random.shuffle(test_f)
test_ds = test_f
```

This creates two tensors of file paths:

- `train_ds`: all training file paths, shuffled.
- `test_ds`: all test file paths, shuffled.

### 4.2. From filenames to raw waveforms

A helper function converts each path to a waveform and string label:

```python
def waveform_lbl(f):
    # Extract class label from parent directory (e.g. 'cat' or 'dog')
    l = tf.strings.split(f, os.path.sep)[-2]

    # Read and decode the WAV file
    audio = tf.io.read_file(f)
    aud, _ = tf.audio.decode_wav(audio)  # aud: [samples, channels]

    # Convert to 1D waveform
    wv = tf.squeeze(aud, axis=-1)  # [samples]
    return wv, l

AUTO = tf.data.AUTOTUNE

ds = tf.data.Dataset.from_tensor_slices(train_ds)
wv_ds = ds.map(waveform_lbl, num_parallel_calls=AUTO)
```

- `wv_ds` is a `tf.data.Dataset` where each element is `(waveform, string_label)`.
- The label is inferred purely from the folder structure.

The notebook also includes code to **plot sample waveforms** in a 3x3 grid using Matplotlib.

### 4.3. From waveforms to spectrograms

The next step is to convert raw waveforms into fixed-size spectrograms suitable for CNN input:

```python
name = ["cat", "dog", "test"]
labels = np.array(name)


def spec_lbl(aud, lbl):
    # Pad / truncate to a fixed length (300000 samples)
    pad = tf.zeros([300000] - tf.shape(aud), dtype=tf.float32)
    wave = tf.cast(aud, tf.float32)
    eq_len = tf.concat([wave, pad], 0)

    # Short-time Fourier transform (STFT)
    spec = tf.signal.stft(eq_len, frame_length=210, frame_step=110)
    spec = tf.abs(spec)  # magnitude

    # Add a channel dimension so the spectrogram looks like an image
    spec = tf.expand_dims(spec, -1)  # [time, freq, 1]

    # Convert string label to an integer ID based on the 'labels' array
    lbl_id = tf.argmax(lbl == labels)
    return spec, lbl_id

spec_ds = wv_ds.map(spec_lbl, num_parallel_calls=AUTO)
```

Now `spec_ds` is a dataset of `(spectrogram, label_id)`, where:

- `spectrogram` is a 3D tensor `[time, frequency, 1]`.
- `label_id` is an integer (0 for `cat`, 1 for `dog`, 2 for `test` if used).

The notebook also contains code to **visualize spectrograms** as color images using `pcolormesh` in Matplotlib.

### 4.4. Building the full train/test datasets

The notebook reuses the same logic for test data via a helper:

```python
def pre_process(file_tensor):
    ds = tf.data.Dataset.from_tensor_slices(file_tensor)
    output = ds.map(waveform_lbl, num_parallel_calls=AUTO)
    output = output.map(spec_lbl, num_parallel_calls=AUTO)
    return output

train_ds = spec_ds              # training spectrogram dataset
test_ds  = pre_process(test_ds)  # test spectrogram dataset
```

This ensures that train and test data go through the **same** preprocessing pipeline.

### 4.5. Batching, caching, and prefetching

```python
batch_size = 64
train_ds = train_ds.batch(batch_size)
train_ds = train_ds.cache().prefetch(AUTO)
```

- `batch(batch_size)`: groups examples into mini-batches.
- `cache()`: keeps the dataset in memory to avoid recomputing spectrograms each epoch.
- `prefetch(AUTO)`: overlaps data loading with model execution for better throughput.

### 4.6. Input shape and normalization

```python
for sp, _ in spec_ds.take(1):
    inp_shape = sp.shape

num_lbl = len(labels)

norm = layers.Normalization()
norm.adapt(spec_ds.map(lambda x, _: x))
```

- `inp_shape` is the shape of a single spectrogram example, e.g. `(time, freq, 1)`.
- `num_lbl` is the number of output classes (based on `labels`).
- `layers.Normalization()` learns the mean and variance of spectrograms and standardizes inputs.

### 4.7. Model architecture (CNN on spectrograms)

```python
from tensorflow.keras import models, layers

model = models.Sequential([
    layers.Input(shape=inp_shape),
    layers.Resizing(32, 32),      # resize spectrogram to 32x32
    norm,                         # normalization layer
    layers.Conv2D(32, 3, activation='relu'),
    layers.Dropout(0.2),
    layers.Conv2D(128, 3, activation='relu'),
    layers.Dropout(0.2),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(num_lbl),        # logits (no softmax here)
])

model.summary()
```

- The model treats spectrograms as **images** of size `(time, freq, 1)`.
- `Resizing(32, 32)` downsamples them to a fixed 32x32 grid for efficiency.
- Two convolutional layers + Dropout + MaxPooling capture local time–frequency patterns.
- Fully-connected layers map these features to the final logits.

### 4.8. Compilation and training

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)

history = model.fit(train_ds, epochs=30)
```

- Loss: `SparseCategoricalCrossentropy(from_logits=True)` for integer labels.
- Metric: training accuracy.
- `history` contains per-epoch loss/accuracy and is used to plot learning curves.

### 4.9. Evaluation on test data

The notebook converts the test dataset into NumPy arrays for evaluation:

```python
t_audio = []
t_labels = []

for audio, label in test_ds:
    t_audio.append(audio.numpy())
    t_labels.append(label.numpy())

t_audio = np.array(t_audio)
t_labels0 = np.array(t_labels)
```

It then optionally remaps labels into a binary format (depending on how `labels` is defined) and computes accuracy and a classification report:

```python
from sklearn.metrics import classification_report

# Example: convert 3-class labels to binary 0/1 if needed
t_labels1 = []
for item in t_labels0:
    if item == 2:
        t_labels1.append(1)
    else:
        t_labels1.append(0)

t_labels1 = np.array(t_labels1)

# Predictions
y_pred_logits = model.predict(t_audio)
y_pred = np.argmax(y_pred_logits, axis=1)

y_true = t_labels1
test_acc = np.mean(y_pred == y_true)

print("Test accuracy:", test_acc)
print(classification_report(y_true, y_pred))
```

This prints:

- Overall test accuracy.
- Precision, recall, F1-score, and support for each class.

---

## 5. How to run the notebook end-to-end

1. **Clone the repository**

   ```powershell
   git clone <your-repo-url>.git
   cd "Deep Learning Projects 41 - Cat _ Dog Voice Recognizer Model"
   ```

2. **Prepare the data folder**

   Ensure the `cats_dogs` directory exists in the project root and follows the structure described in [Project structure](#1-project-structure).

3. **Create and activate the virtual environment**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

4. **Install dependencies**

   ```powershell
   pip install --upgrade pip
   pip install tensorflow numpy matplotlib scikit-learn jupyter
   ```

5. **Launch Jupyter Notebook**

   ```powershell
   jupyter notebook
   ```

   Open `cat-dog-audio-classify-conv2d.ipynb` in your browser.

6. **Run all cells from top to bottom**

   - Verify that shapes printed for `train_ds` and `test_ds` are non-zero.
   - Check that the waveform and spectrogram plots render correctly.
   - Confirm that the model trains for the configured number of epochs without errors.
   - Inspect the final accuracy and classification report.

---

## 6. Notes, limitations, and possible improvements

- The current model is intentionally small and simple; it is a good starting point for experimenting with audio classification.
- The STFT parameters (`frame_length`, `frame_step`) and the padding length (`300000` samples) are heuristic choices. You may tune these for your dataset (e.g. based on sampling rate and typical clip duration).
- Label handling currently includes a third label `"test"` in the `labels` array; if you only care about 2-class cat-vs-dog classification, you can simplify this to:

  ```python
  labels = np.array(["cat", "dog"])  # drop "test"
  ```

  and remove custom remapping logic.

- For larger datasets, consider:
  - Splitting a validation set from `train_ds` and using `model.fit(..., validation_data=val_ds)`.
  - Adding callbacks such as `EarlyStopping` to avoid overfitting.
  - Saving the trained model with `model.save("cat_dog_audio_model")`.

---

## 7. License

Add your preferred license here (e.g., MIT, Apache-2.0), or link to a `LICENSE` file if you include one in the repository.
