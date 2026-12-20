# AI Music Generation

A beginner-friendly AI music generation project with:
- A working browser-based melody generator (HTML, CSS and JavaScript).
- MIDI playback and MIDI download.
- A Python LSTM training and generation pipeline for learning from MIDI files.

## 1. Run the website with GitHub Pages

1. Upload all files and folders in this project to a GitHub repository.
2. Open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Select branch `main` and folder `/ (root)`, then Save.
5. Wait for GitHub Pages to publish the site. Open the URL shown in Settings → Pages.

The website works as a static site. It does not need a server.

## 2. Use the browser generator

Open the published website, choose Classical, Jazz or Ambient, set note count and tempo, then click **Generate melody**. Click **Play** to hear it or **Download MIDI** to save the `.mid` file.

The browser demo uses a small style-based note-transition generator. It is not the trained LSTM model.

## 3. Train the LSTM model

Use Google Colab or a computer with Python 3.10+.

Install dependencies:

```bash
pip install -r requirements.txt
```

Put `.mid` or `.midi` files into `data/midi/`. You can use MIDI files that you have permission to use.

Train:

```bash
python train_model.py
```

Generate a new MIDI file:

```bash
python generate.py
```

The trained model is saved under `models/` and generated MIDI is saved under `output/`.

## Project structure

```text
AI-Music-Generation/
├── index.html
├── style.css
├── app.js
├── README.md
├── requirements.txt
├── train_model.py
├── generate.py
├── data/
│   └── midi/
├── models/
└── output/
```

## Notes

- GitHub Pages hosts the website files; it does not run Python/TensorFlow training.
- Train the LSTM separately in Colab or locally.
- The Python pipeline converts MIDI files into pitch sequences and trains a next-note LSTM model.
