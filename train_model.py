"""Train an LSTM next-note model from MIDI files in data/midi/."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from music21 import converter, instrument, note, chord

ROOT = Path(__file__).resolve().parent
MIDI_DIR = ROOT / "data" / "midi"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
SEQUENCE_LENGTH = 32

def extract_pitches(path: Path):
    score = converter.parse(str(path))
    parts = instrument.partitionByInstrument(score)
    stream = parts.parts[0].recurse() if parts and len(parts.parts) else score.flatten().notes
    pitches = []
    for element in stream:
        if isinstance(element, note.Note):
            pitches.append(int(element.pitch.midi))
        elif isinstance(element, chord.Chord):
            pitches.append(int(element.root().midi))
    return pitches

def main():
    midi_files = sorted(list(MIDI_DIR.glob("*.mid")) + list(MIDI_DIR.glob("*.midi")))
    if not midi_files:
        raise SystemExit(
            f"No MIDI files found in {MIDI_DIR}. Add a few .mid/.midi files and run again."
        )

    all_pitches = []
    for path in midi_files:
        try:
            pitches = extract_pitches(path)
            if len(pitches) > SEQUENCE_LENGTH:
                all_pitches.extend(pitches)
                print(f"Read {path.name}: {len(pitches)} notes")
            else:
                print(f"Skipped {path.name}: not enough notes")
        except Exception as exc:
            print(f"Could not read {path.name}: {exc}")

    if len(all_pitches) <= SEQUENCE_LENGTH:
        raise SystemExit("Not enough usable notes. Add more MIDI files or longer pieces.")

    vocabulary = sorted(set(all_pitches))
    pitch_to_id = {pitch: i for i, pitch in enumerate(vocabulary)}
    encoded = [pitch_to_id[p] for p in all_pitches]
    X, y = [], []
    for i in range(len(encoded) - SEQUENCE_LENGTH):
        X.append(encoded[i:i + SEQUENCE_LENGTH])
        y.append(encoded[i + SEQUENCE_LENGTH])

    X = np.asarray(X, dtype=np.int32)
    y = np.asarray(y, dtype=np.int32)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQUENCE_LENGTH,)),
        tf.keras.layers.Embedding(len(vocabulary), 64),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(128),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(vocabulary), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(X, y, epochs=30, batch_size=64, validation_split=0.1, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    ])

    model.save(MODEL_DIR / "music_lstm.keras")
    (MODEL_DIR / "vocabulary.json").write_text(
        json.dumps({"pitches": vocabulary, "sequence_length": SEQUENCE_LENGTH}, indent=2),
        encoding="utf-8"
    )
    print("Training complete. Model and vocabulary saved in models/.")

if __name__ == "__main__":
    main()
