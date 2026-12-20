"""Generate a MIDI melody using the trained LSTM model."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import pretty_midi

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "music_lstm.keras"
VOCAB_PATH = ROOT / "models" / "vocabulary.json"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

def sample_next(probabilities, temperature=1.0):
    probabilities = np.asarray(probabilities).astype("float64")
    probabilities = np.log(probabilities + 1e-8) / max(temperature, 1e-3)
    probabilities = np.exp(probabilities - np.max(probabilities))
    probabilities /= probabilities.sum()
    return int(np.random.choice(len(probabilities), p=probabilities))

def main():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        raise SystemExit("Trained model not found. Run python train_model.py first.")
    model = tf.keras.models.load_model(MODEL_PATH)
    metadata = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    pitches = metadata["pitches"]
    seq_len = int(metadata["sequence_length"])

    # Start with a random valid seed sequence.
    seed = np.random.randint(0, len(pitches), size=seq_len).tolist()
    generated = []
    for _ in range(64):
        prediction = model.predict(np.array([seed[-seq_len:]]), verbose=0)[0]
        next_id = sample_next(prediction, temperature=0.9)
        seed.append(next_id)
        generated.append(int(pitches[next_id]))

    midi = pretty_midi.PrettyMIDI(initial_tempo=110)
    piano = pretty_midi.Instrument(program=0)
    beat = 60.0 / 110
    for i, pitch in enumerate(generated):
        start = i * beat * 0.5
        end = start + beat * 0.45
        piano.notes.append(pretty_midi.Note(
            velocity=90, pitch=int(pitch), start=start, end=end
        ))
    midi.instruments.append(piano)
    output_path = OUTPUT_DIR / "generated_music.mid"
    midi.write(str(output_path))
    print(f"Generated MIDI saved to: {output_path}")

if __name__ == "__main__":
    main()
