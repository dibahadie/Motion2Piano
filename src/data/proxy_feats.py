import numpy as np
import pretty_midi
from pathlib import Path
from typing import Tuple


PIANO_MIN_PITCH = 21  # A0
PIANO_MAX_PITCH = 108  # C8
PIANO_RANGE = float(PIANO_MAX_PITCH - PIANO_MIN_PITCH)


def _assign_notes_to_voices(
    active_pitches: list[int],
    active_velocities: list[int],
    num_voices: int,
    prev_pitches: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assigns active notes at a single time step into N ordered voice slots.
    If fewer than N notes are active, carries forward the previous pitch
    for smooth trajectories while setting velocity to 0.
    """
    pitches = prev_pitches.copy()
    velocities = np.zeros(num_voices, dtype=np.float32)

    if not active_pitches:
        return pitches, velocities

    # Sort active notes from lowest pitch (bass) to highest (melody)
    order = np.argsort(active_pitches)
    sorted_p = [active_pitches[i] for i in order]
    sorted_v = [active_velocities[i] for i in order]
    k = len(sorted_p)

    if k >= num_voices:
        # Sample N evenly spaced voices across the active chord/cluster
        indices = np.linspace(0, k - 1, num_voices).round().astype(int)
        for v_idx, note_idx in enumerate(indices):
            pitches[v_idx] = sorted_p[note_idx]
            velocities[v_idx] = sorted_v[note_idx] / 127.0
    else:
        # Map available notes to their closest voice slots by pitch
        used_slots = set()
        for p, vel in zip(sorted_p, sorted_v):
            dists = np.abs(prev_pitches - p)
            # Prevent two notes from claiming the same slot
            for s in used_slots:
                dists[s] = np.inf
            slot = int(np.argmin(dists))
            used_slots.add(slot)
            pitches[slot] = p
            velocities[slot] = vel / 127.0

    return pitches, velocities


def extract_proxy_features(
    midi_path: str | Path,
    num_voices: int = 3,
    dt: float = 0.1,
) -> Tuple[np.ndarray, float]:
    """
    Extracts a (T, F) float32 array of proxy motion features from a piano MIDI file.

    Returns:
        features: np.ndarray of shape (T, 3*N + N*(N-1)//2)
        duration: total duration of the MIDI file in seconds
    """
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    duration = pm.get_end_time()
    if duration <= 0:
        raise ValueError(f"Empty MIDI file: {midi_path}")

    # Collect all notes across non-drum instruments
    all_notes = [
        note
        for inst in pm.instruments
        if not inst.is_drum
        for note in inst.notes
    ]
    if not all_notes:
        raise ValueError(f"No playable notes found in: {midi_path}")

    num_steps = int(np.ceil(duration / dt))
    num_pairs = num_voices * (num_voices - 1) // 2
    feat_dim = 3 * num_voices + num_pairs
    features = np.zeros((num_steps, feat_dim), dtype=np.float32)

    # Initialize voice pitches evenly across the middle piano range (C3 to C6)
    prev_pitches = np.linspace(48, 84, num_voices, dtype=np.float32)

    # Pre-bucket notes by time step for O(N_notes) speed
    step_pitches: list[list[int]] = [[] for _ in range(num_steps)]
    step_vels: list[list[int]] = [[] for _ in range(num_steps)]

    for note in all_notes:
        start_step = max(0, int(note.start // dt))
        end_step = min(num_steps - 1, int(note.end // dt))
        for t in range(start_step, end_step + 1):
            step_pitches[t].append(note.pitch)
            # Emphasize note onsets (higher velocity on attack, decayed on sustain)
            vel = note.velocity if t == start_step else int(note.velocity * 0.35)
            step_vels[t].append(vel)

    for t in range(num_steps):
        pitches, velocities = _assign_notes_to_voices(
            step_pitches[t], step_vels[t], num_voices, prev_pitches
        )
        prev_pitches = pitches

        # 1. Normalized pitch height y_i in [0, 1]
        y = np.clip((pitches - PIANO_MIN_PITCH) / PIANO_RANGE, 0.0, 1.0)

        # 2. Border distance b_i = min(y_i, 1 - y_i) in [0, 0.5] -> scaled to [0, 1]
        b = np.minimum(y, 1.0 - y) * 2.0

        # 3. Pairwise distances d_ij = |y_i - y_j| in [0, 1]
        d = [
            abs(y[i] - y[j])
            for i in range(num_voices)
            for j in range(i + 1, num_voices)
        ]

        features[t] = np.concatenate([y, velocities, b, np.array(d, dtype=np.float32)])

    return features, duration