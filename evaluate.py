# Copyright 2024-2026 The YourMT3 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# http://www.apache.org/licenses/LICENSE-2.0
#
# Modified for this demo from yourmt3-clean (clean branch). See LICENSE-YourMT3.
# Sources: config/vocabulary.py, utils/{midi,note2event,metrics,metrics_helper}.py
"""Score the two published transcriptions of MulTTiPop nJmBk-XXgAV.

Run python evaluate.py /path/to/nJmBk-XXgAV.mid with mido, numpy and mir_eval.
Supply the aligned reference MIDI separately. The three lead tracks in this
excerpt represent the singer despite their different MIDI playback programs.
"""

import argparse
import io
import json
import math
import sys
import wave
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np
from mir_eval.transcription import precision_recall_f1_overlap

ROOT = Path(__file__).resolve().parent
CLIP = "MulTTiPop_nJmBk-XXgAV"
# These track names apply only to the corresponding files in this comparison.
PREDICTIONS = {
    "Astra Ultra": (CLIP + ".mid", "Vocal melody"),
    "Astra Extra High": (CLIP + "-astra-extra-high.mid", "Lead Vocal"),
}

DRUM_PROGRAM = 128
SINGING_VOICE_PROGRAM = 130
# MulTTiPop preset: mt3_midi_plus and gm drums. MIDI programs are zero-based.
GM_INSTR_CLASS_PLUS = {
    "Piano": range(0, 8),
    "Chromatic Percussion": range(8, 16),
    "Organ": range(16, 24),
    "Guitar": range(24, 32),
    "Bass": range(32, 40),
    "Strings": range(40, 56),
    "Brass": range(56, 64),
    "Reed": range(64, 72),
    "Pipe": range(72, 80),
    "Synth Lead": range(80, 88),
    "Synth Pad": range(88, 96),
    "Singing Voice": [SINGING_VOICE_PROGRAM, 131],
}
GM_DRUM_NOTES = (
    (36, 35), (37, 2), (38, 40), (42, 44, 22), (46, 26), (56,), (43,),
    (41,), (45,), (47,), (48,), (50,), (58,), (51,), (53,), (59,),
    (52,), (49, 57), (55,),
)


@dataclass
class Note:
    program: int
    onset: float
    offset: float
    pitch: int
    velocity: int

    @property
    def is_drum(self):
        return self.program == DRUM_PROGRAM


def vocal_channel(midi, name):
    """Require a named, independent lead channel with a fixed playback patch."""
    channels = set()
    other_channels = set()
    programs = []
    for track in midi.tracks:
        named = False
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "track_name" and msg.name == name:
                named = True
            elif msg.type == "note_on" and msg.velocity:
                (channels if named else other_channels).add(msg.channel)
            elif msg.type == "program_change":
                programs.append((msg.channel, tick, msg.program))
    if len(channels) != 1 or 9 in channels or channels & other_channels:
        raise ValueError(f"Expected a separate vocal track named {name!r}")
    channel = channels.pop()
    changes = {(tick, p) for ch, tick, p in programs if ch == channel}
    if len(changes) != 1 or next(iter(changes))[0] != 0:
        raise ValueError(f"Expected one initial playback program for {name!r}")
    return channel


def midi2note(midi, vocal_track):
    """Import note events, quantize to 10 ms, trim overlaps and fix offsets."""
    roles = {9: DRUM_PROGRAM, vocal_channel(midi, vocal_track): SINGING_VOICE_PROGRAM}
    programs = dict(roles)
    active = defaultdict(deque)
    sustained = defaultdict(list)
    pedal = set()
    notes = []
    time = 0.0
    for msg in midi:
        time += msg.time
        if msg.is_meta or msg.type == "sysex":
            continue
        ch = msg.channel
        if msg.type == "program_change" and ch not in roles:
            programs[ch] = msg.program
        elif msg.type == "control_change" and msg.control == 64:
            if msg.value >= 64:
                pedal.add(ch)
            else:
                pedal.discard(ch)
                for note in sustained.pop(ch, []):
                    note.offset = time
                    notes.append(note)
        elif msg.type == "note_on" and msg.velocity:
            if ch not in programs:
                raise ValueError(f"Missing program change for MIDI channel {ch + 1}")
            note = Note(programs[ch], time, time + 0.01, msg.note, msg.velocity)
            if note.is_drum:
                notes.append(note)
            else:
                active[ch, msg.note].append(note)
        elif msg.type in ("note_off", "note_on") and active[ch, msg.note]:
            note = active[ch, msg.note].popleft()
            if ch in pedal:
                sustained[ch].append(note)
            else:
                note.offset = time
                notes.append(note)
    for queue in (*active.values(), *sustained.values()):
        for note in queue:
            note.offset = max(time, note.onset + 0.01)
            notes.append(note)

    def order(n):
        return n.onset, n.is_drum, n.program, n.velocity, n.pitch

    notes.sort(key=order)
    previous = {}
    for note in notes:
        note.onset = round(note.onset * 100) / 100
        note.offset = round(note.offset * 100) / 100
        key = note.program, note.pitch
        if key in previous:
            last = previous[key]
            last.offset = min(last.offset, note.onset)
        previous[key] = note

    trimmed = [n for n in notes if n.onset < n.offset]
    for note in trimmed:
        length = note.offset - note.onset
        tolerance = math.ulp(note.onset) + math.ulp(note.offset)
        if not note.is_drum and length < 0.01 and 0.01 - length > tolerance:
            note.offset = note.onset + 0.01
    return sorted(trimmed, key=order)


def group_notes(notes, duration):
    """Clip to the shared audio interval, then apply the evaluation vocabulary."""
    groups = defaultdict(list)
    drums = []
    instruments = {p: g for g, programs in GM_INSTR_CLASS_PLUS.items() for p in programs}
    drum_map = {p: group[0] for group in GM_DRUM_NOTES for p in group}
    for n in notes:
        onset, offset = max(n.onset, 0.0), min(n.offset, duration)
        if onset >= duration:
            continue
        if n.is_drum:
            if n.pitch in drum_map:
                drums.append((onset, onset + 0.008, drum_map[n.pitch]))
        elif offset > onset:
            group = instruments.get(n.program, n.program)
            groups[group].append((onset, offset, n.pitch))
    return groups, drums


def _identity_pitch_intervals(groups, group_names):
    """Encode the instrument and MIDI pitch together for one mir_eval call."""
    pitches, intervals = [], []
    for group_index, name in enumerate(group_names):
        for onset, offset, pitch in groups.get(name, []):
            # A 75-cent grid separates identities beyond the 50-cent tolerance.
            encoded_midi = (group_index * 128 + pitch - len(group_names) * 64) * 0.75 + 69
            pitches.append(440.0 * np.exp2((encoded_midi - 69) / 12))
            intervals.append((onset, offset))
    return np.asarray(intervals).reshape(-1, 2), np.asarray(pitches)


def _true_positives(ref, pred, offset_ratio):
    if not len(ref[0]) or not len(pred[0]):
        return 0.0
    precision, _, _, _ = precision_recall_f1_overlap(
        ref[0], ref[1], pred[0], pred[1],
        onset_tolerance=0.05, pitch_tolerance=50.0,
        offset_ratio=offset_ratio, offset_min_tolerance=0.05,
    )
    return precision * len(pred[0])


def compute_track_metrics(pred_notes, ref_notes, duration):
    """YourMT3 Multi onset F1 and Multi onset-offset F1 for one recording."""
    pred_groups, pred_drums = group_notes(pred_notes, duration)
    ref_groups, ref_drums = group_notes(ref_notes, duration)
    # Include programs outside the vocabulary with their exact identities.
    extra = (pred_groups.keys() | ref_groups.keys()) - GM_INSTR_CLASS_PLUS.keys()
    names = list(GM_INSTR_CLASS_PLUS) + sorted(extra)
    pred = _identity_pitch_intervals(pred_groups, names)
    ref = _identity_pitch_intervals(ref_groups, names)
    total = len(pred[0]) + len(ref[0]) + len(pred_drums) + len(ref_drums)

    def drum_arrays(notes):
        intervals = np.asarray([(a, b) for a, b, _ in notes]).reshape(-1, 2)
        pitches = np.asarray([440.0 * 2 ** ((p - 69) / 12) for _, _, p in notes])
        return intervals, pitches

    # Both metrics use onset-only matches for drums.
    drum_tp = _true_positives(drum_arrays(ref_drums), drum_arrays(pred_drums), None)

    def f1(offset_ratio):
        matches = _true_positives(ref, pred, offset_ratio) + drum_tp
        return 2.0 * matches / total if total else float("nan")

    return {"multi_onset_f": f1(None), "multi_f": f1(0.2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="aligned nJmBk-XXgAV.mid or - for standard input")
    args = parser.parse_args()
    raw = sys.stdin.buffer.read() if args.reference == "-" else Path(args.reference).read_bytes()
    ref = midi2note(mido.MidiFile(file=io.BytesIO(raw)), "Soloist")
    with wave.open(str(ROOT / (CLIP + ".wav")), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    scores = {}
    for model, (filename, track) in PREDICTIONS.items():
        pred = midi2note(mido.MidiFile(ROOT / filename), track)
        scores[model] = compute_track_metrics(pred, ref, duration)
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
