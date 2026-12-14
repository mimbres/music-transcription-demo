# Copyright 2024-2026 The YourMT3 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# http://www.apache.org/licenses/LICENSE-2.0
#
# Modified for this demo from yourmt3-clean (clean branch). See LICENSE-YourMT3.
# Sources: config/vocabulary.py, utils/{midi,note2event,metrics,metrics_helper}.py
"""Run python evaluate.py to score all demo predictions with a reference.

Requires mido, numpy and mir_eval. The default inputs are the published MIDI
pairs in docs/, with time zero at the start of each recording or excerpt.
An optional reference path (or - for stdin) scores only the 60.19 s
MulTTiPop predictions.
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

DEMO = Path(__file__).resolve().parent / "docs"
CLIP = "MulTTiPop_nJmBk-XXgAV"
# These track names apply only to the corresponding files in this comparison.
PREDICTIONS = {
    "Astra Ultra": (CLIP + ".mid", "Vocal melody"),
    "Astra Extra High": (CLIP + "-astra-extra-high.mid", "Lead Vocal"),
    "Astra Extra High · DSP only": (CLIP + "-dsp-only.mid", "Lead Vocal"),
    "Astra High": (CLIP + "-astra-high.mid", "Lead vocal"),
    "Astra Medium": (CLIP + "-astra-medium.mid", "Lead Vocal"),
    "Astra Low": (CLIP + "-astra-low.mid", "Lead Vocal"),
}

DRUM_PROGRAM = 128
SINGING_VOICE_PROGRAM = 130
# YourMT3 single-dataset presets. MIDI programs are zero-based.
GM_INSTR_CLASS = {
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
}
GM_INSTR_CLASS_PLUS = {
    **GM_INSTR_CLASS,
    "Singing Voice": [SINGING_VOICE_PROGRAM, 131],
}
MT3_MIDI_PLUS_128 = {**GM_INSTR_CLASS_PLUS, "Others": range(96, 128)}
GM_DRUM_NOTES = (
    (36, 35), (37, 2), (38, 40), (42, 44, 22), (46, 26), (56,), (43,),
    (41,), (45,), (47,), (48,), (50,), (58,), (51,), (53,), (59,),
    (52,), (49, 57), (55,),
)

# Role assignments affect scoring only. The original playback patches stay intact.
POP_VOCALS = {"Vocal melody": SINGING_VOICE_PROGRAM, "Backing vocals": 131}
# Output of clean's resolve_rwc_track_program for this excerpt's active tracks.
# None excludes the unscored effect. Channel 10 carries drums.
RWC_ROLES = {
    "DIST GT": 30, "BASS": 33, "E.PIANO": 2, "MELODY": SINGING_VOICE_PROGRAM,
    "DIST(M)GT": 30, "FANTASIA 1": 88, "FANTASIA 2": 88, "PAD": 88,
    "ORGAN": 16, "PICKSCRAPE": None, "ATOMOS 2": 96, "BRIGHTNESS": 96,
}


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


def track_channel(midi, name):
    """Require a named, independent channel with a fixed playback patch."""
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
        raise ValueError(f"Expected a separate track named {name!r}")
    channel = channels.pop()
    changes = {(tick, p) for ch, tick, p in programs if ch == channel}
    if len(changes) != 1 or next(iter(changes))[0] != 0:
        raise ValueError(f"Expected one initial playback program for {name!r}")
    return channel


def midi2note(midi, track_roles=None):
    """Import note events, quantize to 10 ms, trim overlaps and fix offsets."""
    roles = {9: DRUM_PROGRAM}
    for name, program in (track_roles or {}).items():
        roles[track_channel(midi, name)] = program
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
        if ch in roles and roles[ch] is None:
            continue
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


def group_notes(notes, duration, vocabulary, drum_groups):
    """Clip to the shared audio interval, then apply the evaluation vocabulary."""
    groups = defaultdict(list)
    drums = []
    instruments = {p: g for g, programs in vocabulary.items() for p in programs}
    drum_map = {p: group[0] for group in (drum_groups or ()) for p in group}
    for n in notes:
        onset, offset = max(n.onset, 0.0), min(n.offset, duration)
        if onset >= duration:
            continue
        if n.is_drum:
            if drum_groups is None:
                drums.append((onset, onset + 0.008, n.pitch))
            elif n.pitch in drum_map:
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


def _true_positives(ref, pred, onset_tolerance, offset_ratio):
    if not len(ref[0]) or not len(pred[0]):
        return 0.0
    precision, _, _, _ = precision_recall_f1_overlap(
        ref[0], ref[1], pred[0], pred[1],
        onset_tolerance=onset_tolerance, pitch_tolerance=50.0,
        offset_ratio=offset_ratio, offset_min_tolerance=0.05,
    )
    return precision * len(pred[0])


def compute_track_metrics(pred_notes, ref_notes, duration,
                          vocabulary=GM_INSTR_CLASS_PLUS, drum_groups=GM_DRUM_NOTES):
    """Score Multi F1, pitched onsets with and without instrument labels, and drums."""
    pred_groups, pred_drums = group_notes(pred_notes, duration, vocabulary, drum_groups)
    ref_groups, ref_drums = group_notes(ref_notes, duration, vocabulary, drum_groups)
    # Include programs outside the vocabulary with their exact identities.
    extra = (pred_groups.keys() | ref_groups.keys()) - vocabulary.keys()
    names = list(vocabulary) + sorted(extra)
    pred = _identity_pitch_intervals(pred_groups, names)
    ref = _identity_pitch_intervals(ref_groups, names)
    pitched_count = len(ref[0]) + len(pred[0])
    drum_count = len(ref_drums) + len(pred_drums)
    total = pitched_count + drum_count

    def pitch_arrays(notes):
        intervals = np.asarray([(a, b) for a, b, _ in notes]).reshape(-1, 2)
        pitches = np.asarray([440.0 * 2 ** ((p - 69) / 12) for _, _, p in notes])
        return intervals, pitches

    drum_ref, drum_pred = pitch_arrays(ref_drums), pitch_arrays(pred_drums)
    pitched_ref = pitch_arrays([n for group in ref_groups.values() for n in group])
    pitched_pred = pitch_arrays([n for group in pred_groups.values() for n in group])
    scores = {}
    # The original keys retain the 50 ms results. Only onset tolerance varies.
    for tolerance, suffix in ((0.05, ""), (0.10, "_100ms")):
        drum_tp = _true_positives(drum_ref, drum_pred, tolerance, None)
        onset_tp = _true_positives(ref, pred, tolerance, None)
        offset_tp = _true_positives(ref, pred, tolerance, 0.2)
        scores["multi_onset_f" + suffix] = 2.0 * (onset_tp + drum_tp) / total if total else float("nan")
        scores["multi_f" + suffix] = 2.0 * (offset_tp + drum_tp) / total if total else float("nan")
        # Use the same non-drum notes as Note F1, keeping instrument groups for matching.
        scores["multi_onset_f_no_drums" + suffix] = (
            2.0 * onset_tp / pitched_count if pitched_count else None
        )
        pitched_tp = _true_positives(pitched_ref, pitched_pred, tolerance, None)
        scores["instrument_agnostic_onset_f" + suffix] = (
            2.0 * pitched_tp / pitched_count if pitched_count else None
        )
        scores["drum_onset_f" + suffix] = 2.0 * drum_tp / drum_count if drum_count else None
    return scores


def duration_of(clip):
    with wave.open(str(DEMO / (clip + ".wav")), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def evaluate(reference=None):
    scores = {}
    if reference is None:
        # Score the exact pitches in the published MIDIs. The RWC-Pop full preset
        # keeps individual drum pitches. Slakh and MulTTiPop group GM drums.
        for clip, vocabulary, drums, pred_roles, ref_roles in (
            ("MAESTRO_2013_14_R1_3", {"Piano": range(8)}, None, {}, {}),
            ("Slakh_Track02098", GM_INSTR_CLASS, GM_DRUM_NOTES, {}, {}),
            ("MulTTiPop_VMgJDdjWoqK", GM_INSTR_CLASS_PLUS, GM_DRUM_NOTES,
             POP_VOCALS, {"Vocal": SINGING_VOICE_PROGRAM}),
            ("RWC-Pop_M02_05", MT3_MIDI_PLUS_128, None, POP_VOCALS, RWC_ROLES),
        ):
            ref = midi2note(mido.MidiFile(DEMO / (clip + "-gt.mid")), ref_roles)
            predictions = [clip]
            if clip == "Slakh_Track02098":
                predictions.extend([clip + "-audio-only", clip + "-dsp-only"])
            for name in predictions:
                pred = midi2note(mido.MidiFile(DEMO / (name + ".mid")), pred_roles)
                scores[name] = compute_track_metrics(
                    pred, ref, duration_of(clip), vocabulary, drums,
                )
        reference = DEMO / (CLIP + "-gt.mid")

    raw = sys.stdin.buffer.read() if reference == "-" else Path(reference).read_bytes()
    ref = midi2note(mido.MidiFile(file=io.BytesIO(raw)), {"Soloist": SINGING_VOICE_PROGRAM})
    for model, (filename, track) in PREDICTIONS.items():
        pred = midi2note(mido.MidiFile(DEMO / filename), {track: SINGING_VOICE_PROGRAM})
        scores[model] = compute_track_metrics(pred, ref, duration_of(CLIP))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", nargs="?", help="aligned nJmBk-XXgAV.mid or - for stdin")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reference), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
