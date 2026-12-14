"""Signal measurements and MIDI export for 16 kHz mono excerpts.

Recovered from an audio transcription session. Inputs are one-dimensional
floating-point samples. Times are in seconds, pitches in MIDI semitones.
These functions propose evidence. The caller chooses notes and parts.
"""

import io
from collections import defaultdict

import mido
import numpy as np
from scipy import ndimage, signal
from scipy.fft import rfft

SR = 16000


def spectrum(x, ms=110, hop=160, nfft=4096):
    """Return centered Hann magnitude spectra. Hop is in samples."""
    n = round(SR * ms / 2000) * 2
    if not 0 < n <= nfft:
        raise ValueError("Use an FFT at least as long as the analysis window")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::hop]
    w = signal.windows.hann(n, sym=False).astype("float32")
    return np.abs(rfft(frames * w, nfft, axis=1)) * 4 / n


def hz(pitch):
    return 440 * 2 ** ((np.asarray(pitch) - 69) / 12)


def peaks(frame, n=8, lo=30, hi=4000):
    """Strong local peaks in one spectrum as (fractional MIDI pitch, magnitude)."""
    k = signal.find_peaks(frame)[0]
    step = SR / 2 / (len(frame) - 1)
    k = k[(k > lo / step) & (k < hi / step)]
    k = k[np.argsort(-frame[k])[:n]]
    left, center, right = np.log(np.maximum(
        np.array([frame[k + j] for j in (-1, 0, 1)]), 1e-10
    ))
    freq = step * (k + 0.5 * (left - right) / (left + right - 2 * center + 1e-9))
    pitch = 69 + 12 * np.log2(np.maximum(1, freq) / 440)
    return list(zip(pitch, frame[k]))


def novelty(x, ms=35, hop=64, nfft=1024, lag=5):
    """Weighted spectral increases against the preceding local frequency maxima."""
    a = spectrum(x, ms, hop, nfft)
    weights = np.clip(np.arange(a.shape[1]) * SR / nfft / 500, 0.2, 6) ** 0.36
    past = np.pad(a, ((lag, 0), (0, 0)))[:-lag]
    baseline = ndimage.maximum_filter1d(past ** 0.69, 3, axis=1)
    return np.maximum(0, a ** 0.69 - 1.08 * baseline) @ weights


def attacks(x):
    """Return attack times, strengths, five band changes and recurring lags.

    Band changes are peak levels after each attack minus the preceding means.
    Bands in Hz: 25–100, 105–240, 245–600, 1350–4000, 5000–7900.
    """
    z = spectrum(x, 45, 64, 1024)
    curve = ndimage.gaussian_filter1d(novelty(x), 1.5)
    median = np.median(curve)
    k = signal.find_peaks(curve, distance=15, prominence=median * 0.55,
                          height=median * 1.06)[0]
    bands = [(25, 100), (105, 240), (245, 600), (1350, 4000), (5000, 7900)]
    levels = np.stack([np.linalg.norm(z[:, round(a / 15.625):round(b / 15.625)], axis=1)
                       for a, b in bands], axis=1)
    levels /= np.maximum(np.quantile(levels, 0.995, axis=0), 1e-10)
    changes = [levels[j:j + 13].max(0) - levels[max(0, j - 12):max(1, j - 3)].mean(0)
               for j in k]
    centered = curve - curve.mean()
    corr = signal.correlate(centered, centered)[len(curve) - 1:]
    lag = signal.find_peaks(corr, distance=6)[0]
    return (k / 250, curve[k], np.asarray(changes).reshape(-1, 5),
            lag[np.argsort(-corr[lag])[:10]] / 250)


def salience(x, lo=51, hi=80, step=0.1, ms=84):
    """Return a pitch grid and harmonic scores every 10 ms, starting at zero.

    Set lo and hi for the desired register. The default covers a melody range.
    The local background is subtracted before combining up to 14 harmonics.
    """
    a = spectrum(x, ms, 160, 4096)
    pitches = np.arange(lo, hi, step)
    freq = hz(pitches)[:, None] * np.arange(1, 15)
    k = np.rint(freq * 4096 / SR).astype(int)
    # Match the original analysis, including clipping the frequency bins at Nyquist.
    k = k.clip(0, a.shape[1] - 1)
    floor = ndimage.uniform_filter1d(a, 25, axis=1)
    weights = np.clip((freq / 500) ** 0.47, 0.45, 2.75)
    scores = np.empty((len(a), len(pitches)))
    for start in range(0, len(a), 128):
        frames = slice(start, start + 128)
        y = (np.maximum(a[frames][:, k] - 0.68 * floor[frames][:, k], 0) * weights) ** 0.67
        paired = np.minimum(y[:, :, 1:7:2].sum(2), y[:, :, :6:2].sum(2))
        scores[frames] = y.sum(2) + 0.4 * paired + 0.7 * y[:, :, 0]
    return pitches, scores


def trace(x, time, lo, hi, length=0.095):
    """Find repeats of a band-limited snippet. Return times and relative correlations."""
    y = signal.sosfilt(signal.butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos"), x)
    snippet = y[round(time * SR):round((time + length) * SR)]
    if not len(snippet) or not np.any(snippet):
        return np.array([]), np.array([])
    corr = signal.correlate(y, snippet, mode="valid") / (snippet @ snippet)
    k = signal.find_peaks(corr, height=0.35, distance=0.067 * SR)[0]
    return k / SR, corr[k]


def candidates(x, times=None, n=5):
    """Yield time, bass peaks, upper peaks and melody candidates at each requested time.

    Defaults to detected attacks. Spectral strengths and harmonic scores are
    different quantities. Each list contains (pitch, strength) pairs in descending order.
    """
    if times is None:
        times = attacks(x)[0]
    low = spectrum(x, 211, 160, 8192)
    high = spectrum(x, 92, 160, 4096)
    grid, scores = salience(x)
    for t in times:
        j = round(t * 100)
        if not 0 <= j < len(low):
            raise ValueError("Time outside the excerpt")
        p = signal.find_peaks(scores[j], distance=13)[0]
        p = p[np.argsort(-scores[j, p])[:2]]
        yield (t, peaks(low[j], 2, 25, 160), peaks(high[j], n, 165, 1850),
               list(zip(grid[p], scores[j, p])))


def compose(notes, parts, duration, tempo=500000, ppq=960):
    """Return MIDI bytes. notes = [(start, end, pitch, velocity, channel), ...].

    parts maps zero-based channel to (track name, GM program). Channel 9 is drums.
    Times in seconds. Use the last onset for simultaneous duplicates on one key.
    """
    def tick(t):
        return round(t * ppq * 1e6 / tempo)

    midi = mido.MidiFile(type=1, ticks_per_beat=ppq)
    timing = midi.add_track()
    timing.append(mido.MetaMessage("set_tempo", tempo=tempo))
    timing.append(mido.MetaMessage("end_of_track", time=tick(duration)))
    keys = defaultdict(dict)
    for a, b, pitch, velocity, channel in notes:
        if channel not in parts or not 1 <= velocity <= 127:
            raise ValueError("Check channel and velocity")
        start, end = tick(max(0, a)), tick(min(duration, b))
        if start >= end:
            raise ValueError("Empty note after clipping")
        keys[channel, int(pitch)][start] = (end, int(velocity))

    events = defaultdict(list)
    for (channel, pitch), by_start in keys.items():
        next_onset = tick(duration)
        for start in sorted(by_start, reverse=True):
            end, velocity = by_start[start]
            events[channel].extend([(start, velocity, pitch), (min(end, next_onset), 0, pitch)])
            next_onset = start
    for ch, (name, program) in parts.items():
        if not events[ch]:
            continue
        track = midi.add_track(name)
        if ch != 9:
            track.append(mido.Message("program_change", channel=ch, program=int(program)))
        prev = 0
        for now, v, key in sorted(events[ch]):
            track.append(mido.Message("note_on" if v else "note_off", channel=ch,
                                      note=key, velocity=v, time=now - prev))
            prev = now
        track.append(mido.MetaMessage("end_of_track", time=tick(duration) - prev))
    buf = io.BytesIO()
    midi.save(file=buf)
    return buf.getvalue()
