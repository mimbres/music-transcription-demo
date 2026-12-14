# Automatic music transcription with an LLM and classical signal processing

**Abstract.** We asked Astra 6.3 to transcribe recordings into multitrack MIDI. It could listen, write signal processing code and inspect the results. We then restricted what Astra could observe on one Slakh track. With direct listening alone, Astra placed 60 of 61 bass attacks within 50 ms and got none of their pitches right. With only the numbers returned by its own code, it recovered all 61 pitches at the right times. Across pitched parts, DSP only reached 89.13% Note F1. It also led the three runs on Multi onset F1 at 77.77%. We show how Astra exploited repeated attacks on this track and followed the pitch of a singer between semitones on a pop recording.

## 1. Results across ten complete recordings

Astra 6.3 Extra High could listen to the mix and run digital signal processing (DSP) code of its own design. It had no stems or specialist transcription model. We used reference notes only to score the finished MIDI.

| Recording | Note F1 | Multi onset F1 | Multi onset-offset F1 |
|:---|---:|---:|---:|
| MAESTRO 372 | 90.84 (90.99) | 90.84 (90.99) | 45.27 (45.44) |
| [MAESTRO 558](https://mimbres.github.io/music-transcription-demo/#MAESTRO_2013_14_R1_3) · train | 94.78 (95.10) | 94.78 (95.10) | 65.50 (65.59) |
| Slakh Track02054 | 50.82 (51.10) | 31.53 (31.58) | 22.45 (22.50) |
| [Slakh Track02098](https://mimbres.github.io/music-transcription-demo/#Slakh_Track02098) | 89.53 (89.53) | 60.03 (60.03) | 46.24 (46.24) |
| URMP 13 | 92.73 (95.91) | 92.73 (95.91) | 87.73 (90.45) |
| URMP 31 | 92.04 (94.23) | 92.04 (94.23) | 79.04 (81.44) |
| MusicNet_EM 2191 · strings | 98.91 (99.09) | 98.91 (99.09) | 90.53 (90.71) |
| MusicNet_EM 2106 · strings | 77.14 (78.20) | 77.14 (78.20) | 42.59 (43.31) |
| MusicNet_EM 1819 · winds | 90.73 (91.89) | 87.16 (88.24) | 28.79 (29.10) |
| MusicNet_EM 2416 · winds | 84.47 (89.95) | 83.67 (88.93) | 63.35 (66.57) |

*Table 1. F1 in percent at 50 ms (100 ms). Each row is a single performance. The [recording list and scores](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/eval_output.csv) give the split for each piece.*

**Note F1** matches pitch and onset one-to-one across pitched instruments. **Multi onset F1** also requires the instrument group and includes drums. **Multi onset-offset F1** checks pitched releases within 50 ms or 20% of the reference duration, whichever is longer. Both Multi scores match drums by onset and drum group. See the [YourMT3 scorer for the demo recordings](https://github.com/mimbres/music-transcription-demo/blob/main/evaluate.py).

Astra recovered most attacks in both URMP ensembles. The wind parts in MusicNet_EM 1819 show how much a focus on attacks can hide. Requiring the right release took Multi F1 from 87.16 to 28.79. Even within Slakh, Note F1 ranged from 50.82 to 89.53. What accounts for such differences?

---

## 2. What a pop reference can miss

A score can fall even when a transcription captures a part that a listener can hear. In [MulTTiPop](https://arxiv.org/abs/2607.08756), a multitrack MIDI arrangement is aligned by beat to a commercial recording. Even with the beats in the right places, the arrangement can leave out parts or add doublings. Both affect the scores on the 60.19-second excerpt nJmBk-XXgAV.

### The cost of including a piano part

[Listen from 0:02](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-astra-extra-high/notes/2). Our listener heard piano chords, possibly electric piano, with a higher melodic line weaving through them. In the Listening + DSP runs, Ultra and Extra High caught the chords and missed much of the upper line. In the reference, the piano sound plays the vocal melody. There is no independent piano accompaniment.

Extra High put G2, G3, B3, D4 and G4 on piano around 2.40 s. Some of those pitches occur in the reference strings. None can score as piano. This happens throughout the excerpt. We can calculate exactly what incentive that creates for a transcription system.

| Extra High · Listening + DSP | Predicted notes | Matches at 50 ms | Multi onset F1 |
|:---|---:|---:|---:|
| Complete MIDI | 829 | 207 | 34.64 (37.99) |
| Piano omitted from scoring | 529 | 207 | 46.26 (50.73) |

*Table 2. F1 in percent at 50 ms (100 ms). With 366 reference notes, F1 at 50 ms is twice 207 divided by the sum of 366 and the predicted count. Both rows use the same saved transcription.*

Deleting the entire part from the comparison earns 11.62 points at 50 ms. The score rewards the omission even if a listener prefers the chords. The missing upper line is harder to assess without a separate piano part. The score gives us no way to decide which of the 300 piano notes belong.

### A doubled melody changes the target

[At 0:01](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV/notes), the reference strings follow the voice. Across the excerpt, 114 of 116 vocal notes have an exact pitch and onset duplicate in the strings. One well-tracked melody can satisfy only one copy. [At 0:33](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV/notes/33), the listener heard the strings swell into several moving parts. The same reference gives little guidance about those inner voices.

On a [different 10-second MulTTiPop excerpt](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_VMgJDdjWoqK), Drum F1 reached 96.84% at both tolerances while Note F1 was 46.85% (49.25%). In [RWC-Pop M02, track 5](https://mimbres.github.io/music-transcription-demo/#RWC-Pop_M02_05), the corresponding scores were 51.61% and 44.25% at both tolerances. MulTTiPop groups related drums. RWC-Pop requires the individual drum pitch.

For precise error counts we therefore start with recordings whose note labels come from the performance itself. [MAESTRO](https://magenta.tensorflow.org/datasets/maestro) captures piano events during performance. [Slakh](https://arxiv.org/abs/1909.08494) renders audio from MIDI, so we can check exactly which parts played together. Its synthetic attacks also give the analysis a regularity that we cannot assume in a studio recording.

---

## 3. Separating direct listening from signal analysis

We ran Astra 6.3 Extra High three times on the same 78.61-second mix of [Slakh Track02098](https://mimbres.github.io/music-transcription-demo/#Slakh_Track02098-dsp-only). Each run started independently. We varied how the model could examine the recording while choosing notes.

- **Direct listening.** Astra received audio clips through its audio input. It could replay sections at original speed without measuring the signal. It fixed the score before using Python to encode it as MIDI.
- **DSP only.** Astra could write Python to inspect the waveform. Only numerical results came back to the model. It could neither hear the mix nor audition its transcription.
- **Listening + DSP.** Astra could do both. It also listened to filtered passages, differences between repeated phrases and a synthesized draft.

| Measure | Direct listening | DSP only | Listening + DSP |
|:---|---:|---:|---:|
| Multi onset F1 | 23.32 | **77.77** | 60.03 |
| Multi onset-offset F1 | 21.34 | **57.31** | 46.24 |
| Multi onset F1 (no drums) | 3.62 | **68.25** | 42.55 |
| Note F1 | 7.07 | 89.13 | **89.53** |
| Drum F1 | 71.34 | **97.07** | 94.61 |
| Time to MIDI | 9 min 11.5 s | 11 min 32.7 s | 17 min 12.9 s |

*Table 3. F1 in percent. All five scores were identical at 50 and 100 ms. The no-drums row requires the instrument group on the same notes used for Note F1. Drum F1 scores only percussion.*

### What could Astra hear?

We first ignored pitch and instrument and matched pitched note starts one-to-one within 50 ms. Direct listening matched 497 of 637 reference events with 579 predictions, or **81.74%** F1. Requiring the right pitch left just 43 matches. Even accepting any octave of the right pitch class yielded only 80. Could the whole piece simply be in the wrong key? Trying all 12 transpositions after scoring, the best shift (+3 semitones) gave only 230 pitch-class matches, or 37.83% F1. The published scores use no shift.

The bass makes the distinction audible. In the first four attacks, the reference plays E♭2, B♭2, A♭2 and B♭2 at 1.6-second intervals. Direct listening put G2, D2, E2 and B1 on those beats. Over the full piece it matched 60 of 61 bass attacks by time and **zero** by time and pitch. Both DSP runs matched all 61 with pitch, adding one extra bass note with DSP only and two with listening.

Drums explain the apparent contradiction between 7.07 Note F1 and 23.32 Multi onset F1. The [direct listening run](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098-audio-only_trajectory.jsonl) matched 178 drum hits but only 22 pitched notes with their instrument group. Pooling those hits with the pitched notes lifts Multi onset F1. The timing result is specific to a piece with a highly regular pulse.

---

## 4. How Astra found the repeated E♭

How often would Astra need to test for a new note? In the DSP-only run, it measured the spectrum in 40 ms Hann windows every 4 ms. It summed positive changes in log magnitude across frequency bins to obtain spectral flux. Autocorrelating that signal showed how often the pattern of attacks recurred. Peaks at 0.4, 0.8 and 1.6 s suggested a pulse. Additional attacks fell halfway between 0.4 s positions, so Astra tested a **200 ms subdivision**. At the chosen tempo of 75 BPM, that is a sixteenth note. After transcription, we found 636 of 637 reference attacks on that grid, excluding drums. The grid gave Astra a short list of possible times for every pitch.

![Astra sends Python an onset analysis, inspects candidate pitches, tests four harmonics and enters three repeated E-flat notes.](AMT-tools.svg)

*Figure 1. Selected exchanges in the [Slakh DSP-only log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098-dsp-only_trajectory.jsonl). We recomputed the displayed coefficients from the mix using the original analysis settings. Autocorrelation is relative to zero lag. Similarities are rounded to two decimals.*

### From a peak to a new note

A peak near 311 Hz could come from a new E♭4, a ringing E♭4 or a harmonic of a lower note. Astra compared the complex Fourier coefficients near 311, 622, 933 and 1,245 Hz in successive 200 ms windows. It scaled each partial by its magnitude in the 14.8 s template, then took the real part of the normalized complex inner product. The comparison rewards agreement in phase as well as relative strength.

Astra still had to decide whether a note had been struck again. At 15.0 s there was still energy in those bands, yet the similarity was negative. At 15.2 and 15.6 s the phases lined up again and the level rose. Astra wrote three separate attacks. It gave the middle E♭4 just 170 ms, leaving room for C4 at 15.4 s. This test exploited a feature of the rendered instrument. Each strike reproduced a remarkably similar waveform. Only after scoring did we learn that the reference put these three attacks on piano.

---

## 5. Why the two DSP runs disagreed on instruments

Astra used the same Python session throughout the Slakh DSP-only run. It submitted **65 blocks of code** from opening the recording through saving and checking the MIDI. The [public log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098-dsp-only_trajectory.jsonl) summarizes that work in **11 entries**. Some submissions only printed an intermediate table or checked the time. The crucial step was deciding which candidates to keep.

| Tool | What Astra asked it to do |
|:---|:---|
| functions.exec | Start Python with exec_command and send each code block to the running session with write_stdin. |
| SoundFile | Read the 16 kHz mono mix once. |
| NumPy and SciPy | Compute spectra, envelopes and correlations. Compare attacks above 5.5 kHz to separate recurring percussion patterns. |
| Python note lists | Enter grid positions for each pitch and part. Choose durations from decay and the next attack. End overlaps before reattacks. |
| Mido | Write the five parts to MIDI and read back the notes, programs and times. |

*Table 4. The agent wrote the analysis code. None of these libraries supplied a finished transcription.*

This is the [agentic loop](https://arxiv.org/abs/2210.03629) in this experiment. A result such as a persistent spectral peak changed the next question Astra asked. For the repeated E♭4, Astra itself entered grid indices 74, 76 and 78 in a list and multiplied each by 0.2 s. Its multipitch analysis drew on the familiar idea of [combining evidence across harmonics](https://archives.ismir.net/ismir2006/paper/000125.pdf). The choice of a repeated attack as a template came from this recording.

### The guitar part in the reference

At [14.8–15.6 s](https://mimbres.github.io/music-transcription-demo/#Slakh_Track02098-dsp-only/notes/14.8), both DSP runs recovered all eight pitches and onsets. The reference piano plays E♭4 three times with C4 between the last two. Guitar plays F3, then G3 and B♭3 together, then F3 again. DSP only put all eight on guitars and received four instrument matches. Listening + DSP exchanged the two parts and received none.

The [combined run](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098_trajectory.jsonl) subtracted recurring phrases, projected eight harmonics in shorter windows and auditioned a draft. Across the song it matched 526 pitched notes, compared with 525 for DSP only. Requiring the instrument group left **250 versus 402**. Of 236 reference guitar notes, just 7 matched as guitar in the combined run, compared with 217 in DSP only. One run per condition cannot establish that listening caused the difference.

Doubling accounted for other losses. At 7.2 s the reference has five pitched attacks on three pitches. DSP only found B♭3, E♭4 and G4 once each. Across the piece, 45 of its 112 missed reference notes had the very same pitch and start as another reference note that the transcription covered.

---

## 6. How a sung slide became a MIDI note

Return to the 60.19 s MulTTiPop excerpt. Listen to [the singer at 0:37](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV/notes/37) and follow the upper dark band in Figure 2A. Around 37.6 s it bends upwards while a second band near 590 Hz stays almost level. A program that picks the strongest peak can jump between them. Here the question is which moving peaks belong to the same voice.

![The original mix near the second harmonic of the voice, with the DSP-only pitch trace above and three MIDI vocal lines on the same time axis below.](AMT-vocal.png)

*Figure 2. In A, darker blue indicates more energy in the original mix (64 ms Hann window, 2.5 ms hop). Red shows twice the fundamental frequency implied by the new vocal MIDI, including bends. In B, the reference and two earlier transcriptions share the same time axis. The spectrum includes the accompaniment.*

### How the earlier Ultra run followed the voice

With listening and DSP, Ultra tested candidate pitches spaced ten cents apart every 10 ms. A semitone spans 100 cents. It combined evidence from the first seven harmonics, attenuated persistent background energy and penalized peaks between harmonics. Astra chose notes from the candidate lists and checked passages by ear. For each note it then searched within 1.65 semitones of the chosen pitch. It shrank uncertain deviations, smoothed the curve and sampled it every 20 ms. It skipped changes smaller than 100 pitch-wheel units (about 2.4 cents at a ±2 semitone range).

In the two Listening + DSP runs, Ultra and Extra High both wrote F4 at 37.53 s. Ultra started 124 cents below F4, rose to 25 cents above it by 37.65 s and settled back toward F4. Repeating the calculation from the mix reproduced all eight bend values on that note. Extra High played F4 straight. The reference starts F4 at 37.47 s. Both predictions miss at 50 ms and match at 100 ms. The evaluator compares the MIDI note number and start time. Removing every pitch bend would leave those scores unchanged.

---

## 7. Tracking the singer from numbers alone

For a new run on the same 60.19 s mix, we asked Astra Extra High to capture sung pitch bends using numerical measurements alone. We made that request explicit this time, so the presence of bends cannot be attributed to the change in listening access. The [MulTTiPop log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MulTTiPop/MulTTiPop_nJmBk-XXgAV/MulTTiPop_nJmBk-XXgAV-dsp-only_trajectory.jsonl) records the measurements that led to the [vocal solo](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-dsp-only/notes/37).

Astra finished in 15 min 27.2 s. The MIDI contains 135 vocal notes with 3,321 pitch-wheel messages, 341 piano notes and 26 notes assigned tentatively to strings. Astra found no independent drum pattern.

### Which peaks move together?

Astra wrote a different tracker in NumPy and SciPy. Every 10 ms it tested pitch candidates a tenth of a semitone apart on a 60 ms window. For each of 12 harmonics it compared energy at the expected frequency with energy 49 Hz to either side and with the local background over time. Dynamic programming linked the candidates into a continuous line and allowed gaps when the singer stopped.

Astra marked note boundaries, then refined the pitch within two semitones of each note. At 24.94 s, a 175 Hz accompaniment competed with the voice. The partial near 379 Hz suggested a fundamental near 189.5 Hz. Astra used this harmonic to refine the pitch through the dip.

At 24.95 s, the estimate was 189.23 Hz, about 61 cents below G3. Astra kept G3 and used Mido to write a pitch-wheel value of −2,493. With a two-semitone range, each semitone takes 4,096 units. By 25.04 s the value had returned to +34. This preserved the dip inside one note. At [37.51 s](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-dsp-only/notes/37), it began F4 about 170 cents low and followed the rise visible in Figure 2A.

| MulTTiPop · nJmBk-XXgAV | Note F1 | Multi onset F1 | Vocal Note F1 |
|:---|---:|---:|---:|
| Extra High · Listening + DSP | 37.15 (40.00) | 34.64 (37.99) | **60.32 (73.02)** |
| Extra High · DSP only | **50.92 (54.84)** | 17.05 (20.74) | 53.39 (65.34) |
| Ultra · Listening + DSP | 39.78 (42.54) | 31.12 (34.44) | 52.31 (65.38) |

*Table 5. F1 in percent at 50 ms (100 ms). The last column restricts Note F1 to the vocal tracks. We map each vocal part to Singing Voice, independent of its playback patch. Neither the reference nor these transcriptions contain drum notes.*

### Why the rankings reverse

At 50 ms, the two Extra High runs matched 222 pitched events with listening and 221 without. DSP only proposed 502 notes versus 829, so Note F1 rose from 37.15 to 50.92. But it assigned 341 notes to piano. Without the piano, at most 75 of those 221 matches are possible. With instrument groups enforced, Listening + DSP retained 207 matches and DSP only retained 74. Those 74 comprise 67 vocal notes and seven string notes. At least 146 of the 221 matches therefore relied on a piano part the reference could never credit as piano.

---

## 8. What the agent contributed

What worked on Slakh Track02098 was a sequence of familiar measurements chosen for this particular performance. The periodicity in spectral flux suggested a grid. Repetition supplied a template for testing an ambiguous pitch. Neither observation specifies a finished transcription. Astra chose what to compare, wrote the code, interpreted the result and assigned each note to a part. The 200 ms grid would make a poor starting point for the sliding voice in Figure 2.

In [MT3](https://arxiv.org/abs/2111.03017), a trained model transcribes many kinds of music with the same inference procedure. Here a single model could change the procedure from piece to piece. That makes the final MIDI a measure of the entire system’s performance. The bass result in Table 3 gives us a reason to ask separately which pitches the model can hear directly.

This evidence comes from individual runs on selected pieces. The other Slakh track reached only 50.82 Note F1 with listening and DSP. We have no three-way comparison on that recording, and no basis for ranking Astra against specialist systems across a dataset.

### What should the next benchmark measure?

**Keep a strict score on recordings with verifiable parts.** Report pitched Note F1 next to Multi onset F1 without drums, then show Drum F1 separately. The difference between the first two tells us the cost of instrument assignment on exactly the same notes. Pitched releases deserve their own check, as the wind example in Table 1 illustrates.

**Test alternative arrangements explicitly.** For pop, add a second score with one consistent role per track. Allow a single reassignment for the entire track and keep the vocal role separate. Count a persistently doubled melody once when evaluating melody. Keep independent chord tones. Report octave errors among pitch-class matches and the change in F1 from one fixed octave shift per track. [At 0:13](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-astra-extra-high/notes/13/bass), moving the bass in Extra High’s Listening + DSP run down an octave fixes C and E but displaces G and A. A correction chosen separately for each note would conceal that inconsistency.

**Evaluate the sung contour against the sound.** When reliable isolated vocals are available, compare pitch in cents through voiced frames, including the transitions. Use listening to adjudicate the uncertain cases. The demo includes [Speechless](https://mimbres.github.io/music-transcription-demo/#mw5VIEIvuMI), [K/DA Medley](https://mimbres.github.io/music-transcription-demo/#NHyb2IheqP0) and [Ditto](https://mimbres.github.io/music-transcription-demo/#Km71Rr9K-Bw) for listening without reference scores.

How much does adaptation matter? One way to find out is to give Astra a fixed set of measurement routines derived from earlier runs. On new recordings, compare that with letting it write additional tests. Both conditions would still require Astra to choose the notes. Repeating the runs would show how often the freedom to design a measurement changes the result.
