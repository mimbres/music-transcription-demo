# Automatic music transcription with an LLM agent and classical signal processing

**Abstract.** When a language model transcribes music, which notes can it hear directly? We asked Astra 6.3 to turn recordings into multitrack MIDI. As an LLM agent, Astra could choose an analysis, run code and use the result to design its next test. We varied what it could hear and measure on one Slakh mix. Listening alone, Astra placed 60 of 61 bass attacks within 50 ms but got none of their pitches right. With only numerical results from signal processing code it wrote itself, Astra recovered all 61 pitches at the right times. We trace how the model distinguished a repeated note from a sustained one and how it revised a guitar part. On a pop recording, a separate analysis followed a singer’s pitch between semitones.

## How the agent works

The same recording can reach the agent in two ways. It can hear the music directly or ask Python to measure the signal. Each tool call runs code written by the agent. The result helps it decide which notes to keep and what to test next.

![A prompt goes to the robot labeled Agent. Python reads the audio and returns measurements to the agent. A dashed arrow shows the optional listening path. Python writes the MIDI file and the agent reports the result.](AMT-agent.svg)

*Figure 1. With digital signal processing (DSP) alone, the listening path is disabled. The agent receives numbers from Python. After Python confirms the MIDI save, the agent sends its final answer.*

Suppose a pitch appears on two successive beats. Did the player strike the note twice or let it ring? On Slakh, the agent wrote a second test to compare the phases of four harmonics at each possible attack.

The agent can repeat this cycle of actions and observations, as in [ReAct](https://arxiv.org/abs/2210.03629). Would the same model have chosen the same notes if it could request measurements only from a fixed set of routines?

---

## 1. Results across ten complete recordings

We first gave Astra 6.3 Extra High both direct listening and access to DSP. It could design its own analysis for each recording. It had no isolated tracks or specialist transcription model. We compared the finished MIDI with the reference only after transcription.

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

### Which errors do the scores capture?

Astra recovered most attacks in both URMP ensembles. The wind parts in MusicNet_EM 1819 show how much a focus on attacks can hide. Requiring the right release took Multi F1 from 87.16 to 28.79. A listener could follow the right tune and still hear notes cut short or held too long.

The two Slakh tracks raise a different question. Note F1 ranged from 50.82 to 89.53, although Astra had the same access to both recordings. To understand a score like this we need to know what the reference captures and how Astra arrived at the notes.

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

## 4. Inside the Slakh DSP-only run

Astra opened the 16 kHz mono mix with SoundFile and kept one Python session running. It used `functions.exec` to start the session with `exec_command` and send code with `write_stdin`. NumPy and SciPy provided the numerical operations. Astra chose what to measure and entered the notes in a separate list for each part. Mido wrote those lists to MIDI.

| Analysis | Method | Purpose |
|:---|:---|:---|
| Rhythm | Short-time Fourier transform (STFT), spectral flux and autocorrelation | Estimate the beat and its subdivisions. |
| Pitch | Complex spectra and harmonic matching | Find pitches sounding together. |
| Repeated notes | Compare the phase and strength of four harmonics with a previous attack | Distinguish a new attack from a sustained note. |
| Instrument | Attack envelope, harmonic structure and decay | Assign notes to parts. |
| Drums | High-pass filtering at 5.5 kHz and waveform correlation | Identify recurring percussion sounds. |

*Table 4. Five analyses Astra implemented in Python for Slakh Track02098.*

### What the trajectory records

Astra submitted 65 blocks of code. The [public trajectory log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098-dsp-only_trajectory.jsonl) summarizes them in 11 entries. Here are selected fields from entries 3, 5 and 9.

```json
{
  "elapsed": 27.4849,
  "tool": "functions.exec / Python",
  "dominant_periods_s": [1.6, 0.8, 3.2, 4.8, 2.4, 0.4]
}
```

```json
{
  "elapsed": 141.774,
  "tool": "functions.exec / Python",
  "operation": "Resolve coincident partials through 0.2 s complex spectra, onset phase matching, and local envelopes",
  "repeated_melody_onsets_s": [14.8, 15.2, 15.6]
}
```

```json
{
  "elapsed": 684.8813,
  "tracks": 5, "note_count": 823, "ticks_per_quarter": 960
}
```

About **142 seconds into the analysis**, Astra logged three attacks starting at **14.8 seconds in the music**. Entry 9 describes the MIDI in memory, eight seconds before the save. Why did Astra rule out another E♭4 attack at 15.0 and 15.4 s?

---

## 5. How Astra found the repeated E♭

[Listen from 14.8 s](https://mimbres.github.io/music-transcription-demo/#Slakh_Track02098-dsp-only/notes/14.8). Press **Play** for the three E♭4s in **DSP only**. To hear them on piano, select **Ground truth**, click **0:14.80–0:15.60** and press **Play** again.

Astra measured the spectrum every 4 ms in 40 ms Hann windows. It summed positive changes in log magnitude across frequencies to obtain spectral flux. Peaks in its autocorrelation at 0.4, 0.8 and 1.6 s suggested a pulse. Some attacks fell halfway between 0.4 s positions, so Astra tested a **200 ms subdivision**, a sixteenth note at 75 BPM. After transcription, we found 636 of 637 pitched reference attacks on that grid.

![Astra sends Python an onset analysis, inspects candidate pitches, tests four harmonics and enters three repeated E-flat notes.](AMT-tools.svg)

*Figure 2. The analysis behind entries 3 and 5 in the [Slakh DSP-only log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098-dsp-only_trajectory.jsonl). We recomputed the displayed coefficients from the mix using the original analysis settings. Autocorrelation is relative to zero lag. Similarities are rounded to two decimals.*

### Which of the five positions mark a new E♭4?

A peak near 311 Hz could be a new E♭4, a ringing E♭4 or a harmonic of a lower note. To [combine evidence across harmonics](https://archives.ismir.net/ismir2006/paper/000125.pdf), Astra compared frequencies near 311, 622, 933 and 1,245 Hz against the attack at 14.8 s. It divided each complex Fourier coefficient by the corresponding template magnitude. The real part of the normalized inner product then measured how closely the phases and relative strengths agreed.

Astra looked for similarity above 0.75 and a level between 0.35 and 2 times the template’s. At 15.0 s the level was still 0.75, but the similarity was −0.14. At 15.2 s both tests passed. At 15.4 s both failed, and at 15.6 s both passed again. A fresh strike on this synthesized instrument repeated much of the same waveform.

Astra entered positions **74, 76 and 78** in its list for E♭4. Multiplying each by 0.2 s gives the three attacks in the log. It gave the middle note just 170 ms, leaving room for C4 at 15.4 s.

---

### Which instrument played the repeated notes?

[Compare the three MIDI files from 14.8 s](https://mimbres.github.io/music-transcription-demo/#Slakh_Track02098-dsp-only/notes/14.8). Follow the E♭4 row in each piano roll. All three have E♭4 at 14.8, 15.2 and 15.6 s, with a short C4 between the last two attacks. Only the reference gives this line to the piano.

![Aligned piano rolls for ground truth, DSP only and Listening + DSP. The three E-flat attacks coincide. Both transcriptions assign them to guitar.](AMT-piano-roll.svg)

*Figure 3. Slakh Track02098. Each panel shows the eight pitched notes that begin from 14.8 through 15.6 s. Bars extend to the MIDI release times. Colors and labels indicate the instrument group.*

Now follow F3, G3 and B♭3. DSP only put these four notes on guitar, as in the reference. Listening + DSP put them on piano, swapping the two parts. Both runs matched **all eight pitches and onsets**. Requiring the right instrument group left **four matches for DSP only and none for Listening + DSP**.

Bar length shows another difference. The B♭3 at 15.2 s lasts until 16.0 s in the reference. DSP only got its pitch, onset and instrument right but released it 320 ms early.

---

## 6. Revising the guitar part

At 22.8 s, Astra’s first list in the DSP-only run had a single piano E♭4. Was a guitarist playing E♭3 at the same time? The notes are an octave apart, so every harmonic of the piano note could also belong to the guitar.

### A second pitch under the piano

The odd harmonics of E♭3 fall between the harmonics of E♭4. Astra examined the seventh and eleventh near 1,087 and 1,709 Hz, using the sound at 16.4 s as a template. At each frequency it compared the amplitude and phase across five overlapping windows. At 22.8 s, both patterns recurred. Astra kept the piano note and added E♭3 on steel-string guitar.

| Time in mix | First note list | Saved MIDI | Reference MIDI |
|:---|:---|:---|:---|
| 16.4 s | Electric guitar C4 | Electric guitar C4 + guitar E♭3 | Piano C4 + guitar E♭3 |
| 22.8 s | Piano E♭4 | Piano E♭4 + guitar E♭3 | Piano E♭4 + guitar E♭3 |
| 29.2 s | No pitched attack | Guitar E♭3 | Guitar E♭3 |

*Table 5. Pitched attacks only. “Guitar” denotes steel-string acoustic guitar. We read the first lists from the code Astra ran and compared the saved MIDI with the reference after transcription. The public log summarizes the analysis and omits the draft lists.*

Astra’s first list contained **22 of the 32** E♭3 attacks on this guitar. It added nine, all of which matched the reference. The saved MIDI missed only the attack at 65.0 s.

Would applying both tests have produced the same list? When we repeated them, only four of the nine additions passed both, including the template itself. At 29.2 s, for example, the match at 1,709 Hz passed while the phase difference at 1,087 Hz exceeded the cutoff. The code records the edits but gives no single rule for accepting them.

Other edits failed. At 56.0, 62.4 and 68.8 s, Astra moved a piano F4 down to F3. The reference has no attack on either pitch at those times.

### Did the parts stay consistent across the song?

The [Listening + DSP run](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/Slakh/Slakh_Track02098/Slakh_Track02098_trajectory.jsonl) subtracted recurring phrases, projected eight harmonics in shorter windows and auditioned a draft. Across the song it matched 526 pitched notes, compared with 525 for DSP only. Requiring the instrument group left **250 versus 402**. Of 236 reference guitar notes, just 7 matched as guitar in the combined run, compared with 217 in DSP only. One run per condition cannot establish that listening caused the difference.

Doubling accounted for other losses. At 7.2 s the reference has five pitched attacks on three pitches. DSP only found B♭3, E♭4 and G4 once each. Across the piece, 45 of its 112 missed reference notes had the very same pitch and start as another reference note that the transcription covered.

---

## 7. How a sung slide became a MIDI note

Return to the 60.19 s MulTTiPop excerpt. Listen to [the singer at 0:37](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV/notes/37) and follow the upper dark band in Figure 4A. Around 37.6 s it bends upwards while a second band near 590 Hz stays almost level. A program that picks the strongest peak can jump between them. Here the question is which moving peaks belong to the same voice.

![The original mix near the second harmonic of the voice, with the DSP-only pitch trace above and three MIDI vocal lines on the same time axis below.](AMT-vocal.png)

*Figure 4. In A, darker blue indicates more energy in the original mix (64 ms Hann window, 2.5 ms hop). Red shows twice the fundamental frequency implied by the new vocal MIDI, including bends. In B, the reference and two earlier transcriptions share the same time axis. The spectrum includes the accompaniment.*

### How the earlier Ultra run followed the voice

With listening and DSP, Ultra tested candidate pitches spaced ten cents apart every 10 ms. A semitone spans 100 cents. It combined evidence from the first seven harmonics, attenuated persistent background energy and penalized peaks between harmonics. Astra chose notes from the candidate lists and checked passages by ear. For each note it then searched within 1.65 semitones of the chosen pitch. It shrank uncertain deviations, smoothed the curve and sampled it every 20 ms. It skipped changes smaller than 100 pitch-wheel units (about 2.4 cents at a ±2 semitone range).

In the two Listening + DSP runs, Ultra and Extra High both wrote F4 at 37.53 s. Ultra started 124 cents below F4, rose to 25 cents above it by 37.65 s and settled back toward F4. Repeating the calculation from the mix reproduced all eight bend values on that note. Extra High played F4 straight. The reference starts F4 at 37.47 s. Both predictions miss at 50 ms and match at 100 ms. The evaluator compares the MIDI note number and start time. Removing every pitch bend would leave those scores unchanged.

---

## 8. Tracking the singer from numbers alone

For a new run on the same 60.19 s mix, we asked Astra Extra High to capture sung pitch bends using numerical measurements alone. We made that request explicit this time, so the presence of bends cannot be attributed to the change in listening access. The [MulTTiPop log](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MulTTiPop/MulTTiPop_nJmBk-XXgAV/MulTTiPop_nJmBk-XXgAV-dsp-only_trajectory.jsonl) records the measurements that led to the [vocal solo](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-dsp-only/notes/37).

Astra finished in 15 min 27.2 s. The MIDI contains 135 vocal notes with 3,321 pitch-wheel messages, 341 piano notes and 26 notes assigned tentatively to strings. Astra found no independent drum pattern.

### Which peaks move together?

Astra wrote a different tracker in NumPy and SciPy. Every 10 ms it tested pitch candidates a tenth of a semitone apart on a 60 ms window. For each of 12 harmonics it compared energy at the expected frequency with energy 49 Hz to either side and with the local background over time. Dynamic programming linked the candidates into a continuous line and allowed gaps when the singer stopped.

Astra marked note boundaries, then refined the pitch within two semitones of each note. At 24.94 s, a 175 Hz accompaniment competed with the voice. The partial near 379 Hz suggested a fundamental near 189.5 Hz. Astra used this harmonic to refine the pitch through the dip.

At 24.95 s, the estimate was 189.23 Hz, about 61 cents below G3. Astra kept G3 and used Mido to write a pitch-wheel value of −2,493. With a two-semitone range, each semitone takes 4,096 units. By 25.04 s the value had returned to +34. This preserved the dip inside one note. At [37.51 s](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-dsp-only/notes/37), it began F4 about 170 cents low and followed the rise visible in Figure 4A.

| MulTTiPop · nJmBk-XXgAV | Note F1 | Multi onset F1 | Vocal Note F1 |
|:---|---:|---:|---:|
| Extra High · Listening + DSP | 37.15 (40.00) | 34.64 (37.99) | **60.32 (73.02)** |
| Extra High · DSP only | **50.92 (54.84)** | 17.05 (20.74) | 53.39 (65.34) |
| Ultra · Listening + DSP | 39.78 (42.54) | 31.12 (34.44) | 52.31 (65.38) |

*Table 6. F1 in percent at 50 ms (100 ms). The last column restricts Note F1 to the vocal tracks. We map each vocal part to Singing Voice, independent of its playback patch. Neither the reference nor these transcriptions contain drum notes.*

### Why the rankings reverse

At 50 ms, the two Extra High runs matched 222 pitched events with listening and 221 without. DSP only proposed 502 notes versus 829, so Note F1 rose from 37.15 to 50.92. But it assigned 341 notes to piano. Without the piano, at most 75 of those 221 matches are possible. With instrument groups enforced, Listening + DSP retained 207 matches and DSP only retained 74. Those 74 comprise 67 vocal notes and seven string notes. At least 146 of the 221 matches therefore relied on a piano part the reference could never credit as piano.

---

## 9. How much does designing the analysis matter?

In [MT3](https://arxiv.org/abs/2111.03017), a trained model transcribes many kinds of music with the same inference procedure. Astra used a 200 ms grid for the repeated attacks on Slakh and followed the singer in 10 ms steps on MulTTiPop. The Slakh comparison leaves open whether a model given a fixed set of measurements could have chosen the same notes.

| Condition | Native audio | DSP access | Algorithm design |
|:---|:---:|:---:|:---|
| Audio only | Yes | No | — |
| DSP only | No | Yes | Autonomous |
| Audio + fixed DSP | Yes | Yes | Predefined |
| Audio + adaptive DSP | Yes | Yes | Autonomous |

*Table 7. Proposed comparison. Native audio means Astra can hear the recording directly. Table 3 calls Audio only “Direct listening” and Audio + adaptive DSP “Listening + DSP.” We have yet to run Audio + fixed DSP.*

### What would a fixed set of DSP routines tell us?

Give both conditions with audio and DSP the same recording, playback options, starting routines and time budget. In **fixed DSP**, Astra can request a predefined measurement on any passage. In **adaptive DSP**, it can also modify the routines or write new tests. For example, if a routine returned only spectral magnitudes, the adaptive run could add the phase comparison in Figure 2. Astra chooses the notes in both cases. Freeze the initial routines before selecting new recordings and repeat each condition on each piece.

Comparing Audio only with Audio + fixed DSP would measure the effect of access to those routines. The difference between fixed and adaptive DSP would tell us how much Astra gains or loses by designing its own tests. The existing DSP runs on Slakh used different algorithms, so their scores alone cannot tell us whether listening helped. The ten recordings in Table 1 provide no basis for ranking Astra against specialist systems across a dataset.

### How should we score these runs?

**Separate parts from pitches.** Compare Note F1 with Multi onset F1 without drums on the same notes. Report Drum F1 and pitched releases separately.

**Allow for arrangement differences in a second score.** Keep the strict score. Also test one consistent instrument reassignment per track, keeping vocals separate. Count a persistently doubled melody once and keep independent chord tones. Report octave errors among pitch-class matches and the change from one fixed octave shift per track. [At 0:13](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_nJmBk-XXgAV-astra-extra-high/notes/13/bass), moving the bass in Extra High’s Listening + DSP run down an octave fixes C and E but displaces G and A.

**Check vocal contours against the recording.** Compare pitch in cents through voiced frames when isolated vocals are available. Listen to uncertain cases. The demo also includes [Speechless](https://mimbres.github.io/music-transcription-demo/#mw5VIEIvuMI), [K/DA Medley](https://mimbres.github.io/music-transcription-demo/#NHyb2IheqP0) and [Ditto](https://mimbres.github.io/music-transcription-demo/#Km71Rr9K-Bw) for listening without reference scores.

---

## Appendix A. Token use across ten recordings

For each minute of music in Table 1, Astra 6.3 Extra High used an average of **37,826 uncached input tokens**, **2,296,252 cached input tokens** and **8,173 output tokens**. We divided each token total by the combined duration of all ten recordings.

| Recording | Audio | To MIDI | Uncached input | Cached input | Output | Total |
|:---|---:|---:|---:|---:|---:|---:|
| MAESTRO 372 | 15:05 | 20:23 | 148,378 | 9,064,832 | 36,354 | 9,249,564 |
| MAESTRO 558 | 1:53 | 20:23 | 147,307 | 10,143,872 | 38,834 | 10,330,013 |
| Slakh Track02054 | 5:29 | 23:05 | 167,650 | 16,649,344 | 39,018 | 16,856,012 |
| Slakh Track02098 | 1:19 | 17:13 | 150,865 | 9,881,728 | 32,050 | 10,064,643 |
| URMP 13 | 0:47 | 11:06 | 127,036 | 5,553,024 | 20,682 | 5,700,742 |
| URMP 31 | 1:22 | 13:45 | 158,317 | 6,736,512 | 26,248 | 6,921,077 |
| MusicNet_EM 2191 | 1:43 | 8:29 | 81,635 | 3,809,536 | 15,183 | 3,906,354 |
| MusicNet_EM 2106 | 3:47 | 19:14 | 128,730 | 8,860,672 | 36,087 | 9,025,489 |
| MusicNet_EM 1819 | 2:57 | 15:18 | 151,851 | 7,976,320 | 28,982 | 8,157,153 |
| MusicNet_EM 2416 | 2:19 | 13:27 | 124,640 | 5,486,976 | 26,136 | 5,637,752 |
| **All ten** | **36:39** | **162:22** | **1,386,409** | **84,162,816** | **299,574** | **85,848,799** |

*Table 8. Audio duration and time to MIDI in minutes and seconds. Each row covers one Listening + DSP run. The total time adds up individual runs, some of which ran in parallel. [Per-recording data](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/eval_output.csv).*

### Why are the input counts so large?

When the agent asks for another measurement, the next model call can include the earlier conversation and tool results again. Codex counts that input on each call. On these ten recordings, **98.38% of input tokens** came from the cache. The total includes both kinds of input and the output. Estimating a price would require a rate for each category.

### Does the work scale with the length of the piece?

MAESTRO 372 lasts about 15 minutes. MAESTRO 558 lasts under two. Each took about 20 minutes to transcribe, and each used roughly 148,000 uncached input tokens. A short excerpt can still require the agent to write and check an entire analysis. We therefore compared the cost of starting from scratch with the cost of reusing code on the same excerpts.

We used fresh sessions for that comparison. The original ten-second MulTTiPop and RWC-Pop transcriptions shared a session. Several calls analyzed both recordings, so the log cannot tell us how many tokens either one would have used on its own.

---

## Appendix B. Can the agent save work by reusing code?

We asked Astra 6.3 Extra High to transcribe two ten-second excerpts. We chose the [MulTTiPop demo](https://mimbres.github.io/music-transcription-demo/#MulTTiPop_VMgJDdjWoqK) (VMgJDdjWoqK, 5–15 s) because we could recover its analysis code. The first ten seconds of [MAESTRO 558](https://mimbres.github.io/music-transcription-demo/#MAESTRO_2013_14_R1_3) tested whether those functions also helped on solo piano.

Each excerpt went to two independent agents. Both could listen and run Python. One wrote the analysis from scratch (**fresh**). The other started with the [recovered functions](https://github.com/mimbres/music-transcription-demo/blob/main/reusable_dsp.py) and could extend them (**reuse**). The functions contained no note lists or instrument assignments. None of the four agents consulted a reference or an earlier transcription. We opened the references for scoring only after all four MIDI files were final.

| Measurement | MulTTiPop · fresh | MulTTiPop · reuse | MAESTRO · fresh | MAESTRO · reuse |
|:---|---:|---:|---:|---:|
| Time to MIDI | 303.9 s | 307.3 s | 379.4 s | 367.2 s |
| Model calls | 23 | 26 | 26 | 27 |
| Uncached input | 91,334 | 73,703 | 96,617 | 100,334 |
| Cached input | 1,460,003 | 1,568,398 | 1,999,532 | 2,152,107 |
| Output | 10,446 | 9,764 | 13,706 | 12,316 |
| **Total tokens** | **1,561,783** | **1,651,865** | **2,109,855** | **2,264,757** |
| Notes in MIDI | [232](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MulTTiPop/MulTTiPop_VMgJDdjWoqK/MulTTiPop_VMgJDdjWoqK-10s-fresh.mid) | [156](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MulTTiPop/MulTTiPop_VMgJDdjWoqK/MulTTiPop_VMgJDdjWoqK-10s-reuse.mid) | [186](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MAESTRO/MAESTRO_558/MAESTRO_558-10s-fresh.mid) | [184](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/MAESTRO/MAESTRO_558/MAESTRO_558-10s-reuse.mid) |
| Note F1 | 47.13 (49.04) | 33.61 (33.61) | 96.57 (98.15) | 97.61 (97.61) |
| Multi onset F1 | 57.56 (58.54) | 48.50 (48.50) | 96.57 (98.15) | 97.61 (97.61) |
| Multi onset F1 (no drums) | 45.22 (46.50) | 29.41 (29.41) | 96.57 (98.15) | 97.61 (97.61) |
| Multi onset-offset F1 | 43.90 (44.88) | 34.73 (34.73) | 81.79 (83.38) | 84.35 (84.35) |
| Drum F1 | 97.92 (97.92) | 95.83 (95.83) | — | — |

*Table 9. One run per condition. The note counts link to the four new MIDI files. The demo players retain the earlier versions. F1 is in percent at 50 ms (100 ms). A dash indicates no drums. Time runs from the start of each task to MIDI save. Token counts cover each agent’s full session, including its final reply. [Data for all four runs](https://github.com/mimbres/music-transcription-demo/blob/main/outputs/astra-extra-high/reuse_eval.csv).*

### Which notes account for the difference?

**MulTTiPop.** At 50 ms, the fresh run proposed 129 guitar notes and matched 66 of the 94 in the reference. The reuse run proposed 57 and matched 30. That accounts for all 36 lost matches on pitched notes when we require the right instrument group. Both runs matched five bass notes and no vocal notes. At 0.21 s, both put the voice on G4 while the reference has G5. They matched 47 and 46 of the 48 drum hits, respectively.

**MAESTRO.** The reuse run finished 12.2 s sooner than the fresh run but used 7.3% more tokens. Of 193 piano attacks, the fresh run matched 183 at 50 ms and the reuse run matched 184. At 100 ms the order reversed, with 186 and 184 matches.

---

## Did the code save time or tokens?

Across the two clips, the reuse runs took **8.9 seconds less** than writing the analysis from scratch and used **8.6% fewer output tokens**. The agents made 53 model calls with reuse and 49 from scratch. The extra cached input outweighed the reductions in output and uncached input, so total tokens **rose by 6.7%**.

| Both excerpts | Time | Uncached input | Cached input | Output | Total tokens |
|:---|---:|---:|---:|---:|---:|
| From scratch | 683.4 s | 187,951 | 3,459,535 | 24,152 | 3,671,638 |
| Reuse | 674.4 s | 174,037 | 3,720,505 | 22,080 | 3,916,622 |
| Reuse + preparation | 751.6 s | 177,756 | 4,508,349 | 25,209 | 4,711,314 |

*Table 10. We summed the unrounded task times for both excerpts. The last row includes the time and tokens needed to prepare the functions once.*

### What did the agent still have to do?

We recovered the DSP code from the original MulTTiPop session. On the same clip, the functions reproduced the original spectra, onset detection curve and pitch scores. In both reuse runs, `attacks` proposed onset times and `candidates` returned bass peaks, higher-frequency spectral peaks and likely melody pitches.

The MulTTiPop agent used `trace` to find recurring sounds. The MAESTRO agent compared waveforms and inspected spectral peaks. Both chose the notes and parts before calling `compose` to write MIDI. Since both could add tests, the fixed DSP question in Table 7 remains open.

On MulTTiPop, reuse took three more calls and 5.8% more total tokens than starting from scratch. Much of the difference in uncached input arose before either agent analyzed the audio. Each first call contained about 26,300 input tokens. Only 502 were uncached with reuse, compared with 15,680 from scratch. That first call accounts for 15,178 of the 17,631 uncached input tokens saved.

### When does preparation pay off?

Writing and checking the functions took 77.2 s and four calls in an existing session. Cached input accounted for 787,844 of the 794,692 tokens. Including this step, reuse took 68.2 s longer than starting from scratch across the two clips. That excludes the original development work and the search for the code. One run per condition gives us no reliable estimate of savings per song.

### Could the agent edit a list of candidates?

A function could keep candidate notes in Python and let the agent select groups by ID. It would return detailed measurements only on request. Could the agent then recover the MulTTiPop guitar chords in fewer calls than either run in Table 9?

---

## Appendix C. Example transcription prompt

*Adapted from the request for a complete recording under the Listening + DSP condition.*

> Transcribe the entire recording into a single multitrack MIDI file. Use a separate track for each instrument and a separate drum track if you hear percussion. Capture the pitch, onset and duration of each note. Keep the timing aligned with the original recording.
>
> Use only the supplied mix. You may listen to any passage as often as you need and write your own signal processing code to analyze the audio. Do not use isolated tracks, reference scores, previous transcriptions, other transcription models or online sources.
>
> Start timing just before you first listen to or analyze the recording. Keep a brief log of the tools you use, what you measure and how the results affect the transcription. Include any changes you make to the note lists.
>
> Stop the timer when you save the final MIDI. Return the MIDI and the log. Report the elapsed time, the recording duration, the number of instruments and the total note count. Leave the MIDI unchanged for evaluation.
