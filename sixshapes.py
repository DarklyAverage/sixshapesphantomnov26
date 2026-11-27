import math
import os
import subprocess
import sys
import tempfile
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, RegularPolygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.spatial.distance import cdist
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

class SynthAudio:
    #lemme try  out this music thing

    def __init__(self, sample_rate: int = 22050):
        self.sr = sample_rate
        self.muted = False
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.sounds: dict[str, str] = {}
        self._generate_all()

    def _save_wav(self, name: str, wave: np.ndarray) -> None:
        wave = np.clip(wave, -1.0, 1.0)
        pcm = (wave * 32767).astype(np.int16)
        path = os.path.join(self.tmp_dir.name, f"{name}.wav")
        wavfile.write(path, self.sr, pcm)
        self.sounds[name] = path

    def _generate_all(self):
        #hit
        t = np.linspace(0, 0.08, int(self.sr * 0.08), False)
        freq = np.linspace(320, 90, len(t))
        env = np.exp(-t * 35)
        self._save_wav("hit", 0.45 * np.sin(2 * np.pi * freq * t) * env)

        #laser or whatev
        t = np.linspace(0, 0.09, int(self.sr * 0.09), False)
        freq = np.linspace(950, 260, len(t))
        env = np.exp(-t * 28)
        self._save_wav("shoot", 0.30 * np.sign(np.sin(2 * np.pi * freq * t)) * env)

        #dash
        t = np.linspace(0, 0.14, int(self.sr * 0.14), False)
        rng = np.random.default_rng(1)
        noise = rng.uniform(-1, 1, len(t))
        tone = np.sin(2 * np.pi * np.linspace(180, 520, len(t)) * t)
        env = np.exp(-t * 18)
        self._save_wav("dash", 0.35 * (0.5 * noise + 0.5 * tone) * env)

        #shop upgrade chime
        notes = [523.25, 659.25, 783.99, 1046.50]
        chunks = []
        for f in notes:
            tn = np.linspace(0, 0.055, int(self.sr * 0.055), False)
        chunks.append(0.35 * np.sin(2 * np.pi * f * tn) * np.exp(-tn * 16))
        self._save_wav("upgrade", np.concatenate(chunks))

        #boss enrage alarm
        t = np.linspace(0, 0.36, int(self.sr * 0.36), False)
        siren_freq = np.where((t * 12).astype(int) % 2 == 0, 440.0, 620.0)
        env = np.exp(-t * 4)
        self._save_wav("enrage", 0.40 * np.sign(np.sin(2 * np.pi * siren_freq * t)) * env)

        # 6. Wave Clear Fanfare
        fanfare = [440.0, 554.37, 659.25, 880.0]
        f_chunks = []
        for idx, f in enumerate(fanfare):
            dur = 0.18 if idx == 3 else 0.07
        tn = np.linspace(0, dur, int(self.sr * dur), False)
        f_chunks.append(0.38 * np.sin(2 * np.pi * f * tn) * np.exp(-tn * 10))
        self._save_wav("victory", np.concatenate(f_chunks))

        #gaster motif
        #idk where to use this lol

        