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

    def play(self, name: str) -> None:
        if self.muted or name not in self.sounds:
            return
        path = self.sounds[name]
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif sys.platform == "darwin":
                subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(["aplay", "-q", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

SHAPE_SPECS = pd.DataFrame([
    {
    "shape": "Triangle",
    "sides": 3,
    "weapon": "Twin Daggers",
    "hp": 115,
    "speed": 5.6,
    "spin": 0.24,
    "reach": 8.5,
    "damage": 16,
    "color": "#00F5D4",
    "desc": "Fast assassin | Dual spinning blades",
    },
    {
    #for this i should make the greatsword spinning slowl accelarate when you hit
    "shape": "Square",
    "sides": 4,
    "weapon": "Greatsword",
    "hp": 180,
    "speed": 3.8,
    "spin": 0.13,
    "reach": 12.5,
    "damage": 28,
    "color": "#FF595E",
    "desc": "Heavy bruiser | Giant greatsword",
    },
    {
    "shape": "Pentagon",
    "sides": 5,
    "weapon": "Orbiting Flail",
    "hp": 145,
    "speed": 4.4,
    "spin": 0.19,
    "reach": 11.0,
    "damage": 22,
    "color": "#FFCA3A",
    "desc": "Mid-range control | Heavy spiked ball on chain",
    },
    {
    "shape": "Hexagon",
    "sides": 6,
    "weapon": "Pulse Gun",
    "hp": 125,
    "speed": 4.1,
    "spin": 0.10,
    "reach": 7.5,
    "damage": 19,
    "color": "#8AC926",
    "desc": "Ranged artillery | Fires energy bolts",
    },
    {
    "shape": "Octagon",
    "sides": 8,
    "weapon": "Triple Beam Laser",
    "hp": 540,
    "speed": 2.4,
    "spin": 0.055,
    "reach": 26.0,
    "damage": 14,
    "color": "#C77DFF",
    "desc": "BOSS | 3-beam Attacks + Enrage at 50% HP",
    },
    ]).set_index("shape")

PLAYABLE_SHAPES = ["Triangle", "Square", "Pentagon", "Hexagon"]
ARENA_SIZE = 100.0

def train_unit_ai():
    # i think ill run like decision tree classifier
    rng = np.random.default_rng(7)
    n = 900
    hp_ratio = rng.uniform(0, 1, n)
    dist = rng.uniform(0, 100, n)
    is_ranged = rng.integers(0, 2, n)

    actions = []
    for hp, d, ranged in zip(hp_ratio, dist, is_ranged):
        if hp < 0.28 and d < 35:
            actions.append("Retreat")
        elif ranged == 1 and d < 36:
            actions.append("Kite")
        elif d > 42:
            actions.append("Charge")
        else:
            actions.append("Orbit")

    X = np.column_stack([hp_ratio, dist, is_ranged])
    clf = DecisionTreeClassifier(max_depth=4, random_state=7)
    clf.fit(X, actions)
    return clf

class ShapeFightArena:
    def __init__(self):
        self.audio = SynthAudio()
        self.ai_model = train_unit_ai()

        self.state = "MENU"  # "MENU" -> "PLAYING" -> "SHOP" -> "GAME_OVER"
        self.mode = "PURE"  # "PURE" or "MIX" for the type of shapes that are on the player team
        self.player_shape = "Triangle"

        self.enemy_mix = {"Triangle": 1, "Square": 1, "Pentagon": 1, "Hexagon": 0}
        self.ally_mix = {"Triangle": 0, "Square": 0, "Pentagon": 0, "Hexagon": 0}

        self.wave = 1
        self.gold = 0

        self.score = 0
        self.upg_spin = 1.0
        self.upg_reach = 1.0
        self.upg_dmg = 1.0
        self.upg_max_hp = 0.0
        self.shop_msg = ""

        self.keys_held = set()
        self.dash_cooldown = 0.0
        self.shake_frames = 0

        self.units_df = pd.DataFrame()
        self.projectiles = []
        self.hazards = np.empty((0, 2))

        self.damage_log = pd.DataFrame({
            "Shape": ["Triangle", "Square", "Pentagon", "Hexagon", "Octagon"],
            "Damage Dealt": [0.0, 0.0, 0.0, 0.0, 0.0],
        })

        self._build_figure()

    def _build_figure(self):
        plt.style.use("dark_background")
        sns.set_theme(
            style="darkgrid",
            rc={
                "axes.facecolor": "#161922",
                "figure.facecolor": "#0F1117",
                "grid.color": "#262B38",
                "text.color": "white",
                "axes.labelcolor": "white",
                "xtick.color": "white",
                "ytick.color": "white",
            },
        )

        self.fig, (self.ax_arena, self.ax_stats) = plt.subplots(1, 2, figsize=(14.5, 7.2), gridspec_kw={"width_ratios": [1.45, 1]})
        self.fig.canvas.manager.set_window_title("SIX SHAPES — Abstract Physics Brawler")

        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_key_release)
        self.fig.canvas.mpl_connect("button_press_event", self.on_mouse_click)

        self._draw_menu()

    def _draw_menu(self):
        self.ax_arena.clear()
        self.ax_arena.set_xlim(0, ARENA_SIZE)
        self.ax_arena.set_ylim(0, ARENA_SIZE)
        self.ax_arena.set_xticks([])
        self.ax_arena.set_yticks([])

        self.ax_arena.text(50, 93, "SIX SHAPES", fontsize=23, fontweight="bold", ha="center", color="#00F5D4")
        self.ax_arena.text(50,88,
        "SIX SHAPES - Abstract Physics Arena",
        fontsize=10,
        ha="center",
        color="#CCCCCC",)

        for idx, shp in enumerate(PLAYABLE_SHAPES):
            spec = SHAPE_SPECS.loc[shp]
            y_pos = 76 - idx * 10.5
            selected = shp == self.player_shape
            poly = RegularPolygon(
        (12, y_pos),
        numVertices=int(spec["sides"]),
        radius=3.5,
        facecolor=spec["color"],
        edgecolor="white" if selected else "none",
        linewidth=2.5,)
        self.ax_arena.add_patch(poly)

        tag = "  <-- (YOU)" if selected else ""
        self.ax_arena.text(18,y_pos + 1.0,
            f"[{idx + 1}] {shp} — {spec['weapon']}{tag}",
            fontsize=10.5,fontweight="bold",
            color=spec["color"] if selected else "white",)
        
        self.ax_arena.text(18,y_pos - 2.3,
          f"HP: {spec['hp']} | DMG: {spec['damage']} | {spec['desc']}",
          fontsize=8.5,
          color="#AAAAAA",)

        mode_color = "#FFCA3A" if self.mode == "PURE" else "#FF595E"
        self.ax_arena.text(50,32,
            f"[M] GAMEMODE: {self.mode}",
            fontsize=12.5,fontweight="bold",ha="center",
            color=mode_color,)

        if self.mode == "PURE":
            self.ax_arena.text(50,26,
            f"Every shape EXCEPT {self.player_shape} hunts you down! Octagon Boss every 3 waves.",
            fontsize=9.5,ha="center",
            color="white",)

            self.ax_arena.text(50,21,
            "Shop upgrades boost BOTH you and all Allied Teammates!",
            fontsize=9,ha="center",
            color="#00F5D4",)
        else:
            e_str = " | ".join([f"{k[:3]}:{v}" for k, v in self.enemy_mix.items()])
            a_str = " | ".join([f"{k[:3]}:{v}" for k, v in self.ally_mix.items()])
        self.ax_arena.text(50,26.5,
        f"Enemies [Q/W/E/R to +1]: {e_str}",
        fontsize=9.5,ha="center",color="#FF595E",
        fontweight="bold",)

        self.ax_arena.text(50,21.5,
        f"AI Allies [Z/X/V/B to +1]: {a_str}",
        fontsize=9.5,ha="center",color="#00F5D4",
        fontweight="bold",)

        self.ax_arena.text(50,16.5,
        "Press [C] to reset custom rosters",
        fontsize=8.5,ha="center",
        color="#BBBBBB",)

        mute_lbl = "MUTED" if self.audio.muted else "ON"
        self.ax_arena.text(50,10.5,
        f"[S] Synth Sound Effects: {mute_lbl}",
        fontsize=9,ha="center",
        color="#FFCA3A",)

        self.ax_arena.text(50,5,
        "Press [SPACE] to Start | Controls: [WASD/Arrows] Move, [Click] Dash",
        fontsize=10.5,fontweight="bold",ha="center",
        color="#00F5D4",)

        self._update_seaborn_panel()
        self.fig.canvas.draw_idle()

    def _draw_shop(self):
        self.ax_arena.clear()
        self.ax_arena.set_xlim(0, ARENA_SIZE)
        self.ax_arena.set_ylim(0, ARENA_SIZE)
        self.ax_arena.set_xticks([])
        self.ax_arena.set_yticks([])

        self.ax_arena.text(50,90,
        f"WAVE {self.wave - 1} CLEARED!",
        fontsize=21,fontweight="bold",ha="center",
        color="#00F5D4",)

        self.ax_arena.text(50,83,
        f"Gold: {self.gold}g | Next Wave: {self.wave}"+ (" (OCTAGON BOSS!)" if self.wave % 3 == 0 else ""),
        fontsize=11.5,fontweight="bold",ha="center",
        color="#FFCA3A",)

        self.ax_arena.text(50,77.5,
        "All upgrades apply to BOTH You and your AI Allied Squad!",
        fontsize=9.5,ha="center",
        color="#8AC926",)

        ally_cnt = len(self.units_df[self.units_df["team"] == "ally"])
        upgrades = [
        (" Squad Spin Upgrade (+20% Spin Speed)", "40g", f"Squad: {self.upg_spin:.2f}x"),
        (" Squad Weapon Extension (+15% Weapon Reach)", "45g", f"Squad: {self.upg_reach:.2f}x"),
        (" Squad Increased Damage (+25% Damage)", "50g", f"Squad: {self.upg_dmg:.2f}x"),
        (" Squad Improved Plating (+35 Max HP & Full Heal)", "35g", f"Bonus HP: +{int(self.upg_max_hp)}"),
        (" Recruit Upgraded Teammate", "60g", f"Allies: {ally_cnt}/6"),
        ]
        for idx, (label, cost, status) in enumerate(upgrades):
            y = 66 - idx * 10.0
            self.ax_arena.text(12, y, label, fontsize=10.5, fontweight="bold", color="white")
            self.ax_arena.text(71, y, cost, fontsize=10.5, fontweight="bold", color="#FFCA3A")
            self.ax_arena.text(80, y, status, fontsize=9.5, color="#AAAAAA")
        if self.shop_msg:
            self.ax_arena.text(50, 14, self.shop_msg, fontsize=10.5, fontweight="bold", ha="center", color="#8AC926")
            self.ax_arena.text(50,6,
            "Press [1-5] to Buy Squad Upgrade | Press [SPACE] to start the next wave",
            fontsize=11,
            fontweight="bold",
            ha="center",
            color="#00F5D4",)
        self._update_seaborn_panel()
        self.fig.canvas.draw_idle()

        # i think the formatting in the code above might be cooked a little i gotta fix  it later

    def start_game(self):
        self.state = "PLAYING"
        self.wave = 1
        self.gold = 0
        self.score = 0
        self.upg_spin = 1.0
        self.upg_reach = 1.0
        self.upg_dmg = 1.0
        self.upg_max_hp = 0.0
        self.projectiles.clear()
        self.hazards = np.empty((0, 2))
        self.damage_log["Damage Dealt"] = 0.0

        p_spec = SHAPE_SPECS.loc[self.player_shape]
        rows = [{
        "id": 0,
        "team": "player",
        "shape": self.player_shape,
        "x": 50.0,
        "y": 50.0,
        "vx": 0.0,
        "vy": 0.0,
        "radius": 3.6,
        "hp": float(p_spec["hp"]),
        "max_hp": float(p_spec["hp"]),
        "angle": 0.0,
        "hit_cd": 0.0,
        "shoot_cd": 0.0,
        "enraged": False,
        }]

        if self.mode == "MIX":
            next_id = 1
            for shp, cnt in self.ally_mix.items():
                for _ in range(cnt):
                    rows.append(self._make_ai_unit(next_id, "ally", shp, 45.0, 50.0, 1.0))
                    next_id += 1
        self.units_df = pd.DataFrame(rows)
        self.spawn_wave()

    def _make_ai_unit(
        self, uid, team, shp, x, y, hp_mult):
        spec = SHAPE_SPECS.loc[shp]
        ang = np.random.uniform(0, 2 * np.pi)
        bonus = self.upg_max_hp if team == "ally" else 0.0
        base_hp = float(spec["hp"]) * hp_mult + bonus
        radius = 6.4 if shp == "Octagon" else 3.4
        return {
            "id": uid,
            "team": team,
            "shape": shp,
            "x": x,
            "y": y,
            "vx": math.cos(ang) * spec["speed"] * 0.5,
            "vy": math.sin(ang) * spec["speed"] * 0.5,
            "radius": radius,
            "hp": base_hp,
            "max_hp": base_hp,
            "angle": ang,
            "hit_cd": 0.0,
            "shoot_cd": np.random.uniform(0.3, 1.0),
            "enraged": False,
        }