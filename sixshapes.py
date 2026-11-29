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

    def _make_ai_unit(self, uid, team, shp, x, y, hp_mult):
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

    def spawn_wave(self):
        self.projectiles.clear()

        friendly_df = self.units_df[
            self.units_df["team"].isin(["player", "ally"])].copy()

        friendly_df["hp"] = np.minimum(
            friendly_df["max_hp"],
            friendly_df["hp"] + friendly_df["max_hp"] * 0.25)

        p_mask = friendly_df["team"] == "player"
        friendly_df.loc[p_mask, "x"] = 50.0
        friendly_df.loc[p_mask, "y"] = 50.0
        friendly_df.loc[p_mask, "vx"] = 0.0
        friendly_df.loc[p_mask, "vy"] = 0.0

        enemy_rows = []
        next_id = int(friendly_df["id"].max()) + 1 if len(friendly_df) > 0 else 1

        if self.mode == "PURE":
            other_shapes = [s for s in PLAYABLE_SHAPES if s != self.player_shape]
            count = 2 + self.wave
            chosen_shapes = list(np.random.choice(other_shapes, size=count))
        else:
            chosen_shapes = []
            scale = max(1, (self.wave + 1) // 2)

            for shp, cnt in self.enemy_mix.items():
                chosen_shapes.extend([shp] * (cnt * scale))

        if not chosen_shapes:
            chosen_shapes = ["Square", "Triangle"]

        if self.wave % 3 == 0:
            chosen_shapes.append("Octagon")
            hp_mult = 1.0 + 0.12 * (self.wave - 1)

        for shp in chosen_shapes:
            edge = np.random.randint(0, 4)

            if edge == 0:
                ex, ey = np.random.uniform(10, 90), 91.0
            elif edge == 1:
                ex, ey = np.random.uniform(10, 90), 9.0
            elif edge == 2:
                ex, ey = 9.0, np.random.uniform(10, 90)
            else:
                ex, ey = 91.0, np.random.uniform(10, 90)

            enemy_rows.append(self._make_ai_unit(next_id, "enemy", shp, ex, ey, hp_mult))
            next_id += 1

        self.units_df = pd.concat([friendly_df, pd.DataFrame(enemy_rows)],ignore_index=True)

        if len(enemy_rows) >= 2:
            coords = self.units_df[self.units_df["team"] == "enemy"][["x", "y"]].values
            kmeans = KMeans(
            n_clusters=min(2, len(coords)),
            n_init=5,
            random_state=self.wave)

        kmeans.fit(coords)
        self.hazards = np.clip(kmeans.cluster_centers_, 15, 85)

    def on_key_press(self, event):
        key = (event.key or "").lower()
        self.keys_held.add(key)
        if key == "s" and self.state in ("MENU", "SHOP"):
            self.audio.muted = not self.audio.muted
            if self.state == "MENU":
                self._draw_menu()
            else:
                self._draw_shop()
            return

        if self.state == "MENU":
            shape_keys = {
            "1": "Triangle",
            "2": "Square",
            "3": "Pentagon",
            "4": "Hexagon"}

        if key in shape_keys:
            self.player_shape = shape_keys[key]
            self._draw_menu()

        elif key == "m":
            self.mode = "MIX" if self.mode == "PURE" else "PURE"
            self._draw_menu()

        elif self.mode == "MIX" and key in ("q", "w", "e", "r"):
            e_map = {
                "q": "Triangle",
                "w": "Square",
                "e": "Pentagon",
                "r": "Hexagon"}

            self.enemy_mix[e_map[key]] = min(5, self.enemy_mix[e_map[key]] + 1)
            self._draw_menu()

        elif self.mode == "MIX" and key in ("z", "x", "v", "b"):
            a_map = {
                "z": "Triangle",
                "x": "Square",
                "v": "Pentagon",
                "b": "Hexagon"}

            self.ally_mix[a_map[key]] = min(4, self.ally_mix[a_map[key]] + 1)
            self._draw_menu()
        elif self.mode == "MIX" and key == "c":
            self.enemy_mix = {k: 0 for k in self.enemy_mix}
            self.ally_mix = {k: 0 for k in self.ally_mix}
            self._draw_menu()

        elif key == " ":
            self.start_game()

        elif self.state == "SHOP":
            friendly_mask = self.units_df["team"].isin(["player", "ally"])

            if key == "1" and self.gold >= 40:
                self.gold -= 40
                self.upg_spin += 0.20
                self.shop_msg = "Squad Spin Speed +20%!"
                self.audio.play("upgrade")
                self._draw_shop()

            elif key == "2" and self.gold >= 45:
                self.gold -= 45
                self.upg_reach += 0.15
                self.shop_msg = "Squad Weapon Reach +15%!"
                self.audio.play("upgrade")
                self._draw_shop()

            elif key == "3" and self.gold >= 50:
                self.gold -= 50
                self.upg_dmg += 0.25
                self.shop_msg = "Squad Weapon Damage +25%!"
                self.audio.play("upgrade")
                self._draw_shop()

            elif key == "4" and self.gold >= 35:
                self.gold -= 35
                self.upg_max_hp += 35.0

                self.units_df.loc[friendly_mask, "max_hp"] += 35.0
                self.units_df.loc[friendly_mask, "hp"] = (self.units_df.loc[friendly_mask, "max_hp"])

                self.shop_msg = ("Entire Squad Hulls Reinforced (+35 Max HP & Full Heal)!")
                self.audio.play("upgrade")
                self._draw_shop()

            elif key == "5" and self.gold >= 60:
                ally_count = len(self.units_df[self.units_df["team"] == "ally"])
                if ally_count < 6:
                    self.gold -= 60
                    ally_shp = str(np.random.choice(PLAYABLE_SHAPES))
                    next_id = int(self.units_df["id"].max()) + 1

                    new_ally = self._make_ai_unit(
                        next_id,
                        "ally",ally_shp,
                        44.0,50.0,1.0 + 0.1 * (self.wave - 1))
                    self.units_df = pd.concat(
                    [self.units_df, pd.DataFrame([new_ally])],
                    ignore_index=True)

                    self.shop_msg = f"Recruited Upgraded Ally: {ally_shp}!"
                    self.audio.play("upgrade")

                else:
                    self.shop_msg = "Max squad size (6) reached!"

                self._draw_shop()
            elif key == " ":
                self.shop_msg = ""
                self.state = "PLAYING"
                self.spawn_wave()

        elif self.state == "GAME_OVER" and key == " ":
            self.state = "MENU"
            self._draw_menu()

    def on_key_release(self, event):
        key = (event.key or "").lower()
        self.keys_held.discard(key)

    def on_mouse_click(self, event):
        if (self.state != "PLAYING"
            or event.inaxes != self.ax_arena
            or self.dash_cooldown > 0):
            return

        if event.xdata is None or event.ydata is None:
            return

        p_rows = self.units_df[self.units_df["team"] == "player"]

        if len(p_rows) == 0:
            return

        idx = p_rows.index[0]
        px = self.units_df.at[idx, "x"]
        py = self.units_df.at[idx, "y"]

        ang = math.atan2(event.ydata - py, event.xdata - px)

        self.units_df.at[idx, "vx"] = math.cos(ang) * 14.5
        self.units_df.at[idx, "vy"] = math.sin(ang) * 14.5

        self.dash_cooldown = 1.1
        self.audio.play("dash")

    def step_simulation(self) -> None:
        if self.state != "PLAYING":
            return

        dt = 0.08
        self.dash_cooldown = max(0.0, self.dash_cooldown - dt)

        if self.shake_frames > 0:
            self.shake_frames -= 1

        self.units_df["hit_cd"] = np.maximum(0.0, self.units_df["hit_cd"] - dt)
        self.units_df["shoot_cd"] = np.maximum(0.0, self.units_df["shoot_cd"] - dt)
        p_rows = self.units_df[self.units_df["team"] == "player"]

        if len(p_rows) == 0:
            self.state = "GAME_OVER"
            return

        p_idx = p_rows.index[0]
        ax_in, ay_in = 0.0, 0.0

        if "w" in self.keys_held or "up" in self.keys_held:
            ay_in += 1.0
        if "s" in self.keys_held or "down" in self.keys_held:
            ay_in -= 1.0
        if "a" in self.keys_held or "left" in self.keys_held:
            ax_in -= 1.0
        if "d" in self.keys_held or "right" in self.keys_held:
            ax_in += 1.0

        p_speed = SHAPE_SPECS.loc[self.player_shape, "speed"]

        if ax_in != 0 or ay_in != 0:
            norm = math.hypot(ax_in, ay_in)
            self.units_df.loc[p_idx, "vx"] = self.units_df.loc[p_idx, "vx"] + (ax_in / norm) * p_speed * 0.36
            self.units_df.loc[p_idx, "vy"] = self.units_df.loc[p_idx, "vy"] + (ay_in / norm) * p_speed * 0.36


        ai_df = self.units_df[self.units_df["team"].isin(["enemy", "ally"])]
        if len(ai_df) > 0:
            friendly_coords = self.units_df[
                self.units_df["team"].isin(["player", "ally"])][["x", "y"]].values

            enemy_coords = self.units_df[
                self.units_df["team"] == "enemy"][["x", "y"]].values

            dists = []
            target_angles = []

            for _, row in ai_df.iterrows():
                opponents = (friendly_coords if row["team"] == "enemy" else enemy_coords)

                if len(opponents) == 0:
                    dists.append(50.0)
                    target_angles.append(0.0)
                else:
                    d_vec = opponents - np.array([row["x"], row["y"]])
                    d_arr = np.hypot(d_vec[:, 0], d_vec[:, 1])
                    nearest = int(np.argmin(d_arr))
                    dists.append(float(d_arr[nearest]))

                    target_angles.append(math.atan2(d_vec[nearest, 1],d_vec[nearest, 0]))

            hp_ratios = (ai_df["hp"] / ai_df["max_hp"]).values
            is_ranged = (ai_df["shape"] == "Hexagon").astype(int).values

            X_pred = np.column_stack([hp_ratios,dists,is_ranged])

            tactics = self.ai_model.predict(X_pred)

            for (idx, row), tactic, ang_to_tgt in zip(ai_df.iterrows(), tactics, target_angles):
                spd = SHAPE_SPECS.loc[row["shape"], "speed"] * (1.35 if row["enraged"] else 1.0)

                if tactic == "Charge":
                    steer_ang = ang_to_tgt
                elif tactic == "Retreat":
                    steer_ang = ang_to_tgt + math.pi
                elif tactic == "Kite":
                    steer_ang = ang_to_tgt + math.pi * 0.65
                else:
                    steer_ang = ang_to_tgt + math.pi * 0.42

                self.units_df.at[idx, "vx"] += (math.cos(steer_ang) * spd * 0.14)
                self.units_df.at[idx, "vy"] += (math.sin(steer_ang) * spd * 0.14)


            for idx, row in self.units_df.iterrows():
                spec = SHAPE_SPECS.loc[row["shape"]]
                is_friendly = row["team"] in ("player", "ally")
                enraged = bool(row["enraged"])

                if (
                    row["shape"] == "Octagon"
                    and not enraged
                    and row["hp"] <= row["max_hp"] * 0.5):

                    enraged = True
                    self.units_df.at[idx, "enraged"] = True
                    self.shake_frames = 6
                    self.audio.play("enrage")

                spin_mult = (self.upg_spin if is_friendly else (1.75 if enraged else 1.0))
                spin_rate = spec["spin"] * spin_mult
                vx = row["vx"] * 0.90
                vy = row["vy"] * 0.90
                nx = row["x"] + vx * 0.45
                ny = row["y"] + vy * 0.45
                r = row["radius"]

                if nx < r:
                    nx, vx = r, abs(vx) * 0.85
                elif nx > ARENA_SIZE - r:
                    nx, vx = ARENA_SIZE - r, -abs(vx) * 0.85

                if ny < r:
                    ny, vy = r, abs(vy) * 0.85
                elif ny > ARENA_SIZE - r:
                    ny, vy = ARENA_SIZE - r, -abs(vy) * 0.85

                self.units_df.at[idx, "x"] = nx
                self.units_df.at[idx, "y"] = ny
                self.units_df.at[idx, "vx"] = vx
                self.units_df.at[idx, "vy"] = vy
                self.units_df.at[idx, "x"] = nx
                self.units_df.at[idx, "y"] = ny
                self.units_df.at[idx, "vx"] = vx
                self.units_df.at[idx, "vy"] = vy

                self.units_df.at[idx, "angle"] = (row["angle"] + spin_rate) % (2 * np.pi)

                if row["shape"] == "Hexagon" and row["shoot_cd"] <= 0:
                    self.units_df.at[idx, "shoot_cd"] = (0.45 if row["team"] == "player" else 0.85)
                    ang = self.units_df.at[idx, "angle"]
                    dmg = float(spec["damage"]) * (self.upg_dmg if is_friendly else 1.0)

                    self.projectiles.append({
                "x": nx + math.cos(ang) * (r + 2),
                "y": ny + math.sin(ang) * (r + 2),
                "vx": math.cos(ang) * 4.8,
                "vy": math.sin(ang) * 4.8,
                "side": "friendly" if is_friendly else "enemy",
                "source_shape": "Hexagon",
                "damage": dmg,
                "life": 28,})
                    if is_friendly:
                        self.audio.play("shoot")

                if (row["shape"] == "Octagon"and enraged and row["shoot_cd"] <= 0):
                    self.units_df.at[idx, "shoot_cd"] = 1.05
                    reach = float(spec["reach"])

                    for k in range(3):
                        b_ang = (
                            self.units_df.at[idx, "angle"]
                            + k * (2 * np.pi / 3))

                        self.projectiles.append({
                            "x": nx + math.cos(b_ang) * reach,
                            "y": ny + math.sin(b_ang) * reach,
                            "vx": math.cos(b_ang) * 3.8,
                            "vy": math.sin(b_ang) * 3.8,
                            "side": "enemy",
                            "source_shape": "Octagon",
                            "damage": 16.0,
                            "life": 30,
                        })

                    self.audio.play("shoot")
            coords = self.units_df[["x", "y"]].values
            radii = self.units_df["radius"].values

            dist_matrix = cdist(coords, coords)
            n_units = len(self.units_df)

            for i in range(n_units):
                for j in range(i + 1, n_units):
                    min_d = radii[i] + radii[j]
                    d = dist_matrix[i, j]

                    if 0 < d < min_d:
                        dx = (coords[j, 0] - coords[i, 0]) / d
                        dy = (coords[j, 1] - coords[i, 1]) / d

                        overlap = (min_d - d) * 0.5
                        idx_i = self.units_df.index[i]
                        idx_j = self.units_df.index[j]
                        self.units_df.at[idx_i, "x"] -= dx * overlap
                        self.units_df.at[idx_i, "y"] -= dy * overlap
                        self.units_df.at[idx_j, "x"] += dx * overlap
                        self.units_df.at[idx_j, "y"] += dy * overlap
                        self.units_df.at[idx_i, "vx"] -= dx * 2.5
                        self.units_df.at[idx_i, "vy"] -= dy * 2.5
                        self.units_df.at[idx_j, "vx"] += dx * 2.5
                        self.units_df.at[idx_j, "vy"] += dy * 2.5

            any_hit = False
            for _, att in self.units_df.iterrows():
                if att["shape"] == "Hexagon":
                    continue

                spec = SHAPE_SPECS.loc[att["shape"]]
                is_friendly = att["team"] in ("player", "ally")
                att_side = "friendly" if is_friendly else "enemy"
                hit_points = self._get_weapon_hitpoints(att, spec, is_friendly)
                dmg = float(spec["damage"]) * (self.upg_dmg if is_friendly else 1.0)
                for idx_t, tgt in self.units_df.iterrows():
                    tgt_side = ("friendly" if tgt["team"] in ("player", "ally") else "enemy")

                    if tgt_side == att_side or tgt["hit_cd"] > 0:
                        continue

                    for hx, hy in hit_points:
                        if math.hypot(hx - tgt["x"],hy - tgt["y"]) <= tgt["radius"] + 1.6:
                            self.units_df.at[idx_t, "hp"] -= dmg
                            self.units_df.at[idx_t, "hit_cd"] = 0.32
                            self.shake_frames = 2
                            any_hit = True
                            kb_ang = math.atan2(tgt["y"] - att["y"],tgt["x"] - att["x"])
                            self.units_df.at[idx_t, "vx"] += (math.cos(kb_ang) * 5.2)
                            self.units_df.at[idx_t, "vy"] += (math.sin(kb_ang) * 5.2)
                            self.damage_log.loc[self.damage_log["Shape"] == att["shape"],"Damage Dealt"] += dmg

                            break
            if any_hit:
                self.audio.play("hit")

            for proj in self.projectiles[:]:
                proj["x"] += proj["vx"]
                proj["y"] += proj["vy"]
                proj["life"] -= 1

                if (proj["life"] <= 0
                    or not (0 <= proj["x"] <= ARENA_SIZE and 0 <= proj["y"] <= ARENA_SIZE)):
                    self.projectiles.remove(proj)
                    continue

                for idx_t, tgt in self.units_df.iterrows():
                    tgt_side = (
                        "friendly" if tgt["team"] in ("player", "ally")
                        else "enemy")

                    if tgt_side != proj["side"] and tgt["hp"] > 0:
                        if math.hypot(
                            proj["x"] - tgt["x"],
                            proj["y"] - tgt["y"]) <= tgt["radius"] + 1.5:

                            self.units_df.at[idx_t, "hp"] -= proj["damage"]

                            self.damage_log.loc[
                                self.damage_log["Shape"] == proj["source_shape"],
                                "Damage Dealt"] += proj["damage"]

                            self.audio.play("hit")
                            if proj in self.projectiles:
                                self.projectiles.remove(proj)
                            break

            dead_enemies = self.units_df[(self.units_df["team"] == "enemy") & (self.units_df["hp"] <= 0)]
            if len(dead_enemies) > 0:
                boss_kills = int((dead_enemies["shape"] == "Octagon").sum())
                normal_kills = len(dead_enemies) - boss_kills

                self.score += normal_kills * 100 + boss_kills * 600
                self.gold += normal_kills * 15 + boss_kills * 85
                self.units_df = self.units_df[self.units_df["hp"] > 0].reset_index(drop=True)

            if len(self.units_df[self.units_df["team"] == "player"]) == 0:
                self.state = "GAME_OVER"

            elif len(self.units_df[self.units_df["team"] == "enemy"]) == 0:
                self.gold += 30 + self.wave * 10
                self.wave += 1
                self.state = "SHOP"
                self.audio.play("victory")
                self._draw_shop()