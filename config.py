"""Налаштування експерименту."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 42
REPEATS = 3                   # кількість різних запусків для перевірки стабільності
VAL_SIZE = 0.1                # частка навчальних даних, що йде у validation

SCENARIOS = {"A": 12000, "B": 1000}      # розмір train (None = усі 54 000)
ARCH = {"Мала": (32,), "Середня": (256, 128), "Велика": (512, 512, 256)}   # приховані шари
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # сила L2-регуляризації

LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 40
PATIENCE = 4                  # рання зупинка
MONITOR_SIZE = 3000           # підвибірка train для кривих навчання

LOGREG_CS = [0.01, 0.1, 1.0]  # менше C = сильніша регуляризація
LOGREG_MAX_ITER = 100

CLASS_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
N_PIXELS = 28 * 28
N_CLASSES = 10
