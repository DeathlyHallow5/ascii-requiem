"""Выбор и запуск анимаций ASCII Requiem."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ANIMATIONS = (
    ("Requiem — короткий ASCII-фильм", "requiem.py", ()),
    ("Свеча и огонь", "ember_candle.py", ()),
    ("Багровый глаз", "crimson_eye.py", ()),
    ("Неоновая галактика", "neon_galaxy.py", ()),
    ("Монтаж из кода", "code_montage.py", ()),
    ("ASCII-паук — в окне", "arachnid.py", ("--window",)),
)


def main():
    animations = ANIMATIONS
    if sys.platform == "win32":
        animations += (("ASCII-паук — оверлей рабочего стола", "arachnid.py", ()),)
    animations += (
        ("Лунный лотос", "moonlotus.py", ()),
        ("Разлом колец", "ascii_studies.py", ("rings",)),
        ("Мотылёк-фонарь", "ascii_studies.py", ("moth",)),
        ("Северная спираль", "ascii_studies.py", ("helix",)),
    )
    choices = {str(number): animation for number, animation in enumerate(animations, 1)}

    try:
        while True:
            print("\nASCII Requiem")
            for number, (title, _, _) in choices.items():
                print(f"  {number}. {title}")
            print("  0. Выход")

            while True:
                choice = input("Выбери анимацию: ").strip()
                if choice == "0":
                    return
                if choice in choices:
                    break
                print("Введи номер из списка.")

            title, script, arguments = choices[choice]
            print(f"Запускаю «{title}»...", flush=True)
            result = subprocess.run([sys.executable, str(ROOT / script), *arguments], cwd=ROOT)
            if result.returncode:
                print(f"Анимация завершилась с кодом {result.returncode}.")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
