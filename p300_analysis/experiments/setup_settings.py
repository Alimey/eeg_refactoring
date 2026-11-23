"""Create local experiment settings from the checked-in examples."""

from pathlib import Path


def main():
    experiments = Path(__file__).resolve().parent
    for example in sorted(experiments.glob("*/settings.example.py")):
        settings = example.with_name("settings.py")
        contents = example.read_bytes()
        try:
            with settings.open("xb") as output:
                output.write(contents)
        except FileExistsError:
            continue
        print(f"Created {settings.relative_to(experiments)}")


if __name__ == "__main__":
    main()
