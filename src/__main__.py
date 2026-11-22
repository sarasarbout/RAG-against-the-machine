
from src.cli.commandli import main


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt as e:
        print(f"Keyboard Interrupt by the user{e}")
        exit(1)
