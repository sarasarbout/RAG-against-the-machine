
from src.cli.commandli import main


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, FileNotFoundError) as e:
        print(f"Error in Interruption or file not found: {e}")
        exit(1)
