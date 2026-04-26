import sys
import subprocess
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_script(script_name, *args):
    path = os.path.join(BASE_DIR, 'src', script_name)
    cmd = [sys.executable, path] + list(args)
    subprocess.run(cmd)

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <command> [args]")
        print("Commands:")
        print("  1. augment       - Crop faces and generate augmented dataset")
        print("  2. train         - Train the Siamese Face Recognition network")
        print("  3. embed         - Build the gallery of known student faces")
        print("  4. generate_test - Create synthetic group photos for testing")
        print("  5. recognize     - Run recognition on an image. Usage: python main.py recognize <image_path>")
        sys.exit(1)

    command = sys.argv[1]

    if command == "augment":
        run_script('augment.py')
    elif command == "train":
        run_script('train.py')
    elif command == "embed":
        run_script('embed.py')
    elif command == "generate_test":
        run_script('synthetic_gen.py')
    elif command == "recognize":
        if len(sys.argv) < 3:
            print("Please provide an image path: python main.py recognize <image_path>")
        else:
            run_script('recognize.py', sys.argv[2])
    else:
        print(f"Unknown command: {command}")

if __name__ == "__main__":
    main()
