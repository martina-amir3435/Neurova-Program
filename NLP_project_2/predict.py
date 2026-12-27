import sys
from pathlib import Path

from src.config import Config
from src.inference.predict import predict

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python predict.py "your comment"')
    checkpoint = Path(Config().output_dir) / "models" / "toxic_lstm.pt"
    if not checkpoint.exists():
        checkpoint = checkpoint.with_suffix(checkpoint.suffix + ".gz")
    print(predict(sys.argv[1:], str(checkpoint)).to_string(index=False))
