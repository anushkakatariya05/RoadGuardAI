from __future__ import annotations 
  
import argparse 
import shutil 
from pathlib import Path 
  
import yaml 
  
from config import MODELS_DIR 
  
  
def parse_args() -> argparse.Namespace: 
    parser = argparse.ArgumentParser( 
        description="Train a local YOLO road-damage detector from a prepared dataset." 
    ) 
    parser.add_argument("--data", required=True, type=Path, help="YOLO dataset YAML file.") 
    parser.add_argument( 
        "--model", 
        required=True, 
        type=Path, 
        help="Local model weights or Ultralytics architecture YAML. No weights are downloaded automatically.", 
    ) 
    parser.add_argument("--epochs", type=int, default=50) 
    parser.add_argument("--imgsz", type=int, default=640) 
    parser.add_argument("--batch", type=int, default=4) 
    parser.add_argument("--device", default="cpu", help="Use cpu by default; CUDA device is optional.") 
    return parser.parse_args() 
  
  
def validate_inputs(data_yaml: Path, model_path: Path, epochs: int, image_size: int, batch_size: int) -> None: 
    if not data_yaml.is_file(): 
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}") 
    if not model_path.exists(): 
        raise FileNotFoundError( 
            f"Model weights/config not found: {model_path}. Supply a local weights file or installed model YAML." 
        ) 
    if epochs < 1 or image_size < 32 or batch_size < 1: 
        raise ValueError("epochs and batch must be positive; imgsz must be at least 32.") 
  
    with data_yaml.open("r", encoding="utf-8") as file: 
        dataset = yaml.safe_load(file) 
    if not isinstance(dataset, dict) or not {"train", "val", "names"}.issubset(dataset): 
        raise ValueError("Dataset YAML must define train, val, and names.") 
    names = dataset["names"] 
    if not isinstance(names, (list, dict)) or not names: 
        raise ValueError("Dataset YAML names must be a non-empty list or mapping.") 
  
  
def train(data_yaml: Path, model_path: Path, epochs: int, image_size: int, batch_size: int, device: str) -> Path: 
    try: 
        from ultralytics import YOLO 
    except ImportError as error: 
        raise RuntimeError("Ultralytics is required. Install project dependencies first.") from error 
  
    validate_inputs(data_yaml, model_path, epochs, image_size, batch_size) 
    model = YOLO(str(model_path)) 
    model.train( 
        data=str(data_yaml.resolve()), 
        epochs=epochs, 
        imgsz=image_size, 
        batch=batch_size, 
        device=device, 
        project=str(MODELS_DIR / "runs"), 
        name="road_damage", 
        exist_ok=False, 
    ) 
  
    best_weights = Path(model.trainer.best) 
    if not best_weights.is_file(): 
        raise FileNotFoundError(f"Training completed without a best weights file: {best_weights}") 
    output_path = MODELS_DIR / "best.pt" 
    output_path.parent.mkdir(parents=True, exist_ok=True) 
    shutil.copy2(best_weights, output_path) 
    return output_path 
  
  
def main() -> None: 
    args = parse_args() 
    output_path = train( 
        args.data, 
        args.model, 
        args.epochs, 
        args.imgsz, 
        args.batch, 
        args.device, 
    ) 
    print(f"Training complete. RoadGuard AI model saved to: {output_path}") 
  
if __name__ == "__main__": 
    main()

