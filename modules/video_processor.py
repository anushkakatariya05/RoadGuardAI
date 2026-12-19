from __future__ import annotations 
  
from pathlib import Path 
from typing import Any 
  
import cv2 
import numpy as np 
  
from config import ALLOWED_VIDEO_EXTENSIONS 
  
  
def validate_video_file(file_path: str | Path) -> bool: 
    path = Path(file_path) 
    if not path.exists() or not path.is_file(): 
        return False 
    return path.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS 
  
  
def sample_frames(
    video_path: str | Path,
    frame_interval: int = 10,
    max_frames: int = 20,
    max_width: int = 960,
) -> tuple[list[np.ndarray], int]:
    video_file = Path(video_path) 
    cap = cv2.VideoCapture(str(video_file)) 
    if not cap.isOpened(): 
        raise ValueError(f"Unable to open video: {video_file}") 
  
    frames: list[np.ndarray] = [] 
    frame_index = 0 
    total_read = 0 
  
    while True: 
        success, frame = cap.read() 
        if not success: 
            break 
        total_read += 1 
        if frame_index % frame_interval == 0: 
            if max_width and frame.shape[1] > max_width: 
                scale = max_width / float(frame.shape[1]) 
                target_dim = (int(frame.shape[1] * scale), int(frame.shape[0] * scale)) 
                frame = cv2.resize(frame, target_dim) 
            frames.append(frame.copy()) 
            if len(frames) >= max_frames: 
                break 
        frame_index += 1 
  
    cap.release() 
    return frames, total_read 
  
  
def sample_frames_with_times( 
    video_path: str | Path, 
    sample_interval_seconds: float = 2.0, 
    max_frames: int = 300, 
    max_width: int = 640, 
) -> tuple[list[np.ndarray], list[float], float]: 
    if sample_interval_seconds <= 0: 
        raise ValueError("Frame sampling interval must be greater than zero.") 
    if max_frames < 1: 
        raise ValueError("Maximum sampled frame count must be at least one.") 
  
    video_file = Path(video_path) 
    cap = cv2.VideoCapture(str(video_file)) 
    if not cap.isOpened(): 
        raise ValueError(f"Unable to open video: {video_file}") 
  
    fps = cap.get(cv2.CAP_PROP_FPS) 
    if not np.isfinite(fps) or fps <= 0: 
        cap.release() 
        raise ValueError("Video does not contain a valid frame rate.") 
  
    frames: list[np.ndarray] = [] 
    frame_times: list[float] = [] 
    frame_index = 0 
    next_sample_time = 0.0 
    duration_seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps 
  
    try: 
        while len(frames) < max_frames: 
            success, frame = cap.read() 
            if not success: 
                break 
            timestamp = frame_index / fps 
            if timestamp + (0.5 / fps) >= next_sample_time: 
                if max_width and frame.shape[1] > max_width: 
                    scale = max_width / float(frame.shape[1]) 
                    frame = cv2.resize( 
                        frame, 
                        (int(frame.shape[1] * scale), int(frame.shape[0] * scale)), 
                    ) 

                frames.append(frame.copy()) 
                frame_times.append(timestamp) 
                next_sample_time += sample_interval_seconds 
            frame_index += 1 
    finally: 
        cap.release() 
  
    return frames, frame_times, duration_seconds 
  
  
def build_processed_video(input_path: str | Path, output_path: str | Path, processed_frames: list[np.ndarray], fps: float 
= 10.0) -> str: 
    if not processed_frames: 
        raise ValueError("No processed frames available to write.") 
  
    input_file = Path(input_path) 
    output_file = Path(output_path) 
    output_file.parent.mkdir(parents=True, exist_ok=True) 
  
    height, width = processed_frames[0].shape[:2] 
    codec = cv2.VideoWriter_fourcc(*"mp4v") if output_file.suffix.lower() == ".mp4" else cv2.VideoWriter_fourcc(*"MJPG") 
    writer = cv2.VideoWriter(str(output_file), codec, fps, (width, height), True) 
    if not writer.isOpened(): 
        raise IOError(f"Could not create output video: {output_file}") 
  
    for frame in processed_frames: 
        writer.write(frame) 
    writer.release() 
    return str(output_file) 
  
  
def unique_hazard_summary(detections: list[dict[str, Any]]) -> dict[str, int]: 
    counts: dict[str, int] = {} 
    for item in detections: 
        label = str(item.get("class_name") or "unknown").lower() 
        counts[label] = counts.get(label, 0) + 1 
    return counts 
