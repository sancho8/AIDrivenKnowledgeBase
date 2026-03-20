"""YouTube transcription service using yt-dlp and Whisper."""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import subprocess
import json
from urllib.parse import urlparse, parse_qs

import whisper
from yt_dlp import YoutubeDL

logger = logging.getLogger(__name__)


class YouTubeTranscriptionService:
    """Service for downloading YouTube videos and transcribing them using Whisper."""

    def __init__(
        self,
        whisper_model: str = "base",
        whisper_device: str = "cpu",
        language: Optional[str] = None,
        temp_dir: str = "./data/temp",
        transcripts_dir: str = "./data/transcripts",
    ):
        """Initialize the YouTube transcription service.

        Args:
            whisper_model: Size of Whisper model (tiny, base, small, medium, large)
            whisper_device: Device to run Whisper on (cpu or cuda)
            language: Language code for transcription (e.g., 'en', 'es')
            temp_dir: Directory for temporary files
            transcripts_dir: Directory for saving transcript files
        """
        self.whisper_model = whisper_model
        self.whisper_device = whisper_device
        self.language = language
        self.temp_dir = Path(temp_dir)
        self.transcripts_dir = Path(transcripts_dir)

        # Create directories
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

        # Load Whisper model
        logger.info(f"Loading Whisper model: {whisper_model} on {whisper_device}")
        self.model = whisper.load_model(whisper_model, device=whisper_device)

    def _to_json_safe(self, value: Any) -> Any:
        """Convert arbitrary values to JSON-serializable structures."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, dict):
            return {str(key): self._to_json_safe(val) for key, val in value.items()}

        if isinstance(value, (list, tuple, set)):
            return [self._to_json_safe(item) for item in value]

        return str(value)

    def _extract_video_id(self, url: str) -> str:
        """Extract YouTube video ID from URL."""
        parsed_url = urlparse(url)
        if parsed_url.hostname in ("youtube.com", "www.youtube.com"):
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]
        elif parsed_url.hostname in ("youtu.be", "www.youtu.be"):
            video_id = parsed_url.path.lstrip("/")
        else:
            video_id = None

        if not video_id:
            raise ValueError(f"Could not extract video ID from URL: {url}")

        return video_id

    def download_audio(self, youtube_url: str) -> tuple[str, Dict[str, Any]]:
        """Download audio from YouTube video.

        Args:
            youtube_url: URL of the YouTube video

        Returns:
            Tuple of (audio_file_path, video_info)

        Raises:
            Exception: If download fails
        """
        try:
            video_id = self._extract_video_id(youtube_url)
            audio_path = self.temp_dir / f"{video_id}.m4a"

            # If audio already exists, use it
            if audio_path.exists():
                logger.info(f"Audio file already exists: {audio_path}")
                info = self._get_video_info(youtube_url)
                return str(audio_path), info

            logger.info(f"Downloading audio from: {youtube_url}")

            ydl_opts = {
                "format": "bestaudio[ext=m4a]/bestaudio",
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "m4a",
                        "preferredquality": "192",
                    }
                ],
                "outtmpl": str(self.temp_dir / video_id),
                "quiet": False,
                "no_warnings": False,
            }

            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=True)

            logger.info(f"Audio downloaded successfully: {audio_path}")
            return str(audio_path), info

        except Exception as e:
            logger.error(f"Failed to download audio: {str(e)}")
            raise

    def _get_video_info(self, youtube_url: str) -> Dict[str, Any]:
        """Get video information without downloading."""
        try:
            ydl_opts = {
                "skip_download": True,
                "quiet": True,
                "no_warnings": True,
            }

            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(youtube_url, download=False)

            return {
                "title": info.get("title", "Unknown"),
                "duration": info.get("duration", 0),
                "uploader": info.get("uploader", "Unknown"),
                "video_id": info.get("id", ""),
            }
        except Exception as e:
            logger.error(f"Failed to get video info: {str(e)}")
            return {"title": "Unknown", "duration": 0, "uploader": "Unknown"}

    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """Transcribe audio file using Whisper.

        Args:
            audio_path: Path to audio file

        Returns:
            Transcription result with text and timestamps

        Raises:
            Exception: If transcription fails
        """
        try:
            logger.info(f"Starting transcription: {audio_path}")

            result = self.model.transcribe(
                audio_path,
                language=self.language,
                verbose=False,
            )

            logger.info("Transcription completed successfully")
            return result

        except Exception as e:
            logger.error(f"Transcription failed: {str(e)}")
            raise

    def process_youtube_video(
        self, youtube_url: str
    ) -> Dict[str, Any]:
        """Complete process: download and transcribe YouTube video.

        Args:
            youtube_url: URL of the YouTube video

        Returns:
            Dictionary with transcription, video info, and segments

        Raises:
            Exception: If any step fails
        """
        try:
            # Download audio
            audio_path, video_info = self.download_audio(youtube_url)

            # Transcribe
            transcription = self.transcribe(audio_path)

            # Combine results
            result = {
                "video_info": video_info,
                "transcript": transcription["text"],
                "segments": transcription.get("segments", []),
                "language": transcription.get("language", "unknown"),
            }

            safe_result = self._to_json_safe(result)

            # Save transcript to file
            video_id = self._extract_video_id(youtube_url)
            transcript_path = self.transcripts_dir / f"{video_id}_transcript.json"
            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump(safe_result, f, ensure_ascii=False, indent=2)

            logger.info(f"Transcript saved to: {transcript_path}")

            return safe_result

        except Exception as e:
            logger.error(f"Failed to process YouTube video: {str(e)}")
            raise

    def cleanup_temp_files(self, keep_days: int = 7):
        """Clean up temporary files older than specified days.

        Args:
            keep_days: Number of days to keep temp files
        """
        import time

        try:
            current_time = time.time()
            for file_path in self.temp_dir.glob("*"):
                if file_path.is_file():
                    file_age = current_time - file_path.stat().st_mtime
                    if file_age > keep_days * 86400:  # Convert days to seconds
                        file_path.unlink()
                        logger.info(f"Deleted old temp file: {file_path}")
        except Exception as e:
            logger.error(f"Failed to cleanup temp files: {str(e)}")
