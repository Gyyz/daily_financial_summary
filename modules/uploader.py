"""
YouTube Uploader
================
Uploads generated videos to YouTube using the YouTube Data API v3.
Handles OAuth2 authentication and resumable uploads.
"""

import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Maximum number of retries for upload
MAX_RETRIES = 3
RETRIABLE_STATUS_CODES = [500, 502, 503, 504]


class YouTubeUploader:
    """Uploads videos to YouTube via the Data API v3."""

    SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", False)
        self.client_secrets_path = config.get("client_secrets_path", "client_secrets.json")
        self.credentials_path = config.get("credentials_path", "credentials.pickle")
        self.category_id = config.get("category_id", "22")
        self.privacy_status = config.get("privacy_status", "private")
        self.tags = config.get("tags", [])
        self.playlist_id = config.get("playlist_id", "")
        self._service = None

    def _get_authenticated_service(self):
        """Get an authenticated YouTube API service object."""
        if self._service:
            return self._service

        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        credentials = None

        # Load cached credentials
        if os.path.exists(self.credentials_path):
            with open(self.credentials_path, "rb") as f:
                credentials = pickle.load(f)

        # Refresh or create new credentials
        if not credentials or not credentials.valid:
            if credentials and credentials.expired and credentials.refresh_token:
                credentials.refresh(Request())
            else:
                if not os.path.exists(self.client_secrets_path):
                    raise FileNotFoundError(
                        f"client_secrets.json not found at {self.client_secrets_path}. "
                        "Download it from Google Cloud Console > APIs & Services > Credentials."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.client_secrets_path, self.SCOPES
                )
                credentials = flow.run_local_server(port=0)

            # Save credentials for next run
            with open(self.credentials_path, "wb") as f:
                pickle.dump(credentials, f)

        self._service = build("youtube", "v3", credentials=credentials)
        return self._service

    def upload(self, video_path: str, title: str, description: str,
               tags: Optional[list] = None) -> Optional[str]:
        """
        Upload a video to YouTube.

        Args:
            video_path: Path to the video file
            title: Video title
            description: Video description
            tags: Additional tags (merged with default tags)

        Returns:
            YouTube video ID if successful, None otherwise.
        """
        if not self.enabled:
            logger.info("YouTube upload is disabled in config. Skipping upload.")
            return None

        if not Path(video_path).exists():
            logger.error(f"Video file not found: {video_path}")
            return None

        try:
            from googleapiclient.http import MediaFileUpload

            service = self._get_authenticated_service()

            all_tags = list(set(self.tags + (tags or [])))

            body = {
                "snippet": {
                    "title": title,
                    "description": description,
                    "tags": all_tags,
                    "categoryId": self.category_id,
                },
                "status": {
                    "privacyStatus": self.privacy_status,
                    "selfDeclaredMadeForKids": False,
                },
            }

            media = MediaFileUpload(
                video_path,
                mimetype="video/mp4",
                resumable=True,
                chunksize=1024 * 1024 * 10,  # 10MB chunks
            )

            request = service.videos().insert(
                part=",".join(body.keys()),
                body=body,
                media_body=media,
            )

            logger.info(f"Uploading video: {title}")
            response = self._resumable_upload(request)

            if response:
                video_id = response["id"]
                logger.info(
                    f"Upload successful! Video ID: {video_id} "
                    f"URL: https://www.youtube.com/watch?v={video_id}"
                )

                # Add to playlist if configured
                if self.playlist_id:
                    self._add_to_playlist(service, video_id)

                return video_id

        except FileNotFoundError as e:
            logger.error(str(e))
        except Exception as e:
            logger.error(f"Upload failed: {e}")

        return None

    def _resumable_upload(self, request) -> Optional[dict]:
        """Execute a resumable upload with retry logic."""
        response = None
        retry = 0

        while response is None:
            try:
                status, response = request.next_chunk()
                if status:
                    progress = int(status.progress() * 100)
                    logger.info(f"Upload progress: {progress}%")
            except Exception as e:
                error_str = str(e)
                if retry < MAX_RETRIES:
                    retry += 1
                    wait_time = 2 ** retry
                    logger.warning(
                        f"Upload error (attempt {retry}/{MAX_RETRIES}): {error_str}. "
                        f"Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Upload failed after {MAX_RETRIES} retries: {error_str}")
                    return None

        return response

    def _add_to_playlist(self, service, video_id: str):
        """Add uploaded video to a playlist."""
        try:
            service.playlistItems().insert(
                part="snippet",
                body={
                    "snippet": {
                        "playlistId": self.playlist_id,
                        "resourceId": {
                            "kind": "youtube#video",
                            "videoId": video_id,
                        },
                    }
                },
            ).execute()
            logger.info(f"Added video to playlist: {self.playlist_id}")
        except Exception as e:
            logger.warning(f"Failed to add to playlist: {e}")
