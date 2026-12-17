import io
from pathlib import Path
from mcp.server.mcpserver import MCPServer
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload, MediaIoBaseDownload

BASE_DIR = Path(__file__).resolve().parent
KEYS_PATH = BASE_DIR / "gcp-oauth.keys.json"
TOKEN_PATH = BASE_DIR / "gdrive_token.json"

SCOPES = ["https://www.googleapis.com/auth/drive"]

mcp = MCPServer("GoogleDriveMCP")


def get_drive_service():
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(KEYS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json())

    return build("drive", "v3", credentials=creds)


@mcp.tool()
def gdrive_list_files(query: str = "") -> str:
    """List or search files in Google Drive. Pass empty string to list recent files."""
    service = get_drive_service()
    q = "trashed = false"
    if query.strip():
        safe_q = query.replace("'", "\\'")
        q += f" and name contains '{safe_q}'"

    results = service.files().list(
        q=q,
        pageSize=20,
        fields="files(id, name, mimeType, modifiedTime)"
    ).execute()

    files = results.get("files", [])
    if not files:
        return "No files found in Google Drive."

    lines = []
    for f in files:
        lines.append(f"- Name: {f['name']} | ID: {f['id']} | Type: {f['mimeType']}")
    return "\n".join(lines)


@mcp.tool()
def gdrive_read_file(file_name_or_id: str) -> str:
    """Read the text content of a file from Google Drive using its name or file ID."""
    service = get_drive_service()
    file_id = file_name_or_id.strip()

    search = service.files().list(
        q=f"name = '{file_id.replace(chr(39), '')}' and trashed = false",
        fields="files(id, name, mimeType)"
    ).execute().get("files", [])

    if search:
        file_id = search[0]["id"]
        mime_type = search[0]["mimeType"]
    else:
        meta = service.files().get(fileId=file_id, fields="id, name, mimeType").execute()
        mime_type = meta.get("mimeType", "")

    if mime_type == "application/vnd.google-apps.document":
        content = service.files().export(fileId=file_id, mimeType="text/plain").execute()
        return content.decode("utf-8", errors="ignore")

    request = service.files().get_media(fileId=file_id)
    fh = io.BytesIO()
    downloader = MediaIoBaseDownload(fh, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return fh.getvalue().decode("utf-8", errors="ignore")


@mcp.tool()
def gdrive_create_file(file_name: str, content: str) -> str:
    """Create a new text/markdown file in Google Drive with the given content."""
    service = get_drive_service()
    file_metadata = {"name": file_name}
    media = MediaIoBaseUpload(
        io.BytesIO(content.encode("utf-8")),
        mimetype="text/plain",
        resumable=True
    )
    created = service.files().create(
        body=file_metadata,
        media_body=media,
        fields="id, name, webViewLink"
    ).execute()
    return f"Created file '{created['name']}' (ID: {created['id']}) in Google Drive."


@mcp.tool()
def gdrive_edit_file(file_name_or_id: str, new_content: str, append: bool = False) -> str:
    """Edit/update an existing file in Google Drive. Set append=True to add to existing content, or False to overwrite."""
    service = get_drive_service()
    target = file_name_or_id.strip()

    search = service.files().list(
        q=f"name = '{target.replace(chr(39), '')}' and trashed = false",
        fields="files(id, name)"
    ).execute().get("files", [])

    if not search:
        return f"File '{target}' not found in Google Drive."

    file_id = search[0]["id"]
    file_name = search[0]["name"]

    final_content = new_content
    if append:
        existing = gdrive_read_file(file_id)
        final_content = existing + "\n" + new_content

    media = MediaIoBaseUpload(
        io.BytesIO(final_content.encode("utf-8")),
        mimetype="text/plain",
        resumable=True
    )
    service.files().update(fileId=file_id, media_body=media).execute()
    return f"Successfully updated file '{file_name}' in Google Drive."


if __name__ == "__main__":
    mcp.run()
