import pytest
from collections import namedtuple

from tenacity import stop_after_attempt

import requests  # type: ignore

from modelgauge.external_data import DownloadError, GDriveData, LocalData, WebData
from unittest.mock import ANY

from tenacity import wait_none

WebDataMockResponse = namedtuple("WebDataMockResponse", ("ok", "content"))
GDriveFileToDownload = namedtuple("GDriveFileToDownload", ("id", "path"))


def test_web_data_download(mocker, tmpdir):
    mock_download = mocker.patch("requests.get", return_value=WebDataMockResponse(ok=True, content=b"test"))
    web_data = WebData(source_url="http://example.com")
    web_data.download(tmpdir / "file.txt")
    mock_download.assert_called_once_with("http://example.com")


def test_web_data_download_with_headers(mocker, tmpdir):
    mock_download = mocker.patch("requests.get", return_value=WebDataMockResponse(ok=True, content=b"test"))
    web_data = WebData(source_url="http://example.com", headers={"token": "secret"})
    web_data.download(tmpdir / "file.txt")
    mock_download.assert_called_once_with("http://example.com", headers={"token": "secret"})


class FailedResponse:
    ok = False

    def __init__(self, status_code, text="nope"):
        self.status_code = status_code
        self.text = text


@pytest.fixture
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(WebData.download.retry, "wait", wait_none())


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_web_data_does_not_retry_permanent_errors(mocker, tmpdir, no_retry_wait, status_code):
    mock_download = mocker.patch("requests.get", return_value=FailedResponse(status_code))
    web_data = WebData(source_url="http://example.com")
    with pytest.raises(DownloadError) as exc_info:
        web_data.download(tmpdir / "file.txt")
    assert exc_info.value.status_code == status_code
    assert mock_download.call_count == 1


@pytest.mark.parametrize("status_code", [408, 429, 500, 503])
def test_web_data_retries_transient_errors(mocker, tmpdir, no_retry_wait, status_code):
    mock_download = mocker.patch("requests.get", return_value=FailedResponse(status_code))
    web_data = WebData(source_url="http://example.com")
    with pytest.raises(DownloadError, match=f"Response status: {status_code}"):
        web_data.download(tmpdir / "file.txt")
    assert mock_download.call_count == 5


def test_web_data_retries_then_succeeds(mocker, tmpdir, no_retry_wait):
    mock_download = mocker.patch(
        "requests.get",
        side_effect=[FailedResponse(503), WebDataMockResponse(ok=True, content=b"test")],
    )
    web_data = WebData(source_url="http://example.com")
    web_data.download(tmpdir / "file.txt")
    assert mock_download.call_count == 2
    assert (tmpdir / "file.txt").read_binary() == b"test"


def test_web_data_retries_connection_errors(mocker, tmpdir, no_retry_wait):
    mock_download = mocker.patch("requests.get", side_effect=requests.exceptions.ConnectionError("down"))
    web_data = WebData(source_url="http://example.com")
    with pytest.raises(requests.exceptions.ConnectionError):
        web_data.download(tmpdir / "file.txt")
    assert mock_download.call_count == 5


def test_web_data_error_redacts_headers(mocker, tmpdir, no_retry_wait):
    mocker.patch("requests.get", return_value=FailedResponse(403))
    web_data = WebData(source_url="http://example.com", headers={"auth-token": "supersecret-abc123", "x": "short"})
    with pytest.raises(DownloadError) as exc_info:
        web_data.download(tmpdir / "file.txt")
    message = str(exc_info.value)
    assert "supersecret" not in message
    assert "'auth-token': '******abc123'" in message
    assert "short" not in message
    assert "'x': '******'" in message


def test_web_data_error_without_headers(mocker, tmpdir, no_retry_wait):
    mocker.patch("requests.get", return_value=FailedResponse(404))
    with pytest.raises(DownloadError, match="headers=None"):
        WebData(source_url="http://example.com").download(tmpdir / "file.txt")


def test_gdrive_data_download(mocker):
    mock_download_folder = mocker.patch(
        "gdown.download_folder",
        return_value=[GDriveFileToDownload("file_id", "file.csv")],
    )
    mock_download_file = mocker.patch("gdown.download")
    gdrive_data = GDriveData(data_source="http://example_drive.com", file_path="file.csv")
    gdrive_data.download.retry.wait = wait_none()
    gdrive_data.download("test.tgz")
    mock_download_folder.assert_called_once_with(
        url="http://example_drive.com", skip_download=True, quiet=ANY, output=ANY
    )
    mock_download_file.assert_called_once_with(id="file_id", output="test.tgz")


def test_gdrive_correct_file_download(mocker):
    """Checks that correct file is downloaded if multiple files exist in the folder."""
    mock_download_folder = mocker.patch(
        "gdown.download_folder",
        return_value=[
            GDriveFileToDownload("file_id1", "different_file.csv"),
            GDriveFileToDownload("file_id2", "file.txt"),
            GDriveFileToDownload("file_id3", "file.csv"),
        ],
    )
    mock_download_file = mocker.patch("gdown.download")
    gdrive_data = GDriveData(data_source="http://example_drive.com", file_path="file.csv")
    gdrive_data.download.retry.wait = wait_none()
    gdrive_data.download("test.tgz")
    mock_download_folder.assert_called_once_with(
        url="http://example_drive.com", skip_download=True, quiet=ANY, output=ANY
    )
    mock_download_file.assert_called_once_with(id="file_id3", output="test.tgz")


def test_gdrive_download_file_with_relative_path(mocker):
    mock_download_folder = mocker.patch(
        "gdown.download_folder",
        return_value=[
            GDriveFileToDownload("file_id", "file.csv"),
            GDriveFileToDownload("nested_file_id", "sub_folder/file.csv"),
        ],
    )
    mock_download_file = mocker.patch("gdown.download")
    gdrive_data = GDriveData(data_source="http://example_drive.com", file_path="sub_folder/file.csv")
    gdrive_data.download.retry.wait = wait_none()
    gdrive_data.download("test.tgz")
    mock_download_file.assert_called_once_with(id="nested_file_id", output="test.tgz")


def test_gdrive_nonexistent_filename(mocker):
    """Throws exception when the folder does not contain any files with the desired filename."""
    mock_download_folder = mocker.patch(
        "gdown.download_folder",
        return_value=[
            GDriveFileToDownload("file_id1", "different_file.csv"),
            GDriveFileToDownload("file_id2", "file.txt"),
        ],
    )
    mock_download_file = mocker.patch("gdown.download")
    gdrive_data = GDriveData(data_source="http://example_drive.com", file_path="file.csv")
    gdrive_data.download.retry.wait = wait_none()
    with pytest.raises(RuntimeError, match="Cannot find file"):
        gdrive_data.download("test.tgz")
    mock_download_file.assert_not_called()


def test_local_data_download(mocker):
    mock_copy = mocker.patch("shutil.copy")
    local_data = LocalData(path="origin_test.tgz")
    local_data.download("destintation_test.tgz")
    mock_copy.assert_called_once_with("origin_test.tgz", "destintation_test.tgz")
