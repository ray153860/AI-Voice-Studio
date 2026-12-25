import asyncio
import io
import struct
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from voice_studio import app as app_module
from voice_studio.engines import EngineResult, TrainingResult


class ApiClient:
    def __init__(self, application):
        self.application = application

    def request(self, method, url, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=self.application)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(send())

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


def test_home_exposes_diffsinger_submission_controls():
    response = ApiClient(app_module.app).get("/")

    assert response.status_code == 200
    assert 'id="singingDs"' in response.text
    assert 'id="singingExperiment"' in response.text
    assert 'id="singingLyrics"' in response.text
    assert "对齐歌词与 MIDI" in response.text
    assert "提交 DiffSinger 任务" in response.text
    assert 'id="datasetFiles"' in response.text
    assert 'id="trainingDataset"' in response.text
    assert "提交 RVC 训练任务" in response.text
    assert 'id="coverSong"' in response.text
    assert 'id="coverModel"' in response.text
    assert 'id="coverChunk"' in response.text
    assert 'id="coverOverlap"' in response.text
    assert "运行翻唱预设工作流" in response.text
    assert 'id="jobControlId"' in response.text
    assert "重新执行任务" in response.text
    assert 'id="audioProject"' in response.text
    assert 'id="ttsProject"' in response.text
    assert 'id="rvcProject"' in response.text
    assert 'id="coverProject"' in response.text
    assert 'id="separationProject"' in response.text
    assert 'id="singingProject"' in response.text
    assert 'id="trainingProject"' in response.text
    assert 'id="mixProject"' in response.text
    assert 'id="mixVoiceAsset"' in response.text
    assert 'id="mixBackingAsset"' in response.text
    assert 'onchange="loadMixAssets();loadStemJobs()"' in response.text
    assert 'id="stemJob"' in response.text
    assert 'id="stemVoice"' in response.text
    assert 'id="stemBacking"' in response.text
    assert 'id="jobsProject"' in response.text
    assert '<select id="rvcModel"' in response.text
    assert '<select id="rvcIndex"' in response.text
    assert '<select id="coverModel"' in response.text
    assert '<select id="coverIndex"' in response.text
    assert '<select id="trainingDataset"' in response.text
    assert 'id="outputProject"' in response.text
    assert "查看项目输出" in response.text
    assert "生成 DS 草稿" in response.text
    assert "校验 DS 文件" in response.text
    assert "validateSingingDs()" in response.text
    assert 'id="assetProject"' in response.text
    assert "导入项目音频" in response.text
    assert "loadAudioAssets()" in response.text
    assert 'id="audioAsset"' in response.text
    assert "loadAudioAssetOptions()" in response.text
    assert 'id="rvcAsset"' in response.text
    assert "loadRvcAssetOptions()" in response.text
    assert 'id="separationAsset"' in response.text
    assert "loadSeparationAssetOptions()" in response.text
    assert 'id="coverAsset"' in response.text
    assert "loadCoverAssetOptions()" in response.text
    assert 'id="ttsAsset"' in response.text
    assert 'id="ttsLanguage"' in response.text
    assert 'id="ttsPromptLanguage"' in response.text
    assert 'id="ttsSpeed"' in response.text
    assert "loadTtsAssetOptions()" in response.text


def test_capabilities_show_training_dependencies_are_missing(monkeypatch):
    monkeypatch.delenv("APPLIO_ROOT", raising=False)
    monkeypatch.delenv("APPLIO_PYTHON", raising=False)
    capabilities = ApiClient(app_module.app).get("/api/capabilities").json()

    assert capabilities["model_training"] == "interface_only_dependencies_missing"


def test_project_and_audio_job(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "ROOT", tmp_path)
    monkeypatch.setattr(app_module, "INBOX", tmp_path / "audio")
    monkeypatch.setattr(app_module, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(app_module, "MODELS", tmp_path / "models")
    app_module.INBOX.mkdir()
    app_module.OUT.mkdir()
    app_module.MODELS.mkdir()
    from voice_studio.store import Store
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    app_module.jobs.clear()

    client = ApiClient(app_module.app)
    created = client.post("/api/projects", json={"name": "Demo"})
    assert created.status_code == 200
    assert client.get("/api/projects").json()[0]["name"] == "Demo"
    project_id = created.json()["id"]

    buf = io.BytesIO()
    sf.write(buf, (np.sin(np.arange(8000) * .03) * .2).astype("float32"), 8000, format="WAV")
    response = client.post(
        "/api/workflow/audio",
        data={"project_id": project_id},
        files={"file": ("tone.wav", buf.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    jid = response.json()["id"]
    job = client.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == project_id
    assert client.get(job["output"]).status_code == 200
    assert client.get("/api/jobs").json()[0]["id"] == jid

    retried = client.post(f"/api/jobs/{jid}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == project_id
    assert retried_job["log"][0] == f"retried from {jid}"
    assert client.post(f"/api/jobs/{retried_job['id']}/cancel").status_code == 409

    model = client.post(
        "/api/models",
        data={"model_type": "rvc", "license_name": "user-provided", "source_url": "https://example.test/model"},
        files={"file": ("voice.pth", b"test model bytes")},
    )
    assert model.status_code == 200
    assert model.json()["status"] == "registered_unverified"
    assert model.json()["sha256"]
    assert client.get("/api/models").json()[0]["id"] == model.json()["id"]
    assert client.get("/api/capabilities").json()["voice_conversion"] == "interface_only_dependencies_missing"


def test_jobs_can_be_filtered_by_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    store = Store(tmp_path / "studio.sqlite3")
    store.save_job({"id": "job-a", "status": "completed", "project_id": "project-a", "log": []})
    store.save_job({"id": "job-b", "status": "completed", "project_id": "project-b", "log": []})
    store.save_job({"id": "job-unassigned", "status": "completed", "project_id": "", "log": []})
    monkeypatch.setattr(app_module, "store", store)

    jobs = ApiClient(app_module.app).get("/api/jobs", params={"project_id": "project-a"}).json()

    assert [job["id"] for job in jobs] == ["job-a"]


def test_project_outputs_collect_downloadable_job_files(tmp_path, monkeypatch):
    from voice_studio.store import Store

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "vocals.wav").write_bytes(b"vocals")
    (outputs / "accompaniment.wav").write_bytes(b"accompaniment")
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("project-a", "Project A")
    store.save_job(
        {
            "id": "separation-job",
            "type": "vocal_separation",
            "status": "completed",
            "project_id": "project-a",
            "output": "/api/outputs/vocals.wav",
            "artifacts": {
                "vocals": "/api/outputs/vocals.wav",
                "accompaniment": "/api/outputs/accompaniment.wav",
                "external": "https://example.test/not-local.wav",
            },
            "log": [],
        }
    )
    store.save_job(
        {
            "id": "other-project-job",
            "type": "audio_mix",
            "status": "completed",
            "project_id": "project-b",
            "output": "/api/outputs/other.wav",
            "log": [],
        }
    )
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)

    response = ApiClient(app_module.app).get("/api/projects/project-a/outputs")

    assert response.status_code == 200
    assert response.json() == [
        {
            "job_id": "separation-job",
            "job_type": "vocal_separation",
            "label": "output",
            "url": "/api/outputs/vocals.wav",
        },
        {
            "job_id": "separation-job",
            "job_type": "vocal_separation",
            "label": "accompaniment",
            "url": "/api/outputs/accompaniment.wav",
        },
    ]


def test_project_outputs_omit_missing_or_unsafe_files(tmp_path, monkeypatch):
    from voice_studio.store import Store

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "available.wav").write_bytes(b"audio")
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("project-a", "Project A")
    store.save_job(
        {
            "id": "mixed-outputs",
            "type": "audio_mix",
            "status": "completed",
            "project_id": "project-a",
            "output": "/api/outputs/available.wav",
            "artifacts": {
                "missing": "/api/outputs/missing.wav",
                "unsafe": "/api/outputs/../private.wav",
            },
            "log": [],
        }
    )
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)

    response = ApiClient(app_module.app).get("/api/projects/project-a/outputs")

    assert response.status_code == 200
    assert [item["url"] for item in response.json()] == ["/api/outputs/available.wav"]


def test_project_outputs_reject_unknown_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))

    response = ApiClient(app_module.app).get("/api/projects/missing-project/outputs")

    assert response.status_code == 404
    assert response.json()["detail"] == "project not found"


def test_project_audio_asset_can_be_imported_listed_and_downloaded(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    assets.mkdir()
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("project-a", "Project A")
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "store", store)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(800, dtype="float32"), 8000, format="WAV")

    imported = ApiClient(app_module.app).post(
        "/api/audio-assets",
        data={"project_id": "project-a", "rights_note": "self-recorded"},
        files={"file": ("voice.wav", audio.getvalue(), "audio/wav")},
    )

    assert imported.status_code == 200
    asset = imported.json()
    assert asset["project_id"] == "project-a"
    assert asset["name"] == "voice.wav"
    assert asset["rights_note"] == "self-recorded"
    assert asset["status"] == "registered_audio_validated"
    assert asset["sha256"]
    assert asset["metadata"]["sample_rate"] == 8000
    assert asset["media_type"] == "audio/wav"
    assert ApiClient(app_module.app).get("/api/audio-assets", params={"project_id": "project-a"}).json() == [asset]
    downloaded = ApiClient(app_module.app).get(f"/api/audio-assets/{asset['id']}/download")
    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"].startswith("audio/wav")
    assert downloaded.content == audio.getvalue()


def test_audio_asset_listing_omits_missing_and_unsafe_files(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    assets.mkdir()
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("project-a", "Project A")
    store.save_audio_asset(
        {"id": "missing", "project_id": "project-a", "name": "missing.wav", "stored_name": "missing.wav"}
    )
    store.save_audio_asset(
        {"id": "unsafe", "project_id": "project-a", "name": "unsafe.wav", "stored_name": "../unsafe.wav"}
    )
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "store", store)

    response = ApiClient(app_module.app).get("/api/audio-assets", params={"project_id": "project-a"})

    assert response.status_code == 200
    assert response.json() == []


def test_audio_workflow_can_reuse_asset_from_same_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    for directory in (assets, inbox, outputs):
        directory.mkdir()
    audio_path = assets / "asset_voice.wav"
    sf.write(audio_path, (np.sin(np.arange(800) * 0.03) * 0.2).astype("float32"), 8000)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("project-a", "Project A")
    store.save_audio_asset(
        {
            "id": "asset-1",
            "project_id": "project-a",
            "name": "voice.wav",
            "stored_name": audio_path.name,
        }
    )
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()

    response = ApiClient(app_module.app).post(
        "/api/workflow/audio",
        data={"project_id": "project-a", "asset_id": "asset-1"},
    )

    assert response.status_code == 200
    job = ApiClient(app_module.app).get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["input"] == "voice.wav"
    assert job["source_asset_id"] == "asset-1"
    assert ApiClient(app_module.app).get(job["output"]).status_code == 200

    retried = ApiClient(app_module.app).post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = ApiClient(app_module.app).get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "project-a"
    assert retried_job["source_asset_id"] == "asset-1"

    audio_path.write_bytes(b"damaged")
    rejected = ApiClient(app_module.app).post(
        "/api/workflow/audio", data={"project_id": "project-a", "asset_id": "asset-1"}
    )
    assert rejected.status_code == 400
    assert audio_path.read_bytes() == b"damaged"


def test_invalid_audio_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    client = ApiClient(app_module.app)
    assert client.post("/api/workflow/audio", files={"file": ("bad.wav", b"not audio")}).status_code == 400


def test_audio_workflow_rejects_unknown_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    audio = io.BytesIO()
    sf.write(audio, np.zeros(80, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/audio",
        data={"project_id": "missing-project"},
        files={"file": ("tone.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(tmp_path.glob("*.wav"))


def test_audio_analysis_rejects_payload_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/audio/analyze",
        files={"file": ("too-large.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_audio_analysis_removes_temporary_file_after_success(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/audio/analyze",
        files={"file": ("tone.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["sample_rate"] == 8000
    assert not list(tmp_path.iterdir())


def test_audio_compare_cleans_first_file_when_second_exceeds_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/audio/compare",
        files={
            "before": ("before.wav", b"123", "audio/wav"),
            "after": ("after.wav", b"123456789", "audio/wav"),
        },
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_audio_compare_removes_temporary_files_after_success(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    before = io.BytesIO()
    after = io.BytesIO()
    sf.write(before, np.zeros(800, dtype="float32"), 8000, format="WAV")
    sf.write(after, np.ones(800, dtype="float32") * 0.1, 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/audio/compare",
        files={
            "before": ("before.wav", before.getvalue(), "audio/wav"),
            "after": ("after.wav", after.getvalue(), "audio/wav"),
        },
    )

    assert response.status_code == 200
    assert response.json()["new_silence"] == {"count": 0, "segments": []}
    assert not list(tmp_path.iterdir())


def test_audio_upload_rejects_payload_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8, raising=False)

    response = ApiClient(app_module.app).post(
        "/api/workflow/audio",
        files={"file": ("too-large.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "audio upload exceeds the 8 byte limit"
    assert not list(tmp_path.iterdir())


def test_cancel_queued_job(tmp_path, monkeypatch):
    from voice_studio.store import Store

    store = Store(tmp_path / "studio.sqlite3")
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    app_module.cancel_flags.clear()
    job = {"id": "queued-job", "status": "queued", "input": "tone.wav", "metadata": {}, "log": []}
    app_module.jobs[job["id"]] = job
    store.save_job(job)

    client = ApiClient(app_module.app)
    response = client.post("/api/jobs/queued-job/cancel")
    assert response.status_code == 200
    assert app_module.cancel_flags["queued-job"] is True
    assert store.get_job("queued-job")["log"] == ["cancellation requested"]


def test_model_import_validation(tmp_path, monkeypatch):
    from voice_studio.store import Store

    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(app_module, "MODELS", models)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    client = ApiClient(app_module.app)

    wrong_extension = client.post(
        "/api/models",
        data={"model_type": "rvc", "license_name": "unknown"},
        files={"file": ("voice.exe", b"bad")},
    )
    assert wrong_extension.status_code == 400
    missing_license = client.post(
        "/api/models",
        data={"model_type": "rvc", "license_name": " "},
        files={"file": ("voice.pth", b"data")},
    )
    assert missing_license.status_code == 400


def test_model_import_rejects_payload_over_limit(tmp_path, monkeypatch):
    from voice_studio.store import Store

    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(app_module, "MODELS", models)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    monkeypatch.setattr(app_module, "MAX_MODEL_UPLOAD_BYTES", 8, raising=False)

    response = ApiClient(app_module.app).post(
        "/api/models",
        data={"model_type": "rvc", "license_name": "user-owned"},
        files={"file": ("voice.pth", b"123456789", "application/octet-stream")},
    )

    assert response.status_code == 413
    assert not list(models.iterdir())


def test_tts_requires_configured_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("GPT_SOVITS_URL", raising=False)
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/tts",
        data={"text": "测试", "text_lang": "zh", "prompt_lang": "zh"},
        files={"reference_audio": ("reference.wav", b"not read because engine is unavailable")},
    )
    assert response.status_code == 503
    assert client.get("/api/engines").json()[0]["configured"] is False


def test_tts_rejects_reference_audio_over_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("GPT_SOVITS_URL", "http://engine.test:9880")
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/tts",
        data={"text": "测试"},
        files={"reference_audio": ("reference.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_tts_workflow_with_simulated_adapter(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    assets.mkdir()
    inbox.mkdir()
    outputs.mkdir()
    monkeypatch.setenv("GPT_SOVITS_URL", "http://engine.test:9880")
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("tts-project", "TTS Project")
    asset_source = assets / "asset_reference.wav"
    sf.write(asset_source, np.full(64000, 0.1, dtype="float32"), 16000)
    store.save_audio_asset(
        {
            "id": "tts-asset",
            "project_id": "tts-project",
            "name": "reference.wav",
            "stored_name": asset_source.name,
        }
    )
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    app_module.cancel_flags.clear()
    references = []
    params = []

    class FakeAdapter:
        def __init__(self, base_url, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            references.append(Path(request.reference_audio))
            params.append(request.parameters)
            target = self.output_dir / "simulated.wav"
            sf.write(target, np.zeros(2400, dtype="float32"), 24000)
            return EngineResult(str(target), 24000, "simulated-gpt-sovits", {"duration": 0.1})

    monkeypatch.setattr(app_module, "GptSovitsAdapter", FakeAdapter)
    reference = io.BytesIO()
    sf.write(reference, np.full(64000, 0.1, dtype="float32"), 16000, format="WAV")
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/tts",
        data={"text": "测试", "text_lang": "zh", "prompt_lang": "en", "speed_factor": "1.25", "project_id": "tts-project"},
        files={"reference_audio": ("reference.wav", reference.getvalue(), "audio/wav")},
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "tts-project"
    assert job["result"]["engine"] == "simulated-gpt-sovits"
    assert client.get(job["output"]).status_code == 200

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["id"] != job["id"]
    assert retried_job["project_id"] == "tts-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["engine"] == "simulated-gpt-sovits"

    assert params[0] == params[1]
    assert params[0]["prompt_lang"] == "en"
    assert params[0]["speed_factor"] == 1.25
    assert 0 <= params[0]["seed"] <= 2147483647
    reused = client.post(
        "/api/workflow/tts",
        data={"text": "复用", "seed": "42", "project_id": "tts-project", "asset_id": "tts-asset"},
    )
    assert reused.status_code == 200
    reused_job = client.get(f"/api/jobs/{reused.json()['id']}").json()
    assert reused_job["status"] == "completed"
    assert reused_job["source_asset_id"] == "tts-asset"
    assert references[-1] == asset_source
    assert params[-1]["seed"] == 42

    reused_retry = client.post(f"/api/jobs/{reused_job['id']}/retry")
    assert reused_retry.status_code == 200
    assert client.get(f"/api/jobs/{reused_retry.json()['id']}").json()["source_asset_id"] == "tts-asset"
    asset = store.get_audio_asset("tts-asset")
    store.save_audio_asset({**asset, "project_id": "other"})
    assert client.post(f"/api/jobs/{reused_job['id']}/retry").status_code == 400
    assert asset_source.is_file()


def test_tts_workflow_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setenv("GPT_SOVITS_URL", "http://engine.test:9880")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    reference = io.BytesIO()
    sf.write(reference, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/tts",
        data={"text": "test", "project_id": "missing-project"},
        files={"reference_audio": ("reference.wav", reference.getvalue(), "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_voice_conversion_requires_configured_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("APPLIO_ROOT", raising=False)
    monkeypatch.delenv("APPLIO_PYTHON", raising=False)
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/voice-conversion",
        data={"model_id": "missing"},
        files={"input_audio": ("input.wav", b"unused")},
    )
    assert response.status_code == 503


def test_voice_conversion_rejects_input_audio_over_limit(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "applio"
    engine.mkdir()
    model_path = tmp_path / "voice.pth"
    model_path.write_bytes(b"model")
    store = Store(tmp_path / "studio.sqlite3")
    store.save_model({"id": "voice-model", "type": "rvc", "name": "voice.pth", "path": str(model_path)})
    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", store)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/voice-conversion",
        data={"model_id": "voice-model"},
        files={"input_audio": ("input.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert not list(inbox.iterdir())


def test_voice_conversion_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "applio"
    inbox = tmp_path / "audio"
    engine.mkdir()
    inbox.mkdir()
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    audio = io.BytesIO()
    sf.write(audio, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/voice-conversion",
        data={"model_id": "missing-model", "project_id": "missing-project"},
        files={"input_audio": ("input.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_voice_conversion_workflow_with_simulated_adapter(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    engine = tmp_path / "applio"
    for directory in (inbox, outputs, engine):
        directory.mkdir()
    model_path = tmp_path / "voice.pth"
    model_path.write_bytes(b"model")
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("rvc-project", "RVC Project")
    store.save_model(
        {"id": "voice-model", "type": "rvc", "name": "voice.pth", "path": str(model_path), "status": "registered_unverified"}
    )
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    app_module.cancel_flags.clear()

    class FakeAdapter:
        def __init__(self, applio_root, python_executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            assert request.model_id == "voice-model"
            target = self.output_dir / "simulated-rvc.wav"
            sf.write(target, np.zeros(4800, dtype="float32"), 48000)
            return EngineResult(str(target), 48000, "simulated-applio", {"duration": 0.1})

    monkeypatch.setattr(app_module, "ApplioAdapter", FakeAdapter)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(1600, dtype="float32"), 16000, format="WAV")
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/voice-conversion",
        data={"model_id": "voice-model", "pitch": "2", "f0_method": "rmvpe", "project_id": "rvc-project"},
        files={"input_audio": ("input.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "rvc-project"
    assert job["result"]["engine"] == "simulated-applio"

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "rvc-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["engine"] == "simulated-applio"


def test_voice_conversion_can_reuse_audio_asset_from_same_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    outputs = tmp_path / "outputs"
    engine = tmp_path / "applio"
    for directory in (assets, outputs, engine):
        directory.mkdir()
    source = assets / "asset_voice.wav"
    sf.write(source, np.zeros(1600, dtype="float32"), 16000)
    model_path = tmp_path / "voice.pth"
    model_path.write_bytes(b"model")
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("rvc-project", "RVC Project")
    store.save_model({"id": "voice-model", "type": "rvc", "name": "voice.pth", "path": str(model_path)})
    store.save_audio_asset(
        {
            "id": "asset-1",
            "project_id": "rvc-project",
            "name": "voice.wav",
            "stored_name": source.name,
        }
    )
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()

    class FakeAdapter:
        def __init__(self, applio_root, python_executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            assert Path(request.input_audio) == source
            target = self.output_dir / "simulated-asset-rvc.wav"
            sf.write(target, np.zeros(4800, dtype="float32"), 48000)
            return EngineResult(str(target), 48000, "simulated-applio", {"duration": 0.1})

    monkeypatch.setattr(app_module, "ApplioAdapter", FakeAdapter)
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/voice-conversion",
        data={"model_id": "voice-model", "project_id": "rvc-project", "asset_id": "asset-1"},
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["source_asset_id"] == "asset-1"
    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    assert client.get(f"/api/jobs/{retried.json()['id']}").json()["source_asset_id"] == "asset-1"


def test_separation_workflow_with_simulated_adapter(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    inbox.mkdir()
    outputs.mkdir()
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("separation-project", "Separation Project")
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()

    class FakeAdapter:
        def __init__(self, executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            vocals = self.output_dir / "vocals.wav"
            accompaniment = self.output_dir / "accompaniment.wav"
            sf.write(vocals, np.zeros(4410, dtype="float32"), 44100)
            sf.write(accompaniment, np.zeros(4410, dtype="float32"), 44100)
            return EngineResult(
                str(vocals),
                44100,
                "simulated-demucs",
                {"duration": 0.1},
                {"vocals": str(vocals), "accompaniment": str(accompaniment)},
            )

    monkeypatch.setattr(app_module, "DemucsAdapter", FakeAdapter)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(4410, dtype="float32"), 44100, format="WAV")
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/separate",
        data={"model": "htdemucs", "project_id": "separation-project"},
        files={"input_audio": ("song.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "separation-project"
    assert set(job["artifacts"]) == {"vocals", "accompaniment"}
    assert all(client.get(url).status_code == 200 for url in job["artifacts"].values())

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "separation-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["engine"] == "simulated-demucs"

    app_module.jobs.clear()  # Reuse a persisted result after a restart.
    inputs = {"separation_job_id": job["id"], "project_id": "separation-project"}
    endpoint = "/api/workflow/mix"
    store.create_project("another", "Unrelated")
    assert client.post(endpoint, data=dict(inputs, project_id="another")).status_code == 404
    assert client.post(endpoint, data=dict(inputs, vocals_asset_id="duplicate")).status_code == 400
    previous = set(inbox.iterdir())
    mixed = client.post(endpoint, data=inputs)
    assert mixed.status_code == 200
    finished = client.get(f"/api/jobs/{mixed.json()['id']}").json()
    assert finished["status"] == "completed"
    assert finished["result"]["duration"] == 0.1
    assert set(inbox.iterdir()) == previous
    assert client.post(endpoint, data=dict(inputs, separation_job_id=finished["id"])).status_code == 400
    retry_mix = f"/api/jobs/{finished['id']}/retry"
    assert client.post(retry_mix).status_code == 200
    (outputs / "accompaniment.wav").unlink()
    assert client.post(retry_mix).status_code == 404
    assert (outputs / "vocals.wav").is_file()


def test_separation_can_reuse_audio_asset_from_same_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    outputs = tmp_path / "outputs"
    assets.mkdir()
    outputs.mkdir()
    source = assets / "asset_song.wav"
    sf.write(source, np.zeros(4410, dtype="float32"), 44100)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("separation-project", "Separation Project")
    store.save_audio_asset(
        {
            "id": "asset-1",
            "project_id": "separation-project",
            "name": "song.wav",
            "stored_name": source.name,
        }
    )
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()

    class FakeAdapter:
        def __init__(self, executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            assert Path(request.input_audio) == source
            vocals = self.output_dir / "asset-vocals.wav"
            accompaniment = self.output_dir / "asset-accompaniment.wav"
            sf.write(vocals, np.zeros(4410, dtype="float32"), 44100)
            sf.write(accompaniment, np.zeros(4410, dtype="float32"), 44100)
            return EngineResult(
                str(vocals),
                44100,
                "simulated-demucs",
                {"duration": 0.1},
                {"vocals": str(vocals), "accompaniment": str(accompaniment)},
            )

    monkeypatch.setattr(app_module, "DemucsAdapter", FakeAdapter)
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/separate",
        data={"project_id": "separation-project", "asset_id": "asset-1"},
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["source_asset_id"] == "asset-1"
    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    assert client.get(f"/api/jobs/{retried.json()['id']}").json()["source_asset_id"] == "asset-1"


def test_separation_rejects_input_audio_over_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/separate",
        files={"input_audio": ("song.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_separation_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    audio = io.BytesIO()
    sf.write(audio, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/separate",
        data={"project_id": "missing-project"},
        files={"input_audio": ("song.wav", audio.getvalue(), "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_mix_project_tracks_and_retry(tmp_path, monkeypatch):
    from voice_studio.store import Store

    store = Store(tmp_path / "db.sqlite")
    monkeypatch.setattr(app_module, "store", store)
    for folder in ("ASSETS", "INBOX", "OUT"):
        (tmp_path / folder).mkdir()
        monkeypatch.setattr(app_module, folder, tmp_path / folder)
    store.create_project("p", "Studio")
    store.create_project("other", "Other")
    for key, project, length in (("v", "p", 8000), ("a", "p", 4000), ("x", "other", 4000)):
        sf.write(app_module.ASSETS / f"{key}.wav", np.full(length, 0.1), 8000)
        store.save_audio_asset({"id": key, "project_id": project, "name": f"{key}.wav",
                                "stored_name": f"{key}.wav"})
    client = ApiClient(app_module.app)
    endpoint = "/api/workflow/mix"
    data = {"project_id": "p", "vocals_asset_id": "v", "accompaniment_asset_id": "a"}
    response = client.post(endpoint, data=data)
    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    samples, rate = sf.read(io.BytesIO(client.get(job["output"]).content))
    assert len(samples) == rate
    assert np.allclose(samples[rate // 4], 0.2, atol=0.001)
    assert np.allclose(samples[3 * rate // 4], 0.1, atol=0.001)
    retry = f"/api/jobs/{job['id']}/retry"
    again = client.post(retry).json()
    assert client.get(f"/api/jobs/{again['id']}").json()["status"] == "completed"
    upload = {"vocals": ("v.wav", (app_module.ASSETS / "v.wav").read_bytes(), "audio/wav")}
    assert client.post(endpoint, data=data, files=upload).status_code == 400
    del data["vocals_asset_id"]
    foreign = dict(data, accompaniment_asset_id="x")
    assert client.post(endpoint, data=foreign, files=upload).status_code == 400
    assert not list(app_module.INBOX.iterdir())
    broken = {"vocals": ("bad.wav", b"invalid", "audio/wav")}
    assert client.post(endpoint, data=data, files=broken).status_code == 400
    assert not list(app_module.INBOX.iterdir())
    assert (app_module.ASSETS / "a.wav").is_file()
    assert client.post(endpoint, data=data, files=upload).status_code == 200
    store.save_audio_asset({"id": "a", "project_id": "other", "name": "a.wav", "stored_name": "a.wav"})
    assert client.post(retry).status_code == 400


def test_mix_workflow_is_real_audio_processing(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    inbox.mkdir()
    outputs.mkdir()
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("mix-project", "Mix Project")
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    vocals = io.BytesIO()
    accompaniment = io.BytesIO()
    sf.write(vocals, np.ones(8000, dtype="float32") * 0.6, 8000, format="WAV")
    sf.write(accompaniment, np.ones(4000, dtype="float32") * 0.6, 8000, format="WAV")
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/mix",
        data={"vocal_gain_db": "-3", "accompaniment_gain_db": "0", "project_id": "mix-project"},
        files={
            "vocals": ("vocals.wav", vocals.getvalue(), "audio/wav"),
            "accompaniment": ("accompaniment.wav", accompaniment.getvalue(), "audio/wav"),
        },
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "mix-project"
    assert job["result"]["duration"] == 1.0
    assert client.get(job["output"]).status_code == 200

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "mix-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["duration"] == 1.0


def test_mix_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    vocals = io.BytesIO()
    accompaniment = io.BytesIO()
    sf.write(vocals, np.zeros(800, dtype="float32"), 8000, format="WAV")
    sf.write(accompaniment, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/mix",
        data={"project_id": "missing-project"},
        files={
            "vocals": ("vocals.wav", vocals.getvalue(), "audio/wav"),
            "accompaniment": ("accompaniment.wav", accompaniment.getvalue(), "audio/wav"),
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_mix_rejects_vocal_audio_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/mix",
        files={
            "vocals": ("vocals.wav", b"123456789", "audio/wav"),
            "accompaniment": ("accompaniment.wav", b"123", "audio/wav"),
        },
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_mix_cleans_vocal_when_accompaniment_exceeds_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/mix",
        files={
            "vocals": ("vocals.wav", b"123", "audio/wav"),
            "accompaniment": ("accompaniment.wav", b"123456789", "audio/wav"),
        },
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_mix_runner_honors_cancellation_before_processing(tmp_path, monkeypatch):
    from voice_studio.store import Store

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    store = Store(tmp_path / "studio.sqlite3")
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    app_module.cancel_flags.clear()
    vocals = tmp_path / "vocals.wav"
    accompaniment = tmp_path / "accompaniment.wav"
    sf.write(vocals, np.ones(800, dtype="float32") * 0.2, 8000)
    sf.write(accompaniment, np.ones(800, dtype="float32") * 0.2, 8000)
    job = {"id": "mix-cancelled", "type": "audio_mix", "status": "queued", "input": [], "metadata": {}, "log": []}
    app_module.jobs[job["id"]] = job
    store.save_job(job)
    app_module.cancel_flags[job["id"]] = True

    asyncio.run(app_module.run_mix_job(job["id"], vocals, accompaniment, 0, 0))

    assert store.get_job(job["id"])["status"] == "cancelled"
    assert not (outputs / f"mix-{job['id']}.wav").exists()


def test_midi_inspection_api(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    events = b"\x00\x90\x3c\x64\x83\x60\x80\x3c\x00\x00\xff\x2f\x00"
    midi = (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(events))
        + events
    )
    client = ApiClient(app_module.app)
    response = client.post("/api/midi/inspect", files={"file": ("melody.mid", midi, "audio/midi")})

    assert response.status_code == 200
    assert response.json()["status"] == "parsed_no_synthesis"
    assert response.json()["notes"][0]["pitch"] == 60
    assert not list(tmp_path.iterdir())


def test_midi_inspection_rejects_payload_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_DOCUMENT_UPLOAD_BYTES", 8, raising=False)

    response = ApiClient(app_module.app).post(
        "/api/midi/inspect",
        files={"file": ("melody.mid", b"123456789", "audio/midi")},
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_midi_lyrics_alignment_api(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    events = b"\x00\x90\x3c\x64\x83\x60\x80\x3c\x00\x00\xff\x2f\x00"
    midi = (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(events))
        + events
    )
    client = ApiClient(app_module.app)

    response = client.post(
        "/api/singing/align",
        data={"lyrics": "你"},
        files={"midi_file": ("melody.mid", midi, "audio/midi")},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "aligned_no_phonemization_no_synthesis"
    assert response.json()["score"][0]["lyric"] == "你"
    assert response.json()["score"][0]["pitch"] == 60
    assert not list(tmp_path.iterdir())


def test_midi_lyrics_generate_diffsinger_ds_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    events = b"\x00\x90\x3c\x64\x83\x60\x80\x3c\x00\x00\xff\x2f\x00"
    midi = (
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(events))
        + events
    )

    response = ApiClient(app_module.app).post(
        "/api/singing/ds-draft",
        data={"lyrics": "你"},
        files={"midi_file": ("melody.mid", midi, "audio/midi")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "file": "melody.mid",
        "status": "ds_draft_requires_model_phonemization_no_synthesis",
        "missing_fields": ["ph_seq", "ph_dur", "ph_num"],
        "segments": [
            {
                "offset": 0.0,
                "text": "你",
                "note_seq": "C4",
                "note_dur": "0.5",
                "note_slur": "0",
            }
        ],
    }
    assert not list(tmp_path.iterdir())


def test_diffsinger_ds_validation_endpoint_reports_draft_status(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    document = b'[{"text":"ni","note_seq":"C4","note_dur":"0.5","note_slur":"0"}]'

    response = ApiClient(app_module.app).post(
        "/api/singing/ds-validate",
        files={"ds_file": ("song.ds", document, "application/json")},
    )

    assert response.status_code == 200
    assert response.json()["file"] == "song.ds"
    assert response.json()["status"] == "valid_ds_draft_requires_model_phonemization"
    assert response.json()["structurally_valid"] is True
    assert response.json()["inference_fields_complete"] is False
    assert not list(tmp_path.iterdir())


def test_midi_lyrics_alignment_rejects_payload_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    monkeypatch.setattr(app_module, "MAX_DOCUMENT_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/singing/align",
        data={"lyrics": "你"},
        files={"midi_file": ("melody.mid", b"123456789", "audio/midi")},
    )

    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


def test_singing_workflow_rejects_ds_file_over_limit(tmp_path, monkeypatch):
    engine = tmp_path / "diffsinger"
    engine.mkdir()
    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setenv("DIFFSINGER_ROOT", str(engine))
    monkeypatch.setenv("DIFFSINGER_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "MAX_DOCUMENT_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/singing",
        data={"experiment": "licensed-singer"},
        files={"ds_file": ("song.ds", b"123456789", "application/json")},
    )

    assert response.status_code == 413
    assert not list(inbox.iterdir())


def test_singing_workflow_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "diffsinger"
    inbox = tmp_path / "audio"
    engine.mkdir()
    inbox.mkdir()
    monkeypatch.setenv("DIFFSINGER_ROOT", str(engine))
    monkeypatch.setenv("DIFFSINGER_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))

    response = ApiClient(app_module.app).post(
        "/api/workflow/singing",
        data={"experiment": "licensed-singer", "project_id": "missing-project"},
        files={
            "ds_file": (
                "song.ds",
                (
                    b'[{"text":"a","note_seq":"C4","note_dur":"0.5","note_slur":"0",'
                    b'"ph_seq":"a","ph_dur":"0.5","ph_num":"1"}]'
                ),
                "application/json",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_singing_workflow_rejects_structurally_invalid_ds(tmp_path, monkeypatch):
    engine = tmp_path / "diffsinger"
    inbox = tmp_path / "audio"
    engine.mkdir()
    inbox.mkdir()
    monkeypatch.setenv("DIFFSINGER_ROOT", str(engine))
    monkeypatch.setenv("DIFFSINGER_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)

    response = ApiClient(app_module.app).post(
        "/api/workflow/singing",
        data={"experiment": "licensed-singer"},
        files={
            "ds_file": (
                "song.ds",
                b'[{"text":"ni","note_seq":"C4 D4","note_dur":"0.5","note_slur":"0 0"}]',
                "application/json",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "invalid DiffSinger DS: segment 0: note_seq, note_dur, and note_slur must contain the same number of values"
    )
    assert not list(inbox.iterdir())


def test_singing_workflow_with_simulated_adapter(tmp_path, monkeypatch):
    from voice_studio.store import Store

    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    engine = tmp_path / "diffsinger"
    for directory in (inbox, outputs, engine):
        directory.mkdir()
    monkeypatch.setenv("DIFFSINGER_ROOT", str(engine))
    monkeypatch.setenv("DIFFSINGER_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("singing-project", "Singing Project")
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    app_module.cancel_flags.clear()

    class FakeAdapter:
        def __init__(self, diffsinger_root, python_executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            assert request.parameters["experiment"] == "licensed-singer"
            assert Path(request.parameters["ds_path"]).suffix == ".ds"
            target = self.output_dir / "simulated-singing.wav"
            sf.write(target, np.zeros(4410, dtype="float32"), 44100)
            return EngineResult(str(target), 44100, "simulated-diffsinger", {"duration": 0.1})

    monkeypatch.setattr(app_module, "DiffSingerAdapter", FakeAdapter, raising=False)
    client = ApiClient(app_module.app)
    response = client.post(
        "/api/workflow/singing",
        data={"experiment": "licensed-singer", "speaker": "singer-a", "key": "1", "project_id": "singing-project"},
        files={
            "ds_file": (
                "song.ds",
                (
                    b'[{"text":"a","note_seq":"C4","note_dur":"0.5","note_slur":"0",'
                    b'"ph_seq":"a","ph_dur":"0.5","ph_num":"1"}]'
                ),
                "application/json",
            )
        },
    )

    assert response.status_code == 200
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "singing-project"
    assert job["result"]["engine"] == "simulated-diffsinger"
    assert client.get(job["output"]).status_code == 200
    assert client.get("/api/capabilities").json()["singing_synthesis"] == "configured_unverified"

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "singing-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["engine"] == "simulated-diffsinger"


def test_dataset_import_and_training_workflow_with_simulated_adapter(tmp_path, monkeypatch):
    from voice_studio.store import Store

    datasets = tmp_path / "datasets"
    models = tmp_path / "models"
    engine = tmp_path / "applio"
    for directory in (datasets, models, engine):
        directory.mkdir()
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "DATASETS", datasets, raising=False)
    monkeypatch.setattr(app_module, "MODELS", models)
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("training-project", "Training Project")
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    tone = io.BytesIO()
    sf.write(tone, np.zeros(1600, dtype="float32"), 16000, format="WAV")
    client = ApiClient(app_module.app)
    imported = client.post(
        "/api/datasets",
        data={"name": "Authorized clips", "license_name": "owned-recordings"},
        files=[
            ("files", ("clip-a.wav", tone.getvalue(), "audio/wav")),
            ("files", ("clip-b.wav", tone.getvalue(), "audio/wav")),
        ],
    )

    assert imported.status_code == 200
    dataset = imported.json()
    assert dataset["files"] == 2
    assert client.get("/api/datasets").json()[0]["license"] == "owned-recordings"

    class FakeTrainingAdapter:
        def __init__(self, applio_root, python_executable):
            self.applio_root = applio_root

        async def run(self, request):
            assert request.model_name == "DemoVoice"
            assert Path(request.dataset_path).is_dir()
            output = self.applio_root / "logs" / "DemoVoice"
            output.mkdir(parents=True, exist_ok=True)
            model = output / "DemoVoice.pth"
            index = output / "DemoVoice.index"
            model.write_bytes(b"model")
            index.write_bytes(b"index")
            return TrainingResult("simulated-applio-training", {"model": str(model), "index": str(index)})

    monkeypatch.setattr(app_module, "ApplioTrainingAdapter", FakeTrainingAdapter, raising=False)
    started = client.post(
        "/api/workflow/train-rvc",
        data={
            "dataset_id": dataset["id"],
            "model_name": "DemoVoice",
            "total_epoch": "20",
            "project_id": "training-project",
        },
    )

    assert started.status_code == 200
    job = client.get(f"/api/jobs/{started.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["project_id"] == "training-project"
    assert job["result"]["engine"] == "simulated-applio-training"
    trained = [model for model in client.get("/api/models").json() if model["status"] == "trained_unverified"]
    assert {Path(model["name"]).suffix for model in trained} == {".pth", ".index"}

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "training-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["engine"] == "simulated-applio-training"


def test_training_workflow_rejects_unknown_project(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "applio"
    engine.mkdir()
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))

    response = ApiClient(app_module.app).post(
        "/api/workflow/train-rvc",
        data={"dataset_id": "missing-dataset", "model_name": "DemoVoice", "project_id": "missing-project"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"


def test_dataset_import_rejects_audio_over_limit_and_cleans_directory(tmp_path, monkeypatch):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr(app_module, "DATASETS", datasets)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/datasets",
        data={"name": "Authorized clips", "license_name": "owned-recordings"},
        files=[("files", ("clip.wav", b"123456789", "audio/wav"))],
    )

    assert response.status_code == 413
    assert not list(datasets.iterdir())


def test_dataset_import_rejects_aggregate_over_limit_and_cleans_files(tmp_path, monkeypatch):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    tiny_wav = io.BytesIO()
    sf.write(tiny_wav, np.zeros(1, dtype="float32"), 8000, format="WAV")
    payload = tiny_wav.getvalue()
    monkeypatch.setattr(app_module, "DATASETS", datasets)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", len(payload) + 1)
    monkeypatch.setattr(app_module, "MAX_DATASET_UPLOAD_BYTES", len(payload) + 1, raising=False)

    response = ApiClient(app_module.app).post(
        "/api/datasets",
        data={"name": "Authorized clips", "license_name": "owned-recordings"},
        files=[
            ("files", ("clip-a.wav", payload, "audio/wav")),
            ("files", ("clip-b.wav", payload, "audio/wav")),
        ],
    )

    assert response.status_code == 413
    assert not list(datasets.iterdir())


def test_cover_workflow_with_simulated_ai_adapters(tmp_path, monkeypatch):
    from voice_studio.store import Store

    assets = tmp_path / "assets"
    inbox = tmp_path / "audio"
    outputs = tmp_path / "outputs"
    engine = tmp_path / "applio"
    for directory in (assets, inbox, outputs, engine):
        directory.mkdir()
    model_path = tmp_path / "voice.pth"
    model_path.write_bytes(b"model")
    store = Store(tmp_path / "studio.sqlite3")
    store.create_project("cover-project", "Cover Project")
    store.save_model(
        {"id": "cover-voice", "type": "rvc", "name": "voice.pth", "path": str(model_path), "status": "registered_unverified"}
    )
    asset_source = assets / "asset_song.wav"
    sf.write(asset_source, np.zeros(8000, dtype="float32"), 8000)
    store.save_audio_asset(
        {
            "id": "cover-asset",
            "project_id": "cover-project",
            "name": "asset-song.wav",
            "stored_name": asset_source.name,
        }
    )
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "ASSETS", assets, raising=False)
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "OUT", outputs)
    monkeypatch.setattr(app_module, "store", store)
    app_module.jobs.clear()
    separation_inputs = []

    class FakeSeparator:
        def __init__(self, executable, output_dir):
            self.output_dir = output_dir

        async def run(self, request):
            separation_inputs.append(Path(request.input_audio))
            vocals = self.output_dir / "cover-vocals.wav"
            accompaniment = self.output_dir / "cover-accompaniment.wav"
            sf.write(vocals, np.sin(np.arange(8000) * 0.1) * 0.2, 8000)
            sf.write(accompaniment, np.sin(np.arange(8000) * 0.05) * 0.1, 8000)
            return EngineResult(
                str(vocals),
                8000,
                "simulated-demucs",
                artifacts={"vocals": str(vocals), "accompaniment": str(accompaniment)},
            )

    class FakeConverter:
        def __init__(self, applio_root, python_executable, output_dir):
            self.output_dir = output_dir
            self.calls = 0

        async def run(self, request):
            assert request.parameters["model_path"] == str(model_path)
            self.calls += 1
            chunk, sample_rate = sf.read(request.input_audio, dtype="float32")
            converted = self.output_dir / f"cover-converted-{self.calls}.wav"
            sf.write(converted, chunk * 1.1, sample_rate)
            return EngineResult(str(converted), 8000, "simulated-applio")

    monkeypatch.setattr(app_module, "DemucsAdapter", FakeSeparator)
    monkeypatch.setattr(app_module, "ApplioAdapter", FakeConverter)
    song = io.BytesIO()
    sf.write(song, np.zeros(8000, dtype="float32"), 8000, format="WAV")
    client = ApiClient(app_module.app)
    started = client.post(
        "/api/workflow/cover",
        data={
            "model_id": "cover-voice",
            "pitch": "2",
            "chunk_seconds": "0.5",
            "overlap_seconds": "0.1",
            "project_id": "cover-project",
        },
        files={"song": ("song.wav", song.getvalue(), "audio/wav")},
    )

    assert started.status_code == 200
    job = client.get(f"/api/jobs/{started.json()['id']}").json()
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["progress_stage"] == "mix"
    assert job["project_id"] == "cover-project"
    assert "new_silence" in job["result"]["quality"]
    assert job["result"]["stages"] == ["separation", "voice_conversion", "quality_comparison", "mix"]
    assert job["result"]["engines"] == {"separation": "simulated-demucs", "voice_conversion": "simulated-applio"}
    assert job["result"]["chunking"]["chunk_count"] == 3
    assert client.get(job["output"]).status_code == 200

    retried = client.post(f"/api/jobs/{job['id']}/retry")
    assert retried.status_code == 200
    retried_job = client.get(f"/api/jobs/{retried.json()['id']}").json()
    assert retried_job["status"] == "completed"
    assert retried_job["project_id"] == "cover-project"
    assert retried_job["log"][0] == f"retried from {job['id']}"
    assert retried_job["result"]["stages"][-1] == "mix"

    reused = client.post(
        "/api/workflow/cover",
        data={"model_id": "cover-voice", "project_id": "cover-project", "asset_id": "cover-asset"},
    )
    assert reused.status_code == 200
    reused_job = client.get(f"/api/jobs/{reused.json()['id']}").json()
    assert reused_job["status"] == "completed"
    assert reused_job["source_asset_id"] == "cover-asset"
    assert separation_inputs[-1] == asset_source

    reused_retry = client.post(f"/api/jobs/{reused_job['id']}/retry")
    assert reused_retry.status_code == 200
    assert client.get(f"/api/jobs/{reused_retry.json()['id']}").json()["source_asset_id"] == "cover-asset"


def test_cover_rejects_song_audio_over_limit(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "applio"
    engine.mkdir()
    model_path = tmp_path / "voice.pth"
    model_path.write_bytes(b"model")
    store = Store(tmp_path / "studio.sqlite3")
    store.save_model({"id": "cover-voice", "type": "rvc", "name": "voice.pth", "path": str(model_path)})
    inbox = tmp_path / "audio"
    inbox.mkdir()
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", store)
    monkeypatch.setattr(app_module, "MAX_AUDIO_UPLOAD_BYTES", 8)

    response = ApiClient(app_module.app).post(
        "/api/workflow/cover",
        data={"model_id": "cover-voice"},
        files={"song": ("song.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert not list(inbox.iterdir())


def test_cover_rejects_unknown_project_before_upload(tmp_path, monkeypatch):
    from voice_studio.store import Store

    engine = tmp_path / "applio"
    inbox = tmp_path / "audio"
    engine.mkdir()
    inbox.mkdir()
    monkeypatch.setenv("DEMUCS_EXECUTABLE", "demucs-engine")
    monkeypatch.setenv("APPLIO_ROOT", str(engine))
    monkeypatch.setenv("APPLIO_PYTHON", "engine-python")
    monkeypatch.setattr(app_module, "INBOX", inbox)
    monkeypatch.setattr(app_module, "store", Store(tmp_path / "studio.sqlite3"))
    song = io.BytesIO()
    sf.write(song, np.zeros(800, dtype="float32"), 8000, format="WAV")

    response = ApiClient(app_module.app).post(
        "/api/workflow/cover",
        data={"model_id": "missing-model", "project_id": "missing-project"},
        files={"song": ("song.wav", song.getvalue(), "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "project_id must reference an existing project"
    assert not list(inbox.iterdir())


def test_quality_invalid_samples_cleaned_on_both_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    stream = io.BytesIO()
    sf.write(stream, np.full(800, np.nan), 8000, format="WAV", subtype="FLOAT")
    invalid = ("bad.wav", stream.getvalue(), "audio/wav")
    client = ApiClient(app_module.app)
    for route, files in [
        ("analyze", {"file": invalid}),
        ("compare", {"before": invalid, "after": invalid}),
    ]:
        response = client.post(f"/api/audio/{route}", files=files)
        assert response.status_code == 400
        assert "non-finite" in response.json()["detail"]
        assert not list(tmp_path.iterdir())


def test_tts_v2_rejects_invalid_duration_and_speed_before_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("GPT_SOVITS_URL", "http://engine.test")
    monkeypatch.setattr(app_module, "INBOX", tmp_path)
    client = ApiClient(app_module.app)
    for seconds, speed, expected in ((2, "1", 400), (11, "1", 400), (4, "2.5", 422)):
        audio = io.BytesIO()
        sf.write(audio, np.full(8000 * seconds, 0.2), 8000, format="WAV")
        response = client.post(
            "/api/workflow/tts",
            data={"text": "test", "speed_factor": speed},
            files={"reference_audio": ("voice.wav", audio.getvalue(), "audio/wav")},
        )
        assert response.status_code == expected
        assert not list(tmp_path.iterdir())
