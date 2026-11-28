import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import endpoint_batch
from endpoint_batch import LAB
from endpoint_batch.client import EndpointFailure, RoutedTransport
from endpoint_batch.config import Settings, load_env
from endpoint_batch.experiment import RunFailure, run_experiment, smoke
from mutual_lab.agents import EndpointAgent, SharedImage
from mutual_lab.images import scene_png
from mutual_lab.runner import run_experiment as original_run
from mutual_lab.world import make_dataset

sys.path.insert(0, str(LAB / "tests"))
from test_endpoint import FixtureServer

ROOT = Path(__file__).resolve().parents[1]


def mock_settings():
    return Settings.load(ROOT / "configs/mock.json")


def http_settings(fixture):
    data = mock_settings().to_dict()
    data["experiment"]["agents"][0]["language"] = "en"
    data["experiment"]["agents"][1]["language"] = "ko"
    data["endpoints"] = {"fixture": {"base_url": fixture.base_url, "model": "fixture-model", "seed_supported": True}}
    return Settings.from_dict(data)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.fixture = FixtureServer()
        self.addCleanup(self.fixture.close)
        self.settings = http_settings(self.fixture)

    def test_original_and_new_runner_have_identical_requests_scores_and_dialogue(self):
        with tempfile.TemporaryDirectory() as temp:
            old = original_run(self.settings.experiment, Path(temp) / "original")
            requests = copy.deepcopy(self.fixture.requests)
            self.fixture.requests.clear()
            new = run_experiment(self.settings, Path(temp) / "new")
            self.assertEqual(requests, self.fixture.requests)
            for filename in ("evaluations.json", "frozen_captions.json", "dataset.json", "prompts.json"):
                self.assertEqual(json.loads((old / filename).read_text()), json.loads((new / filename).read_text()))
            def dialogue(path):
                return [{k: v for k, v in json.loads(line).items() if k != "timestamp"}
                        for line in (path / "events.jsonl").read_text().splitlines()
                        if json.loads(line)["type"] == "dialogue"]
            self.assertEqual(dialogue(old), dialogue(new))
            self.assertEqual((old / "metrics.csv").read_bytes(), (new / "metrics.csv").read_bytes())

    def test_evaluation_endpoint_is_independent_and_private_memory_stays_read_only(self):
        evaluator = FixtureServer()
        self.addCleanup(evaluator.close)
        evaluator.answer = "2"
        raw = self.settings.to_dict()
        raw["endpoints"]["judge"] = {"base_url": evaluator.base_url, "model": "evaluator-model"}
        raw["routes"]["A"]["evaluation"] = "judge"
        settings = Settings.from_dict(raw)
        records = []
        transport = RoutedTransport(settings, records.append)
        agent = EndpointAgent(settings.experiment.agents[0], settings.experiment, transport)
        image = SharedImage(scene_png(make_dataset(settings.experiment).train[0]))
        agent.observe(image, "private history")
        before = agent.state_digest()
        agent.speak(image)
        answer, _ = agent.choose("test", image, random.Random(7))
        self.assertEqual(answer, 2)
        self.assertEqual(before, agent.state_digest())
        self.assertEqual(len(self.fixture.requests), 1)
        self.assertEqual(len(evaluator.requests), 1)
        self.assertEqual(evaluator.requests[0]["model"], "evaluator-model")
        self.assertNotIn("seed", evaluator.requests[0])
        self.assertEqual(records[-1]["endpoint_id"], "judge")
        self.assertTrue(settings.external_evaluator)

    def test_keys_never_enter_saved_configuration_or_error_records(self):
        raw = self.settings.to_dict()
        raw["endpoints"]["fixture"]["api_key_env"] = "DOVIS_TEST_SECRET"
        raw["endpoints"]["fixture"]["declared_revision"] = "operator-labelled-rev"
        settings = Settings.from_dict(raw)
        marker = "do-not-save-this-token"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"DOVIS_TEST_SECRET": marker}):
            path = run_experiment(settings, temp)
            files = [p for p in path.iterdir() if p.is_file()]
            self.assertNotIn(marker, "".join(p.read_text() for p in files))
            self.assertTrue(all(h["Authorization"] == "Bearer " + marker for h in self.fixture.headers))
            events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
            request = next(e for e in events if e["type"] == "model_request")
            self.assertEqual(request["served_model"], "fixture-model")
            self.assertEqual(request["system_fingerprint"], "fixture-v1")
            self.assertEqual(request["declared_model_revision"], "operator-labelled-rev")
            self.assertIsNone(request["verified_weights_revision"])
            self.assertEqual(request["generation"]["seed"], 7)
            self.assertFalse(request["deterministic_reproduction_guaranteed"])

    def test_transient_http_error_is_classified_without_transport_retries(self):
        self.fixture.status = 503
        records = []
        with self.assertRaises(EndpointFailure) as caught:
            RoutedTransport(self.settings, records.append).complete(self.settings.experiment.agents[0], "dialogue", [{"role": "user", "content": [{"type": "text", "text": "test"}]}])
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.kind, "http_503")
        self.assertEqual(len(self.fixture.requests), 1)
        self.assertEqual(records[0]["status"], "http_503")

    def test_timeout_is_distinct_from_permanent_bad_response(self):
        records = []
        transport = RoutedTransport(self.settings, records.append)
        with patch.object(transport.opener, "open", side_effect=TimeoutError()), self.assertRaises(EndpointFailure) as caught:
            transport.complete(self.settings.experiment.agents[0], "dialogue", [{"role": "user", "content": [{"type": "text", "text": "test"}]}])
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.kind, "timeout")
        self.fixture.malformed = True
        with self.assertRaises(EndpointFailure) as caught:
            transport.complete(self.settings.experiment.agents[0], "dialogue", [{"role": "user", "content": [{"type": "text", "text": "test"}]}])
        self.assertFalse(caught.exception.retryable)

    def test_redirect_is_not_followed_and_seed_can_be_omitted(self):
        raw = self.settings.to_dict()
        raw["endpoints"]["fixture"]["seed_supported"] = False
        settings = Settings.from_dict(raw)
        self.fixture.status = 302
        with self.assertRaises(EndpointFailure) as caught:
            RoutedTransport(settings, lambda e: None).complete(settings.experiment.agents[0], "dialogue", [{"role": "user", "content": [{"type": "text", "text": "test"}]}])
        self.assertEqual(caught.exception.kind, "http_302")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(self.fixture.requests), 1)
        self.assertNotIn("seed", self.fixture.requests[0])

    def test_bad_choice_counts_as_wrong_without_retry_or_denominator_changes(self):
        self.fixture.answer = "I think 1"
        with tempfile.TemporaryDirectory() as temp:
            path = run_experiment(self.settings, temp)
            points = json.loads((path / "evaluations.json").read_text())
            self.assertTrue(all(p["n"] == 4 and p["hits"] == 0 and p["invalid_answers"] == 4 for p in points))
            self.assertEqual(len(self.fixture.requests), self.settings.experiment.request_upper_bound())

    def test_smoke_has_only_four_calls_and_does_not_claim_ability_or_gpu_verification(self):
        settings = replace(self.settings, experiment=replace(self.settings.experiment, max_requests=4))
        with tempfile.TemporaryDirectory() as temp:
            path = smoke(settings, temp)
            report = json.loads((path / "smoke.json").read_text())
            self.assertEqual(len(self.fixture.requests), 4)
            self.assertIsNone(report["comprehension_score"])
            self.assertFalse(report["gpu_compatibility_verified"])


class OfflineSettingsTests(unittest.TestCase):
    def test_mock_completes_and_failure_keeps_partial_records(self):
        settings = mock_settings()
        with tempfile.TemporaryDirectory() as temp:
            path = run_experiment(settings, temp)
            self.assertEqual(json.loads((path / "summary.json").read_text())["status"], "completed")
            raw = settings.to_dict()
            raw["endpoints"]["fixture"]["mock_error"] = "timeout"
            with self.assertRaises(RunFailure) as caught:
                run_experiment(Settings.from_dict(raw), temp)
            summary = json.loads((caught.exception.run_path / "summary.json").read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["error_kind"], "timeout")
            self.assertTrue(summary["retryable"])
            self.assertTrue((caught.exception.run_path / "events.jsonl").exists())

    def test_environment_is_data_existing_values_win_and_no_key_value_is_resolved(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"MODEL_ID": "existing"}, clear=True):
            path = Path(temp) / "example.env"
            path.write_text("MODEL_ID=file\nSERVER_URL=http://127.0.0.1:8001/v1\nLITERAL=$(touch NEVER_EXECUTE)\nKEY_VALUE=private\n")
            load_env(path)
            self.assertEqual(os.environ["MODEL_ID"], "existing")
            self.assertEqual(os.environ["LITERAL"], "$(touch NEVER_EXECUTE)")
            raw = mock_settings().to_dict()
            raw["endpoints"]["fixture"] = {"base_url": "${SERVER_URL}", "model": "${MODEL_ID}", "api_key_env": "KEY_VALUE"}
            settings = Settings.from_dict(raw)
            self.assertEqual(settings.endpoints["fixture"].model, "existing")
            self.assertNotIn("private", json.dumps(settings.to_dict()))

    def test_raw_keys_unknown_settings_and_implicit_remote_endpoints_are_rejected(self):
        for override in ({"api_key": "never-print-me"}, {"base_url": "https://example.org/v1"}, {"seed_supported": "yes"}):
            raw = mock_settings().to_dict()
            raw["endpoints"]["fixture"] = {"model": "model", "base_url": "http://127.0.0.1:8001/v1", **override}
            with self.subTest(override=override), self.assertRaises(ValueError) as caught:
                Settings.from_dict(raw)
            self.assertNotIn("never-print-me", str(caught.exception))

    def test_authenticated_remote_http_is_rejected_while_https_and_loopback_work(self):
        for url, allowed in (("http://10.0.0.20:8001/v1", False), ("https://10.0.0.20/v1", True),
                             ("http://127.0.0.1:8001/v1", True), ("http://[::1]:8001/v1", True),
                             ("http://localhost:8001/v1", True)):
            raw = mock_settings().to_dict()
            raw["experiment"]["allow_remote"] = True
            raw["endpoints"]["fixture"] = {"model": "model", "base_url": url, "api_key_env": "TEST_KEY"}
            with self.subTest(url=url):
                if allowed:
                    Settings.from_dict(raw)
                else:
                    with self.assertRaisesRegex(ValueError, "require HTTPS"):
                        Settings.from_dict(raw)

    def test_timeout_or_generation_changes_do_not_change_model_identity(self):
        raw = mock_settings().to_dict()
        raw["endpoints"]["fixture"] = {"model": "same-model", "base_url": "http://127.0.0.1:8001/v1", "declared_revision": "rev1"}
        raw["endpoints"]["evaluate"] = {**raw["endpoints"]["fixture"], "base_url": "http://127.0.0.1:8001/v1/",
                                         "timeout_seconds": 300, "temperature": 1, "max_tokens": 256}
        raw["routes"]["A"]["evaluation"] = "evaluate"
        settings = Settings.from_dict(raw)
        self.assertFalse(settings.external_evaluator)
        self.assertEqual(settings.endpoints["evaluate"].timeout_seconds, 300)
        for key, value in (("model", "another-model"), ("declared_revision", "rev2"),
                           ("base_url", "http://127.0.0.1:8002/v1")):
            changed = copy.deepcopy(raw)
            changed["endpoints"]["evaluate"][key] = value
            self.assertTrue(Settings.from_dict(changed).external_evaluator)

    def test_credential_environment_references_are_rejected_without_echoing_values(self):
        marker = "private-env-marker-do-not-persist"
        with patch.dict(os.environ, {"API_TOKEN": marker, "UNUSUAL_AUTH_VALUE": marker}, clear=True):
            for variable in ("API_TOKEN", "UNUSUAL_AUTH_VALUE"):
                raw = mock_settings().to_dict()
                raw["endpoints"]["fixture"] = {"model": "${" + variable + "}",
                    "base_url": "http://127.0.0.1:8001/v1", "api_key_env": "UNUSUAL_AUTH_VALUE"}
                with self.subTest(variable=variable), self.assertRaises(ValueError) as caught:
                    Settings.from_dict(raw)
                self.assertNotIn(marker, str(caught.exception))

    def test_interpolation_is_limited_to_typed_non_secret_endpoint_fields(self):
        with patch.dict(os.environ, {"MODEL_ID": "safe-model", "HOME": "/private/home", "SECRET_TIMEOUT": "120"}, clear=True):
            cases = []
            raw = mock_settings().to_dict()
            raw["experiment"]["agents"][0]["initialization_note"] = "${MODEL_ID}"
            cases.append(raw)
            for field, value in (("model", "${HOME}"), ("model", "prefix-${MODEL_ID}"),
                                 ("timeout_seconds", "${SECRET_TIMEOUT}")):
                raw = mock_settings().to_dict()
                raw["endpoints"]["fixture"][field] = value
                cases.append(raw)
            for raw in cases:
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    Settings.from_dict(raw)

    def test_literal_secret_aliases_and_late_environment_changes_fail_before_output(self):
        marker = "private-env-marker-do-not-persist"
        with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory() as temp:
            raw = mock_settings().to_dict()
            raw["endpoints"]["fixture"] = {"model": marker, "base_url": "http://127.0.0.1:8001/v1",
                                            "api_key_env": "UNUSUAL_AUTH_VALUE"}
            settings = Settings.from_dict(raw)
            os.environ["UNUSUAL_AUTH_VALUE"] = marker
            output = Path(temp) / "must-not-exist"
            with self.assertRaisesRegex(ValueError, "Sensitive environment") as caught:
                run_experiment(settings, output)
            self.assertNotIn(marker, str(caught.exception))
            self.assertFalse(output.exists())
            for field, value in (("model", marker), ("model", "prefix-" + marker),
                                 ("base_url", "http://127.0.0.1:8001/" + marker.replace("p", "%70"))):
                candidate = copy.deepcopy(raw)
                candidate["endpoints"]["fixture"]["model"] = "safe-model"
                candidate["endpoints"]["fixture"][field] = value
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Sensitive environment"):
                    Settings.from_dict(candidate)

    def test_docker_auth_config_aliases_are_rejected_but_non_secret_revision_persists(self):
        credential = json.dumps({"auths": {"registry.example": {"auth": "synthetic-registry-credential"}}})
        with patch.dict(os.environ, {"DOCKER_AUTH_CONFIG": credential, "ENDPOINT_REVISION": credential}, clear=True):
            for revision in ("${ENDPOINT_REVISION}", credential):
                raw = mock_settings().to_dict()
                raw["endpoints"]["fixture"]["declared_revision"] = revision
                with self.subTest(revision_source=revision == credential), self.assertRaisesRegex(ValueError, "Sensitive environment") as caught:
                    Settings.from_dict(raw)
                self.assertNotIn(credential, str(caught.exception))
            os.environ["ENDPOINT_REVISION"] = "non-secret-weights-r1"
            raw = mock_settings().to_dict()
            raw["endpoints"]["fixture"]["declared_revision"] = "${ENDPOINT_REVISION}"
            settings = Settings.from_dict(raw)
            with tempfile.TemporaryDirectory() as temp:
                path = run_experiment(settings, temp)
                saved = json.loads((path / "runtime.json").read_text())
                self.assertEqual(saved["settings"]["endpoints"]["fixture"]["declared_revision"], "non-secret-weights-r1")
                self.assertNotIn(credential, "".join(p.read_text() for p in path.iterdir() if p.is_file()))

    def test_short_credentials_are_blocked_at_boundaries_and_url_segments(self):
        short = "a7B9x2"
        with patch.dict(os.environ, {"SHORT_API_KEY": short}, clear=True):
            for suffix in ("/v1/" + short, "/v1/%61%37%42%39%78%32", "/v1/" + short + "/next"):
                raw = mock_settings().to_dict()
                raw["endpoints"]["fixture"] = {"model": "safe-model", "base_url": "http://127.0.0.1:8001" + suffix,
                                                "api_key_env": "SHORT_API_KEY"}
                with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "Sensitive environment"):
                    Settings.from_dict(raw)
            for suffix in ("/v1/unrelated", "/v1/" + short + "unrelated"):
                raw = mock_settings().to_dict()
                raw["endpoints"]["fixture"] = {"model": "safe-model", "base_url": "http://127.0.0.1:8001" + suffix,
                                                "api_key_env": "SHORT_API_KEY"}
                self.assertEqual(Settings.from_dict(raw).to_dict()["endpoints"]["fixture"]["base_url"],
                                 "http://127.0.0.1:8001" + suffix)


if __name__ == "__main__":
    unittest.main()
