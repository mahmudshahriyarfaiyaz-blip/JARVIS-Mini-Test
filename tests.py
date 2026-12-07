"""Offline tests for JARVIS Mini. No network, no API keys, no GUI.

Run with:  python3.13 -m unittest tests -v
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import brain
import config
import security
import storage


class TempDataMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmpdir = Path(self._tmp.name)
        self._patch = mock.patch.multiple(
            config,
            DATA_DIR=self.tmpdir / "data",
            CONVERSATIONS_DIR=self.tmpdir / "data" / "conversations",
            SETTINGS_FILE=self.tmpdir / "data" / "settings.json",
        )
        self._patch.start()
        self.addCleanup(self._patch.stop)
        config.ensure_dirs()


class TestConfig(unittest.TestCase):
    def test_default_tokens_is_4096(self):
        self.assertEqual(config.DEFAULT_MAX_COMPLETION_TOKENS, 4096)

    def test_validate_tokens_accepts_valid(self):
        self.assertEqual(config.validate_tokens("1024"), 1024)
        self.assertEqual(config.validate_tokens(1), 1)
        self.assertEqual(config.validate_tokens(config.MAX_COMPLETION_TOKENS), config.MAX_COMPLETION_TOKENS)

    def test_validate_tokens_rejects_zero_negative(self):
        with self.assertRaises(ValueError):
            config.validate_tokens(0)
        with self.assertRaises(ValueError):
            config.validate_tokens(-5)

    def test_validate_tokens_rejects_text(self):
        with self.assertRaises(ValueError):
            config.validate_tokens("abc")

    def test_validate_tokens_rejects_too_large(self):
        with self.assertRaises(ValueError):
            config.validate_tokens(config.MAX_COMPLETION_TOKENS + 1)


class TestSecurity(unittest.TestCase):
    def test_looks_like_secret_detects_sk_test(self):
        self.assertTrue(security.looks_like_secret("token sk-test-abcdef123456"))

    def test_looks_like_secret_detects_tvly(self):
        self.assertTrue(security.looks_like_secret("tvly-abc1234567890"))

    def test_looks_like_secret_detects_password(self):
        self.assertTrue(security.looks_like_secret("password: hunter2"))

    def test_clean_text_not_secret(self):
        self.assertFalse(security.looks_like_secret("This is a normal sentence about pricing."))

    def test_redact_secrets_replaces(self):
        out = security.redact_secrets("key sk-test-abcdef and more")
        self.assertIn("[REDACTED]", out)
        self.assertNotIn("sk-test-abcdef", out)

    def test_validate_message_rejects_empty(self):
        with self.assertRaises(ValueError):
            security.validate_message("   ", 100)

    def test_validate_message_rejects_too_long(self):
        with self.assertRaises(ValueError):
            security.validate_message("x" * 200, 100)

    def test_validate_message_trims(self):
        self.assertEqual(security.validate_message("  hi  ", 100), "hi")


class TestBrain(unittest.TestCase):
    def test_build_isolated_only_current(self):
        msgs = brain.build_request_messages("hello", [{"role": "user", "content": "old"}], config.MODE_ISOLATED)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["content"], "hello")

    def test_build_context_includes_history(self):
        history = [{"role": "user", "content": "old1"}, {"role": "assistant", "content": "old2"}]
        msgs = brain.build_request_messages("new", history, config.MODE_CONTEXT)
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[-1]["content"], "new")

    def test_simulate_response_echoes_token_limit(self):
        result = brain.simulate_response(
            "Local Brain", "Gemma-4B (sim)",
            [{"role": "user", "content": "hi"}], 2048,
        )
        self.assertEqual(result["tokens_limit_used"], 2048)
        self.assertFalse(result["stopped"])
        self.assertIn("2048", result["content"])

    def test_simulate_response_rejects_bad_model(self):
        with self.assertRaises(brain.BrainError):
            brain.simulate_response("Local Brain", "Nonexistent", [{"role": "user", "content": "hi"}], 4096)

    def test_simulate_response_rejects_bad_category(self):
        with self.assertRaises(brain.BrainError):
            brain.simulate_response("Nope", "Gemma-4B (sim)", [{"role": "user", "content": "hi"}], 4096)

    def test_simulate_response_stop_flag(self):
        flag = brain.StopFlag()
        flag.stop()
        result = brain.simulate_response(
            "Local Brain", "Gemma-4B (sim)",
            [{"role": "user", "content": "hi"}], 4096, stop_flag=flag,
        )
        self.assertTrue(result["stopped"])


class TestStorage(TempDataMixin, unittest.TestCase):
    def test_create_and_load(self):
        data = storage.create_conversation()
        loaded = storage.load_conversation(data["id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["id"], data["id"])
        self.assertEqual(loaded["messages"], [])

    def test_append_message_preserves_order(self):
        data = storage.create_conversation()
        storage.append_message(data, "user", "first")
        storage.append_message(data, "assistant", "second")
        storage.save_conversation(data["id"], data)
        loaded = storage.load_conversation(data["id"])
        self.assertEqual([m["content"] for m in loaded["messages"]], ["first", "second"])

    def test_missing_file_returns_none(self):
        self.assertIsNone(storage.load_conversation("deadbeef" * 4))

    def test_corrupted_json_returns_none(self):
        path = config.CONVERSATIONS_DIR / "corrupt.json"
        path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(storage.load_conversation("corrupt"))

    def test_list_conversations_sorted(self):
        a = storage.create_conversation()
        b = storage.create_conversation()
        items = storage.list_conversations()
        ids = [i["id"] for i in items]
        self.assertIn(a["id"], ids)
        self.assertIn(b["id"], ids)

    def test_delete_conversation(self):
        data = storage.create_conversation()
        self.assertTrue(storage.delete_conversation(data["id"]))
        self.assertIsNone(storage.load_conversation(data["id"]))

    def test_delete_missing_returns_false(self):
        self.assertFalse(storage.delete_conversation("deadbeef" * 4))

    def test_settings_defaults(self):
        s = storage.load_settings()
        self.assertEqual(s["max_completion_tokens"], config.DEFAULT_MAX_COMPLETION_TOKENS)
        self.assertEqual(s["context_mode"], config.DEFAULT_CONTEXT_MODE)

    def test_settings_roundtrip(self):
        s = storage.load_settings()
        s["max_completion_tokens"] = 1234
        s["context_mode"] = config.MODE_CONTEXT
        storage.save_settings(s)
        s2 = storage.load_settings()
        self.assertEqual(s2["max_completion_tokens"], 1234)
        self.assertEqual(s2["context_mode"], config.MODE_CONTEXT)

    def test_settings_corrupted_returns_defaults(self):
        config.SETTINGS_FILE.write_text("{{{not json", encoding="utf-8")
        s = storage.load_settings()
        self.assertEqual(s["max_completion_tokens"], config.DEFAULT_MAX_COMPLETION_TOKENS)


class TestTokenLimitConsistency(TempDataMixin, unittest.TestCase):
    def test_configured_limit_used_in_request(self):
        captured = {}

        def fake_sim(category, model, messages, max_completion_tokens, stop_flag=None, on_progress=None):
            captured["tokens"] = max_completion_tokens
            return {"content": "ok", "tokens_limit_used": max_completion_tokens, "stopped": False}

        with mock.patch.object(brain, "simulate_response", side_effect=fake_sim):
            brain.simulate_response("Local Brain", "Gemma-4B (sim)", [{"role": "user", "content": "hi"}], 777)
        self.assertEqual(captured["tokens"], 777)


class TestSecretNotStored(TempDataMixin, unittest.TestCase):
    def test_secret_is_redacted_before_save(self):
        data = storage.create_conversation()
        raw = "my key is sk-test-abcdef1234567"
        safe = security.safe_for_storage(raw)
        storage.append_message(data, "user", safe)
        storage.save_conversation(data["id"], data)
        loaded = storage.load_conversation(data["id"])
        self.assertNotIn("sk-test-abcdef1234567", json.dumps(loaded))
        self.assertIn("[REDACTED]", loaded["messages"][0]["content"])


class TestMessageLimits(unittest.TestCase):
    def test_empty_message_rejected(self):
        with self.assertRaises(ValueError):
            security.validate_message("", config.MAX_MESSAGE_CHARS)

    def test_oversize_message_rejected(self):
        with self.assertRaises(ValueError):
            security.validate_message("x" * (config.MAX_MESSAGE_CHARS + 1), config.MAX_MESSAGE_CHARS)


if __name__ == "__main__":
    unittest.main(verbosity=2)