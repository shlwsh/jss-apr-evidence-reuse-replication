import unittest

from experiments.runner.native_execution import is_transient_model_error


class TransientModelErrorTests(unittest.TestCase):
    def test_connection_failures_are_transient(self):
        for message in ("litellm.InternalServerError: DeepseekException - peer closed connection without sending complete message body (incomplete chunked read)",
                        "Connection reset by peer",
                        "Request timed out",
                        "rate limit exceeded"):
            self.assertTrue(is_transient_model_error(Exception(message)), message)

    def test_deterministic_failures_are_not_transient(self):
        for name in ("AuthenticationError", "PermissionDeniedError", "BadRequestError"):
            self.assertFalse(is_transient_model_error(type(name, (Exception,), {})("invalid api key")))

    def test_unknown_error_is_not_transient(self):
        self.assertFalse(is_transient_model_error(ValueError("unexpected payload shape")))


if __name__ == "__main__":
    unittest.main()
