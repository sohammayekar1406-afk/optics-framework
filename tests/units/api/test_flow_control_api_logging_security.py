"""
Security tests for API logging redaction in FlowControl.

Verifies that sensitive data (passwords, tokens, API keys) are masked in:
1. api_details.log files
2. api_details.har files

Tests both request and response logging with fail-closed behavior.
"""

import json
import pytest
import tempfile
import os
from unittest.mock import Mock, patch
from optics_framework.api.flow_control import FlowControl
from datetime import datetime


@pytest.fixture
def flow_control():
    """Create a FlowControl instance for testing."""
    mock_session = Mock()
    mock_session.config_handler = Mock()
    mock_session.config_handler.config.execution_output_path = None
    keyword_map = {}
    return FlowControl(session=mock_session, keyword_map=keyword_map)


@pytest.fixture
def mock_response():
    """Create a mock response object."""
    response = Mock()
    response.status_code = 200
    response.reason = "OK"
    response.headers = {"Content-Type": "application/json"}
    response.content = b'{"result": "success"}'
    response.text = '{"result": "success"}'
    response.elapsed = Mock()
    response.elapsed.total_seconds.return_value = 0.123

    def json_side_effect():
        return {"result": "success"}

    response.json = Mock(side_effect=json_side_effect)
    return response


class TestUrlMasking:
    """Test URL masking for query parameters and fragments."""

    def test_query_parameter_masking(self, flow_control):
        """Mask sensitive query parameters."""
        url = "https://api.example.com/endpoint?username=john&password=secret123&token=abc456"
        masked = flow_control._mask_url(url)

        assert "secret123" not in masked
        assert "abc456" not in masked
        assert "username=john" in masked  # Non-sensitive param preserved
        assert "password=" in masked
        assert "token=" in masked

    def test_url_fragment_masking(self, flow_control):
        """Mask sensitive URL fragments."""
        url = "https://api.example.com/page#access_token=secret123&state=xyz"
        masked = flow_control._mask_url(url)

        assert "secret123" not in masked
        assert "access_token=" in masked
        assert "***REDACTED***" in masked
        assert "state=xyz" in masked  # Non-sensitive fragment preserved

    def test_url_password_masking(self, flow_control):
        """Mask URL embedded passwords."""
        url = "https://user:password123@api.example.com/endpoint"
        masked = flow_control._mask_url(url)

        assert "password123" not in masked
        assert "****" in masked

    def test_empty_url(self, flow_control):
        """Handle empty URL gracefully."""
        assert flow_control._mask_url("") == ""
        assert flow_control._mask_url(None) is None


class TestRequestBodyMasking:
    """Test request body masking with fail-closed behavior."""

    def test_dict_body_masking(self, flow_control):
        """Mask sensitive keys in dict body."""
        body = {
            "username": "john",
            "password": "secret123",
            "api_key": "token456",
            "data": "normal"
        }
        masked_body, original_size = flow_control._mask_request_body(body)

        assert masked_body["username"] == "john"
        assert masked_body["password"] == "****"
        assert masked_body["api_key"] == "****"
        assert masked_body["data"] == "normal"
        assert original_size == len(json.dumps(body).encode("utf-8"))

    def test_nested_dict_masking(self, flow_control):
        """Mask nested sensitive data."""
        body = {
            "user": {
                "name": "john",
                "credentials": {
                    "password": "secret123",
                    "token": "abc456"
                }
            }
        }
        masked_body, _ = flow_control._mask_request_body(body)

        assert masked_body["user"]["name"] == "john"
        assert masked_body["user"]["credentials"]["password"] == "****"
        assert masked_body["user"]["credentials"]["token"] == "****"

    def test_list_body_masking(self, flow_control):
        """Mask sensitive data in list body."""
        body = [
            {"username": "user1", "password": "pass1"},
            {"username": "user2", "password": "pass2"}
        ]
        masked_body, original_size = flow_control._mask_request_body(body)

        assert masked_body[0]["username"] == "user1"
        assert masked_body[0]["password"] == "****"
        assert masked_body[1]["password"] == "****"
        assert original_size == len(json.dumps(body).encode("utf-8"))

    def test_json_string_body_masking(self, flow_control):
        """Parse and mask JSON string body."""
        body = '{"username": "john", "password": "secret123"}'
        masked_body, original_size = flow_control._mask_request_body(body)

        # Should be a JSON string
        parsed = json.loads(masked_body)
        assert parsed["username"] == "john"
        assert parsed["password"] == "****"
        assert original_size == len(body.encode("utf-8"))

    def test_non_json_string_body_fail_closed(self, flow_control):
        """Fail closed for non-JSON string body."""
        body = "This is plain text with password=secret123"
        masked_body, original_size = flow_control._mask_request_body(body)

        assert masked_body == "[REDACTED: non-JSON string content]"
        assert "secret123" not in str(masked_body)
        assert original_size == len(body.encode("utf-8"))

    def test_none_body(self, flow_control):
        """Handle None body."""
        masked_body, original_size = flow_control._mask_request_body(None)
        assert masked_body is None
        assert original_size == 0


class TestResponseBodyMasking:
    """Test response body masking with fail-closed behavior."""

    def test_dict_response_masking(self, flow_control):
        """Mask sensitive keys in dict response."""
        response_body = {
            "user": "john",
            "access_token": "secret123",
            "data": "normal"
        }
        masked = flow_control._mask_response_body(response_body, "application/json")

        assert masked["user"] == "john"
        assert masked["access_token"] == "****"
        assert masked["data"] == "normal"

    def test_json_string_response_masking(self, flow_control):
        """Parse and mask JSON string response."""
        response_body = '{"user": "john", "api_key": "secret123"}'
        masked = flow_control._mask_response_body(response_body, "application/json")

        parsed = json.loads(masked)
        assert parsed["user"] == "john"
        assert parsed["api_key"] == "****"

    def test_html_response_fail_closed(self, flow_control):
        """Fail closed for HTML response."""
        response_body = "<html><body>password=secret123</body></html>"
        content_type = "text/html; charset=utf-8"
        masked = flow_control._mask_response_body(response_body, content_type)

        assert "secret123" not in masked
        assert "[REDACTED:" in masked
        assert "text/html" in masked
        assert "bytes]" in masked

    def test_xml_response_fail_closed(self, flow_control):
        """Fail closed for XML response."""
        response_body = "<root><password>secret123</password></root>"
        content_type = "application/xml"
        masked = flow_control._mask_response_body(response_body, content_type)

        assert "secret123" not in masked
        assert "[REDACTED:" in masked
        assert "xml" in masked

    def test_plain_text_response_fail_closed(self, flow_control):
        """Fail closed for plain text response."""
        response_body = "token=secret123"
        content_type = "text/plain"
        masked = flow_control._mask_response_body(response_body, content_type)

        assert "secret123" not in masked
        assert "[REDACTED:" in masked

    def test_non_json_string_fail_closed(self, flow_control):
        """Fail closed for non-JSON string with JSON content type."""
        response_body = "Invalid JSON { password: secret123"
        masked = flow_control._mask_response_body(response_body, "application/json")

        assert masked == "[REDACTED: non-JSON string content]"
        assert "secret123" not in masked

    def test_none_response(self, flow_control):
        """Handle None response."""
        masked = flow_control._mask_response_body(None, "application/json")
        assert masked is None


class TestHeaderMasking:
    """Test header masking in HAR name-value lists."""

    def test_authorization_header_masking(self, flow_control):
        """Mask Authorization header (case-insensitive)."""
        headers = [
            {"name": "Authorization", "value": "Bearer secret123"},
            {"name": "authorization", "value": "Bearer token456"},
            {"name": "AUTHORIZATION", "value": "Basic abc123"}
        ]
        masked = flow_control._mask_har_name_value_list(headers)

        for header in masked:
            assert header["value"] == "***REDACTED***"

    def test_cookie_header_masking(self, flow_control):
        """Mask Cookie header (case-insensitive)."""
        headers = [
            {"name": "Cookie", "value": "session=abc123"},
            {"name": "cookie", "value": "auth=xyz789"}
        ]
        masked = flow_control._mask_har_name_value_list(headers)

        for header in masked:
            assert header["value"] == "***REDACTED***"

    def test_set_cookie_response_header_masking(self, flow_control):
        """Mask Set-Cookie in response headers."""
        headers = [
            {"name": "Set-Cookie", "value": "session=abc123; HttpOnly"},
            {"name": "set-cookie", "value": "auth=xyz789; Secure"}
        ]
        masked = flow_control._mask_har_name_value_list(headers, is_response=True)

        for header in masked:
            assert header["value"] == "***REDACTED***"

    def test_www_authenticate_header_masking(self, flow_control):
        """Mask WWW-Authenticate header."""
        headers = [
            {"name": "WWW-Authenticate", "value": "Bearer realm=example"},
            {"name": "www-authenticate", "value": "Basic realm=test"}
        ]
        masked = flow_control._mask_har_name_value_list(headers, is_response=True)

        for header in masked:
            assert header["value"] == "***REDACTED***"

    def test_location_header_url_masking(self, flow_control):
        """Mask sensitive params in Location header, preserve URL."""
        headers = [
            {"name": "Location", "value": "https://example.com/redirect?token=secret123&state=xyz"},
            {"name": "location", "value": "https://example.com/page#access_token=abc456"}
        ]
        masked = flow_control._mask_har_name_value_list(headers, is_response=True)

        # URL structure preserved, but secrets masked
        assert "example.com" in masked[0]["value"]
        assert "secret123" not in masked[0]["value"]
        assert "abc456" not in masked[1]["value"]

    def test_generic_secret_name_header_masking(self, flow_control):
        """Mask headers with secret-like names."""
        headers = [
            {"name": "X-API-Key", "value": "secret123"},
            {"name": "X-Auth-Token", "value": "token456"},
            {"name": "X-Password", "value": "pass789"}
        ]
        masked = flow_control._mask_har_name_value_list(headers)

        for header in masked:
            assert header["value"] == "***REDACTED***"

    def test_non_sensitive_headers_preserved(self, flow_control):
        """Non-sensitive headers preserved."""
        headers = [
            {"name": "Content-Type", "value": "application/json"},
            {"name": "User-Agent", "value": "TestClient/1.0"},
            {"name": "Accept", "value": "*/*"}
        ]
        masked = flow_control._mask_har_name_value_list(headers)

        for original, masked_item in zip(headers, masked):
            assert masked_item["name"] == original["name"]
            assert masked_item["value"] == original["value"]


class TestApiLogFileIntegration:
    """Integration tests for _write_api_log with actual file writing."""

    def test_api_log_no_credentials_leaked(self, flow_control, mock_response):
        """Verify no credentials appear in api_details.log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            # Request with sensitive data
            url = "https://api.example.com/login?api_key=SECRET_KEY_123"
            headers = {
                "Authorization": "Bearer SECRET_TOKEN_456",
                "Cookie": "session=SECRET_SESSION_789",
                "Content-Type": "application/json"
            }
            body = {
                "username": "john",
                "password": "SECRET_PASS_111",
                "token": "SECRET_TOKEN_222"
            }

            # Mock response with sensitive data
            mock_response.text = '{"access_token": "SECRET_RESPONSE_333", "user": "john"}'
            mock_response.json = Mock(return_value={
                "access_token": "SECRET_RESPONSE_333",
                "user": "john"
            })

            # Write log
            flow_control._write_api_log(log_file, "POST", url, headers, body, mock_response)

            # Read and verify
            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Verify ALL secrets are masked
            assert "SECRET_KEY_123" not in content
            assert "SECRET_TOKEN_456" not in content
            assert "SECRET_SESSION_789" not in content
            assert "SECRET_PASS_111" not in content
            assert "SECRET_TOKEN_222" not in content
            assert "SECRET_RESPONSE_333" not in content

            # Verify redaction markers present
            assert "***REDACTED***" in content or "****" in content

            # Verify non-sensitive data preserved
            assert "john" in content
            assert "POST" in content

    def test_api_log_url_fragment_masking(self, flow_control, mock_response):
        """Verify URL fragments are masked in log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            url = "https://api.example.com/page#access_token=SECRET_FRAG_123&state=xyz"
            headers = {"Content-Type": "application/json"}
            body = None

            flow_control._write_api_log(log_file, "GET", url, headers, body, mock_response)

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "SECRET_FRAG_123" not in content
            assert "access_token=" in content
            assert "state=xyz" in content


class TestHarFileIntegration:
    """Integration tests for _write_api_har with actual file writing."""

    def test_har_no_credentials_leaked(self, flow_control, mock_response):
        """Verify no credentials appear in api_details.har."""
        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            # Initialize HAR file
            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            # Request with sensitive data
            url = "https://api.example.com/login?password=SECRET_QP_123&user=john"
            headers = {
                "Authorization": "Bearer SECRET_AUTH_456",
                "Cookie": "session=SECRET_COOKIE_789",
                "Content-Type": "application/json"
            }
            body = {
                "username": "john",
                "password": "SECRET_BODY_111",
                "api_key": "SECRET_KEY_222"
            }

            # Mock response with sensitive headers
            mock_response.headers = {
                "Content-Type": "application/json",
                "Set-Cookie": "auth=SECRET_SET_COOKIE_333",
                "Location": "https://example.com/redirect?token=SECRET_LOC_444"
            }
            mock_response.text = '{"access_token": "SECRET_RESP_555", "data": "public"}'
            mock_response.json = Mock(return_value={
                "access_token": "SECRET_RESP_555",
                "data": "public"
            })

            start_time = datetime.now()

            # Write HAR entry
            flow_control._write_api_har(
                har_file,
                start_time,
                100.5,
                "POST",
                url,
                headers,
                body,
                mock_response
            )

            # Read and verify
            with open(har_file, "rb") as f:
                content = f.read().decode("utf-8")

            # Verify ALL secrets are masked
            assert "SECRET_QP_123" not in content
            assert "SECRET_AUTH_456" not in content
            assert "SECRET_COOKIE_789" not in content
            assert "SECRET_BODY_111" not in content
            assert "SECRET_KEY_222" not in content
            assert "SECRET_SET_COOKIE_333" not in content
            assert "SECRET_LOC_444" not in content
            assert "SECRET_RESP_555" not in content

            # Verify redaction markers present
            assert "***REDACTED***" in content or "****" in content

            # Verify non-sensitive data preserved
            assert "john" in content
            assert "public" in content
            assert "POST" in content

    def test_har_size_preservation(self, flow_control, mock_response):
        """Verify original sizes are preserved in HAR after masking."""
        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            # Request body with known size
            body = {"username": "john", "password": "secret123"}
            original_body_size = len(json.dumps(body).encode("utf-8"))

            # Response with known size
            mock_response.content = b'{"token": "secret456", "user": "john"}'
            original_response_size = len(mock_response.content)

            start_time = datetime.now()

            flow_control._write_api_har(
                har_file,
                start_time,
                100.5,
                "POST",
                "https://api.example.com/login",
                {"Content-Type": "application/json"},
                body,
                mock_response
            )

            # Read HAR and parse entry
            with open(har_file, "rb") as f:
                content = f.read().decode("utf-8")

            # Extract the JSON entry (between header and trailer)
            har_entry_line = content.split("\n")[1]  # Second line contains the entry
            har_entry = json.loads(har_entry_line.rstrip(","))

            # Verify sizes match ORIGINAL data, not masked data
            assert har_entry["request"]["bodySize"] == original_body_size
            assert har_entry["response"]["bodySize"] == original_response_size
            assert har_entry["response"]["content"]["size"] == original_response_size

    def test_har_query_string_masking(self, flow_control, mock_response):
        """Verify query string parameters are masked in HAR."""
        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            url = "https://api.example.com/endpoint?user=john&api_key=SECRET_KEY&token=SECRET_TOKEN"

            start_time = datetime.now()

            flow_control._write_api_har(
                har_file,
                start_time,
                50.0,
                "GET",
                url,
                {"Content-Type": "application/json"},
                None,
                mock_response
            )

            with open(har_file, "rb") as f:
                content = f.read().decode("utf-8")

            # Verify secrets not in queryString array
            assert "SECRET_KEY" not in content
            assert "SECRET_TOKEN" not in content

            # Verify queryString structure exists
            assert '"queryString"' in content


class TestFailClosedBehavior:
    """Test fail-closed behavior for unparseable content."""

    def test_malformed_json_string_body(self, flow_control):
        """Malformed JSON string body fails closed."""
        body = '{"invalid": json, missing quotes}'
        masked_body, _ = flow_control._mask_request_body(body)

        assert masked_body == "[REDACTED: non-JSON string content]"

    def test_html_response_body(self, flow_control):
        """HTML response body fails closed."""
        response_body = "<html><script>var token='secret123'</script></html>"
        masked = flow_control._mask_response_body(response_body, "text/html")

        assert "secret123" not in masked
        assert "[REDACTED:" in masked

    def test_binary_like_content(self, flow_control):
        """Non-string, non-dict content fails closed."""
        body = bytes([0x00, 0x01, 0x02])
        masked_body, _ = flow_control._mask_request_body(body)

        assert "[REDACTED:" in str(masked_body)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_body(self, flow_control):
        """Empty body handled correctly."""
        masked_body, size = flow_control._mask_request_body("")
        assert masked_body == "[REDACTED: non-JSON string content]"
        assert size == 0

    def test_empty_headers_list(self, flow_control):
        """Empty headers list handled correctly."""
        masked = flow_control._mask_har_name_value_list([])
        assert masked == []

    def test_case_variations_in_secret_names(self, flow_control):
        """Secret detection works with standard case variations."""
        body = {
            "PASSWORD": "secret1",
            "Password": "secret2",
            "password": "secret3",
            "ApiKey": "secret4",
            "api_key": "secret5"
        }
        masked_body, _ = flow_control._mask_request_body(body)

        # Standard case variations should be masked
        assert masked_body["PASSWORD"] == "****"
        assert masked_body["Password"] == "****"
        assert masked_body["password"] == "****"
        assert masked_body["ApiKey"] == "****"
        assert masked_body["api_key"] == "****"

    def test_nested_list_in_dict(self, flow_control):
        """Nested lists within dicts are masked."""
        body = {
            "users": [
                {"name": "user1", "password": "pass1"},
                {"name": "user2", "api_key": "key2"}
            ]
        }
        masked_body, _ = flow_control._mask_request_body(body)

        assert masked_body["users"][0]["password"] == "****"
        assert masked_body["users"][1]["api_key"] == "****"
        assert masked_body["users"][0]["name"] == "user1"

    def test_unicode_in_secret_values(self, flow_control):
        """Unicode characters in secret values handled correctly."""
        body = {"password": "секрет123", "username": "user"}
        masked_body, _ = flow_control._mask_request_body(body)

        assert masked_body["password"] == "****"
        assert masked_body["username"] == "user"


class TestRuntimeRegisteredSecrets:
    """Test runtime-registered secret protection in API logging."""

    @pytest.fixture(autouse=True)
    def cleanup_secrets(self):
        """Clean up registered secrets before and after each test."""
        from optics_framework.common.logging_config import use_secrets
        # Clear secrets before test
        use_secrets(set())
        yield
        # Clear secrets after test
        use_secrets(set())

    def test_runtime_secret_in_ordinary_field(self, flow_control, mock_response):
        """Runtime secret in non-secret-named request body field."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'session_token', 'RUNTIME_SECRET_TEST_001')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            url = "https://api.example.com/test"
            headers = {"Content-Type": "application/json"}
            body = {
                "user_id": "RUNTIME_SECRET_TEST_001",      # Non-secret key name
                "session_token": "RUNTIME_SECRET_TEST_001", # Secret key name
                "normal": "data"
            }

            flow_control._write_api_log(log_file, "POST", url, headers, body, mock_response)

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Critical: Runtime secret must NOT appear in log
            assert "RUNTIME_SECRET_TEST_001" not in content
            assert "normal" in content  # Non-secret data preserved

    def test_runtime_secret_in_response_body(self, flow_control):
        """Runtime secret in response body with non-secret-named field."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'access_token', 'RUNTIME_RESPONSE_SECRET_002')

        # Create mock response with secret in non-secret field
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.reason = "OK"
        mock_response.headers = {"Content-Type": "application/json"}
        response_data = {
            "customer_id": "RUNTIME_RESPONSE_SECRET_002",   # Non-secret key
            "access_token": "RUNTIME_RESPONSE_SECRET_002",  # Secret key
            "data": "public"
        }
        mock_response.content = json.dumps(response_data).encode('utf-8')
        mock_response.text = json.dumps(response_data)
        mock_response.elapsed = Mock()
        mock_response.elapsed.total_seconds.return_value = 0.123
        mock_response.json = Mock(return_value=response_data)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            flow_control._write_api_log(
                log_file, "GET", "https://api.example.com/data",
                {"Content-Type": "application/json"}, None, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Critical: Runtime secret must NOT appear in response body
            assert "RUNTIME_RESPONSE_SECRET_002" not in content
            assert "public" in content

    def test_runtime_secret_in_nested_structure(self, flow_control, mock_response):
        """Runtime secret in nested dictionary."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'token', 'NESTED_SECRET_003')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            body = {
                "data": {
                    "user": {
                        "reference": "NESTED_SECRET_003"
                    }
                }
            }

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/nested",
                {"Content-Type": "application/json"}, body, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "NESTED_SECRET_003" not in content

    def test_runtime_secret_in_list(self, flow_control, mock_response):
        """Runtime secret in list of items."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'token', 'LIST_SECRET_004')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            body = {
                "items": [
                    {"id": "LIST_SECRET_004"},
                    {"id": "normal_value"},
                    {"id": "LIST_SECRET_004"}
                ]
            }

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/list",
                {"Content-Type": "application/json"}, body, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "LIST_SECRET_004" not in content
            assert "normal_value" in content  # Non-secret preserved

    def test_runtime_secret_embedded_in_string(self, flow_control, mock_response):
        """Runtime secret embedded in larger string value."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'token', 'EMBEDDED_SECRET_005')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            body = {
                "message": "The token is EMBEDDED_SECRET_005 for reference",
                "log": "Using EMBEDDED_SECRET_005 in request"
            }

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/msg",
                {"Content-Type": "application/json"}, body, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "EMBEDDED_SECRET_005" not in content
            # Verify the structure is preserved
            assert "message" in content
            assert "log" in content

    def test_multiple_runtime_secrets(self, flow_control, mock_response):
        """Multiple registered secrets in same request."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'token1', 'MULTI_SECRET_A_006')
        register_secret(secrets, 'token2', 'MULTI_SECRET_B_006')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            body = {
                "ref1": "MULTI_SECRET_A_006",
                "ref2": "MULTI_SECRET_B_006",
                "both": "MULTI_SECRET_A_006 and MULTI_SECRET_B_006"
            }

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/multi",
                {"Content-Type": "application/json"}, body, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "MULTI_SECRET_A_006" not in content
            assert "MULTI_SECRET_B_006" not in content

    def test_runtime_secret_in_har_file(self, flow_control, mock_response):
        """Runtime secret properly masked in HAR file."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'session_token', 'HAR_SECRET_007')

        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            body = {
                "user_id": "HAR_SECRET_007",
                "session_token": "HAR_SECRET_007"
            }

            flow_control._write_api_har(
                har_file,
                datetime.now(),
                100.0,
                "POST",
                "https://api.example.com/har",
                {"Content-Type": "application/json"},
                body,
                mock_response
            )

            with open(har_file, "rb") as f:
                content = f.read().decode('utf-8')

            assert "HAR_SECRET_007" not in content

    def test_runtime_secret_with_key_based_secrets(self, flow_control, mock_response):
        """Mix of runtime-registered and key-based secrets."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'session_token', 'RUNTIME_MIX_008')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            body = {
                "password": "static_password_value",    # Key-based
                "user_id": "RUNTIME_MIX_008",           # Runtime, non-secret key
                "api_key": "static_api_key_value",     # Key-based
                "session_token": "RUNTIME_MIX_008",    # Both
                "normal": "safe_data"
            }

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/mix",
                {"Content-Type": "application/json"}, body, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read()

            # All secrets masked
            assert "static_password_value" not in content
            assert "RUNTIME_MIX_008" not in content
            assert "static_api_key_value" not in content
            # Normal value preserved
            assert "safe_data" in content

    def test_original_body_unchanged(self, flow_control, mock_response):
        """Original request body object remains unchanged after logging."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'token', 'MUTATION_TEST_009')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")

            original_body = {
                "user_id": "MUTATION_TEST_009",
                "data": "value"
            }

            # Store original values
            original_user_id = original_body["user_id"]
            original_data = original_body["data"]

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/test",
                {"Content-Type": "application/json"}, original_body, mock_response
            )

            # Verify original body unchanged
            assert original_body["user_id"] == original_user_id
            assert original_body["data"] == original_data


class TestAdversarialSecurityFixes:
    """
    Regression tests for vulnerabilities discovered in adversarial security review.

    These tests verify fixes for:
    1. Percent-encoded secrets in URLs
    2. HTTP reason phrase not masked
    3. Content-Type header value duplicated unmasked in HAR mimeType
    4. Registered secrets in non-sensitive header values
    5. Exception handler logs unmasked URL
    6. Debug logging leaks unmasked request details
    """

    @pytest.fixture(autouse=True)
    def cleanup_secrets(self):
        """Clean up secrets context before and after each test."""
        from optics_framework.common.logging_config import use_secrets
        use_secrets(set())
        yield
        use_secrets(set())

    def test_percent_encoded_url_secrets_fix(self, flow_control, mock_response):
        """
        Fix #1: Percent-encoded secrets must be masked in URLs while preserving URL structure.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'api_token', 'SECRET123')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            url = (
                "https://api.example.com/users/SECRET%31%32%33/data"
                "?user_id=SECRET%31%32%33"
                "&double=SECRET%2531%2532%2533"
                "&redirect=https%3A%2F%2Fother.example%2Fcb%3Fx%3D1"
                "&normal=hello%20world"
            )

            flow_control._write_api_log(
                log_file, "GET", url,
                {"Content-Type": "application/json"}, None, mock_response
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 50.0, "GET", url,
                {"Content-Type": "application/json"}, None, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            for content in (log_content, har_content):
                assert "SECRET%31%32%33" not in content
                assert "SECRET%2531%2532%2533" not in content
                assert "SECRET123" not in content
                assert "redirect=https%3A%2F%2Fother.example%2Fcb%3Fx%3D1" in content
                assert "normal=hello%20world" in content

            log_record = json.loads(log_content.strip())
            assert log_record["url"].startswith("https://api.example.com/users/****/data?")

            har_entry = json.loads(har_content.split("\n")[1].rstrip(","))
            query_values = {item["name"]: item["value"] for item in har_entry["request"]["queryString"]}
            assert query_values["user_id"] == "****"
            assert query_values["double"] == "****"
            assert query_values["normal"] == "hello world"

    def test_percent_encoded_in_fragments_and_location_fix(self, flow_control, mock_response):
        """
        Additional test for Fix #1: Percent-encoded secrets in URL fragments and Location redirect headers.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'access_token', 'TOKEN_ABC_789')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            url = "https://api.example.com/page#access_token=TOKEN%5FABC%5F789&trace=TOKEN%5FABC%5F789&state=ok"
            mock_response.headers = {
                "Content-Type": "application/json",
                "Location": "https://redirect.example.com/done?code=TOKEN%5FABC%5F789&state=ok",
            }
            original_location = mock_response.headers["Location"]

            flow_control._write_api_log(
                log_file, "GET", url,
                {"Content-Type": "application/json"}, None, mock_response
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 50.0, "GET", url,
                {"Content-Type": "application/json"}, None, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            assert "TOKEN%5FABC%5F789" not in log_content
            assert "TOKEN_ABC_789" not in log_content
            assert "state=ok" in log_content
            assert "TOKEN%5FABC%5F789" not in har_content
            assert "TOKEN_ABC_789" not in har_content
            assert "state=ok" in har_content
            har_entry = json.loads(har_content.split("\n")[1].rstrip(","))
            assert har_entry["response"]["redirectURL"] == "https://redirect.example.com/done?code=****&state=ok"
            assert mock_response.headers["Location"] == original_location

    def test_http_reason_phrase_masked_fix(self, flow_control):
        """
        Fix #2: HTTP reason phrase (statusText) must be masked in HAR without mutating response.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'api_key', 'SECRET_KEY_12345')

        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            original_reason = "Forbidden: Invalid token SECRET_KEY_12345"
            response = Mock()
            response.status_code = 403
            response.reason = original_reason
            response.headers = {"Content-Type": "application/json"}
            response.content = b'{"error": "forbidden"}'
            response.text = '{"error": "forbidden"}'
            response.elapsed = Mock()
            response.elapsed.total_seconds.return_value = 0.1
            response.json = Mock(return_value={"error": "forbidden"})

            flow_control._write_api_har(
                har_file, datetime.now(), 100.0, "GET",
                "https://api.example.com/data",
                {"Content-Type": "application/json"},
                None, response
            )

            with open(har_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "SECRET_KEY_12345" not in content
            har_entry = json.loads(content.split("\n")[1].rstrip(","))
            assert har_entry["response"]["statusText"] == "Forbidden: Invalid token ****"
            assert response.reason == original_reason

    def test_content_type_header_masked_in_har_fix(self, flow_control):
        """
        Fix #3: Content-Type header value must be masked in HAR mimeType and fail-closed redaction text.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'session_token', 'session_xyz123')

        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")
            log_file = os.path.join(tmpdir, "api_details.log")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            original_ct = "text/html; charset=utf-8; boundary=session_xyz123"
            response = Mock()
            response.status_code = 200
            response.reason = "OK"
            response.headers = {"Content-Type": original_ct}
            response.content = b'<html>secret</html>'
            response.text = '<html>secret</html>'
            response.elapsed = Mock()
            response.elapsed.total_seconds.return_value = 0.1
            response.json = Mock(side_effect=ValueError("Not JSON"))

            flow_control._write_api_log(
                log_file, "GET", "https://api.example.com/page",
                {"Content-Type": "application/json"}, None, response
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 100.0, "GET",
                "https://api.example.com/page",
                {"Content-Type": "application/json"},
                None, response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            assert "session_xyz123" not in log_content
            assert "session_xyz123" not in har_content
            har_entry = json.loads(har_content.split("\n")[1].rstrip(","))
            assert har_entry["response"]["content"]["mimeType"] == "text/html; charset=utf-8; boundary=****"
            assert "****" in har_entry["response"]["content"]["text"]
            assert response.headers["Content-Type"] == original_ct

    def test_non_sensitive_header_values_masked_fix(self, flow_control, mock_response):
        """
        Fix #4: Runtime-registered secrets in non-sensitive header values must be masked,
        while ordinary non-sensitive headers are preserved and originals are not mutated.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'request_token', 'req_12345_SECRET')

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            headers = {
                "Content-Type": "application/json",
                "X-Request-ID": "req_12345_SECRET",
                "X-Correlation-ID": "normal_correlation_id",
                "User-Agent": "Mozilla/5.0 (Secret: req_12345_SECRET)",
            }
            headers_snapshot = dict(headers)

            flow_control._write_api_log(
                log_file, "POST",
                "https://api.example.com/endpoint",
                headers, {"data": "test"}, mock_response
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 100.0, "POST",
                "https://api.example.com/endpoint",
                headers, {"data": "test"}, mock_response
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            assert "req_12345_SECRET" not in log_content
            assert "req_12345_SECRET" not in har_content
            assert "normal_correlation_id" in log_content
            assert "normal_correlation_id" in har_content
            assert headers == headers_snapshot

    def test_response_headers_with_secrets_fix(self, flow_control):
        """
        Additional test for Fix #4: Registered secrets in non-sensitive response header values.
        """
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, 'trace_token', 'trace_SECRET_ID_001')

        with tempfile.TemporaryDirectory() as tmpdir:
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            response = Mock()
            response.status_code = 200
            response.reason = "OK"
            response.headers = {
                "Content-Type": "application/json",
                "X-Trace-ID": "trace_SECRET_ID_001",
                "X-Server-ID": "server-123",
            }
            headers_snapshot = dict(response.headers)
            response.content = b'{"status": "ok"}'
            response.text = '{"status": "ok"}'
            response.elapsed = Mock()
            response.elapsed.total_seconds.return_value = 0.1
            response.json = Mock(return_value={"status": "ok"})

            flow_control._write_api_har(
                har_file, datetime.now(), 100.0, "GET",
                "https://api.example.com/data",
                {"Content-Type": "application/json"},
                None, response
            )

            with open(har_file, "r", encoding="utf-8") as f:
                content = f.read()

            assert "trace_SECRET_ID_001" not in content
            assert "server-123" in content
            assert response.headers == headers_snapshot

    def test_exception_handler_masks_url_fix(self, flow_control):
        """
        Fix #5: Exception handler must mask URL (including encoded secrets) in error logs and OpticsError.
        """
        from optics_framework.common.logging_config import register_secret
        from optics_framework.common.error import OpticsError
        import requests

        secrets = set()
        register_secret(secrets, 'api_key', 'REGISTERED_SECRET_XYZ')

        url = "https://api.example.com/data?user_id=REGISTERED_SECRET%5FXYZ&api_key=RAW_KEY_123&keep=ok"
        headers = {"Content-Type": "application/json"}
        exc_msg = "401 Client Error: Unauthorized for url: /data?user_id=REGISTERED_SECRET%5FXYZ&api_key=RAW_KEY_123"
        logged_errors = []

        with (
            patch('requests.request', side_effect=requests.RequestException(exc_msg)),
            patch('optics_framework.api.flow_control.internal_logger.error', side_effect=logged_errors.append),
        ):
            with pytest.raises(OpticsError) as exc_info:
                flow_control._execute_request(url, headers, None, "GET")

        err = exc_info.value
        assert len(logged_errors) == 1
        for text in (*logged_errors, err.message, str(err)):
            assert "REGISTERED_SECRET_XYZ" not in text
            assert "REGISTERED_SECRET%5FXYZ" not in text
            assert "RAW_KEY_123" not in text
        assert "keep=ok" in err.message
        assert "api_key=****" in err.message

    def test_debug_logging_masks_sensitive_data_fix(self, flow_control):
        """
        Fix #6: Debug logging must mask URL, headers, and body without mutating original request objects.
        """
        from optics_framework.common.logging_config import register_secret
        from optics_framework.common.models import (
            ApiCollection,
            ApiData,
            ApiDefinition,
            ElementData,
            RequestDefinition,
        )

        secrets = set()
        register_secret(secrets, 'token', 'DEBUG_SECRET_999')

        logged_messages = []
        flow_control.session.elements = ElementData(secrets=secrets)

        req_headers = {
            "X-API-Token": "unregistered_header_secret",
            "WWW-Authenticate": "Bearer raw_auth_challenge",
            "X-Request-ID": "DEBUG_SECRET_999",
            "X-Safe-Header": "safe_header_value",
        }
        req_body = {
            "password": "unregistered_body_password",
            "note": "DEBUG_SECRET_999",
            "data": "safe_body_value",
        }
        headers_snapshot = dict(req_headers)
        body_snapshot = dict(req_body)

        api_def = ApiDefinition(
            name="endpoint",
            endpoint="/endpoint?user_id=DEBUG_SECRET%5F999&keep=ok",
            request=RequestDefinition(
                method="POST",
                headers=req_headers,
                body=req_body,
            ),
        )
        collection = ApiCollection(
            name="test",
            base_url="https://api.example.com",
            global_headers={},
            apis={"endpoint": api_def},
        )
        flow_control.session.apis = ApiData(collections={"test": collection})

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.content = b'{}'
        mock_response.text = '{}'
        mock_response.elapsed = Mock()
        mock_response.elapsed.total_seconds.return_value = 0.1
        mock_response.json = Mock(return_value={})

        with (
            patch('optics_framework.api.flow_control.internal_logger.debug', side_effect=logged_messages.append),
            patch.object(flow_control, '_execute_request', return_value=mock_response),
        ):
            result = flow_control.invoke_api("test.endpoint")

        assert result["status_code"] == 200
        all_logs = " ".join(logged_messages)
        assert "[INVOKE_API] Prepared request details:" in all_logs
        assert "DEBUG_SECRET_999" not in all_logs
        assert "DEBUG_SECRET%5F999" not in all_logs
        assert "unregistered_header_secret" not in all_logs
        assert "raw_auth_challenge" not in all_logs
        assert "unregistered_body_password" not in all_logs
        assert "keep=ok" in all_logs
        assert "safe_header_value" in all_logs
        assert "safe_body_value" in all_logs
        assert req_headers == headers_snapshot
        assert req_body == body_snapshot

    def test_real_element_data_session_lifecycle(self, tmp_path):
        """
        Verify runtime secret registration via ElementData + use_secrets protects both log and HAR files.
        """
        from types import SimpleNamespace
        from optics_framework.common.logging_config import register_secret, use_secrets
        from optics_framework.common.models import ElementData

        elements = ElementData()
        register_secret(elements.secrets, "auth_token", "REAL_SESSION_SECRET_42")
        try:
            session = SimpleNamespace(
                elements=elements,
                config_handler=SimpleNamespace(
                    config=SimpleNamespace(execution_output_path=str(tmp_path), project_path=None)
                ),
            )
            fc = FlowControl(session=session, keyword_map={})

            resp = Mock()
            resp.status_code = 200
            resp.reason = "OK REAL_SESSION_SECRET_42"
            resp.headers = {
                "Content-Type": "application/json; session=REAL_SESSION_SECRET_42",
                "X-Trace": "REAL_SESSION_SECRET_42",
            }
            resp.content = b'{"ok": true}'
            resp.text = '{"ok": true}'
            resp.elapsed = Mock()
            resp.elapsed.total_seconds.return_value = 0.05
            resp.json = Mock(return_value={"ok": True})

            log_file = os.path.join(tmp_path, "api_details.log")
            har_file = os.path.join(tmp_path, "api_details.har")
            fc._write_api_log(
                log_file, "GET", "https://api.example.com/item?id=REAL_SESSION_SECRET%5F42",
                {"X-Custom": "REAL_SESSION_SECRET_42"}, None, resp
            )
            fc._write_api_har(
                har_file, datetime.now(), 50.0, "GET",
                "https://api.example.com/item?id=REAL_SESSION_SECRET%5F42",
                {"X-Custom": "REAL_SESSION_SECRET_42"}, None, resp
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()
            for content in (log_content, har_content):
                assert "REAL_SESSION_SECRET_42" not in content
                assert "REAL_SESSION_SECRET%5F42" not in content
        finally:
            use_secrets(set())


class _ListLogHandler:
    """Context manager attaching a temporary handler to internal_logger at DEBUG."""

    def __init__(self):
        import logging

        class _Handler(logging.Handler):
            def __init__(self, sink):
                super().__init__()
                self.sink = sink

            def emit(self, record):
                self.sink.append(self.format(record))

        self.records: list[str] = []
        self._handler = _Handler(self.records)
        self._old_level = None

    def __enter__(self):
        import logging
        from optics_framework.common.logging_config import internal_logger

        self._old_level = internal_logger.level
        internal_logger.setLevel(logging.DEBUG)
        internal_logger.addHandler(self._handler)
        return self.records

    def __exit__(self, exc_type, exc, tb):
        from optics_framework.common.logging_config import internal_logger

        internal_logger.removeHandler(self._handler)
        if self._old_level is not None:
            internal_logger.setLevel(self._old_level)


class TestIndependentReviewSecurityFixes:
    """Regression tests for confirmed leaks identified during independent security review."""

    @pytest.fixture(autouse=True)
    def cleanup_secrets(self):
        """Clean up active secrets before and after each test."""
        from optics_framework.common.logging_config import use_secrets
        use_secrets(set())
        yield
        use_secrets(set())

    def test_extracted_values_not_logged_and_secrets_registered(self):
        """Extracted response values are not logged in plaintext and secret names are registered."""
        from types import SimpleNamespace
        from optics_framework.common.logging_config import mask_secrets
        from optics_framework.common.models import ElementData

        elements = ElementData()
        session = SimpleNamespace(
            elements=elements,
            modules=None,
            config_handler=SimpleNamespace(config=SimpleNamespace(execution_output_path=None, project_path=None)),
        )
        fc = FlowControl(session=session, keyword_map={})
        payload = {"auth": {"token": "EXTRACTED_TOKEN_999", "pin": "42", "note": "EXTRACTED_NOTE_123"}}

        with _ListLogHandler() as logs:
            fc._extract_values_from_response(
                payload,
                {"api_token": "$.auth.token", "pin": "$.auth.pin", "user_note": "$.auth.note"},
            )

        all_logs = "\n".join(logs)
        assert "EXTRACTED_TOKEN_999" not in all_logs
        assert "EXTRACTED_NOTE_123" not in all_logs
        assert "42" not in all_logs
        assert "Extracted 'api_token' = [REDACTED]" in all_logs
        assert "Extracted 'pin' = [REDACTED]" in all_logs
        assert "Updated session element keys after extraction:" in all_logs
        assert elements.get_first("api_token") == "EXTRACTED_TOKEN_999"
        assert elements.get_first("pin") == "42"
        assert "EXTRACTED_TOKEN_999" in elements.secrets
        assert mask_secrets("header EXTRACTED_TOKEN_999") == "header ****"

    def test_loop_with_variables_does_not_log_values(self):
        """run_loop variable-iterable values are not logged in plaintext."""
        from types import SimpleNamespace
        from optics_framework.common.models import ElementData

        elements = ElementData()
        session = SimpleNamespace(
            elements=elements,
            modules=None,
            config_handler=SimpleNamespace(config=SimpleNamespace(execution_output_path=None, project_path=None)),
        )
        fc = FlowControl(session=session, keyword_map={})
        seen_passwords: list[str | None] = []
        fc.execute_module = lambda _target: seen_passwords.append(elements.get_first("password"))

        with _ListLogHandler() as logs:
            fc.run_loop("login_mod", "${password}", "loop_secret_alpha|loop_secret_beta", "${pin}", "12|34")

        all_logs = "\n".join(logs)
        assert "loop_secret_alpha" not in all_logs
        assert "loop_secret_beta" not in all_logs
        assert "'12'" not in all_logs
        assert "'34'" not in all_logs
        assert "[REDACTED]" in all_logs
        assert seen_passwords == ["loop_secret_alpha", "loop_secret_beta"]
        assert "loop_secret_alpha" in elements.secrets
        assert "loop_secret_beta" in elements.secrets

    def test_read_data_env_json_and_formatted_results_not_logged(self, monkeypatch):
        """read_data() does not log raw env JSON, formatted results, or short secrets before registration."""
        from types import SimpleNamespace
        from optics_framework.common.logging_config import mask_secrets
        from optics_framework.common.models import ElementData

        elements = ElementData()
        session = SimpleNamespace(
            elements=elements,
            modules=None,
            config_handler=SimpleNamespace(config=SimpleNamespace(execution_output_path=None, project_path=None)),
        )
        fc = FlowControl(session=session, keyword_map={})

        monkeypatch.setenv("ENV_SCALAR_SECRET", '"SCALAR_ENV_SECRET_111"')
        monkeypatch.setenv("ENV_JSON_ROWS", '[{"user": "alice", "api_key": "ROW_SECRET_222", "pin": "42"}]')

        with _ListLogHandler() as logs:
            scalar_res = fc.read_data("${api_token}", "ENV:ENV_SCALAR_SECRET")
            row_res = fc.read_data("${api_key}", "ENV:ENV_JSON_ROWS", "user == 'alice';select=api_key")
            short_res = fc.read_data("${pin}", "ENV:ENV_JSON_ROWS", "user == 'alice';select=pin")

        all_logs = "\n".join(logs)
        assert "[READ_DATA] Parsed environment variable as JSON." in all_logs
        assert "[READ_DATA] Formatted 1 row(s)." in all_logs
        assert "[READ_DATA] Storing value under element 'api_key': [REDACTED]" in all_logs
        assert "[READ_DATA] Storing value under element 'pin': [REDACTED]" in all_logs
        assert "SCALAR_ENV_SECRET_111" not in all_logs
        assert "ROW_SECRET_222" not in all_logs
        assert "'42'" not in all_logs
        assert scalar_res == ["SCALAR_ENV_SECRET_111"]
        assert row_res == ["ROW_SECRET_222"]
        assert short_res == ["42"]
        assert "SCALAR_ENV_SECRET_111" in elements.secrets
        assert "ROW_SECRET_222" in elements.secrets
        assert "42" not in elements.secrets  # MIN_SECRET_LENGTH preserved
        assert mask_secrets("42") == "42"

    def test_read_data_list_registers_individual_secrets(self, tmp_path):
        """read_data() registers each individual item in a returned list under a secret variable name."""
        from types import SimpleNamespace
        from optics_framework.common.logging_config import mask_secrets
        from optics_framework.common.models import ElementData

        csv_file = tmp_path / "tokens.csv"
        csv_file.write_text("env,token,code\nprod,LIST_ITEM_SECRET_A,LIST_ITEM_SECRET_B\n", encoding="utf-8")

        elements = ElementData()
        session = SimpleNamespace(
            elements=elements,
            config_handler=SimpleNamespace(config=SimpleNamespace(execution_output_path=None, project_path=str(tmp_path))),
        )
        fc = FlowControl(session=session, keyword_map={})

        with _ListLogHandler() as logs:
            res = fc.read_data("${api_token}", str(csv_file), "env == 'prod';select=token,code")

        all_logs = "\n".join(logs)
        assert "[READ_DATA] Formatted 1 row(s)." in all_logs
        assert "[READ_DATA] Storing value under element 'api_token': [REDACTED]" in all_logs
        assert res == ["LIST_ITEM_SECRET_A", "LIST_ITEM_SECRET_B"]
        assert "LIST_ITEM_SECRET_A" not in all_logs
        assert "LIST_ITEM_SECRET_B" not in all_logs
        assert "LIST_ITEM_SECRET_A" in elements.secrets
        assert "LIST_ITEM_SECRET_B" in elements.secrets
        assert mask_secrets("a=LIST_ITEM_SECRET_A b=LIST_ITEM_SECRET_B") == "a=**** b=****"

    def test_multiline_and_nested_exception_sanitized(self, flow_control):
        """Multiline exception text, nested causes, and request objects cannot leak secrets."""
        import traceback
        import requests
        from optics_framework.common.error import OpticsError, explain
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, "api_token", "SECRET123")

        url = "https://api.example.com/v1?user_id=SECRET%31%32%33&keep=ok"
        inner_exc = RuntimeError("urllib3 MaxRetryError for /v1?token=SECRET%2531%2532%2533")
        outer_exc = requests.ConnectionError("Connection failed\ndetail: https://api.example.com/v1?x=SECRET%31%32%33")
        outer_exc.__cause__ = inner_exc
        req_headers = {"Authorization": "Bearer REQ_HEADER_SECRET"}
        outer_exc.request = Mock(url=url, headers=req_headers)

        logged_errors = []
        with (
            patch("requests.request", side_effect=outer_exc),
            patch("optics_framework.api.flow_control.internal_logger.error", side_effect=logged_errors.append),
        ):
            with pytest.raises(OpticsError) as exc_info:
                flow_control._execute_request(url, req_headers, None, "GET")

        err = exc_info.value
        assert len(logged_errors) == 1
        tb_text = "".join(traceback.format_exception(err))
        detail_text = " | ".join(explain(err).detail)

        assert err.__context__ is None
        assert err.__cause__ is not outer_exc
        assert getattr(err.__cause__, "request", None) is None
        for text in (*logged_errors, err.message, str(err), err.summary, tb_text, detail_text):
            assert "SECRET123" not in text
            assert "SECRET%31%32%33" not in text
            assert "SECRET%2531%2532%2533" not in text
            assert "REQ_HEADER_SECRET" not in text
        assert "Connection failed" in tb_text
        assert "MaxRetryError" in tb_text
        assert "keep=ok" in err.message

    @pytest.mark.parametrize(
        "url, forbidden, preserved",
        [
            (
                "https://a.com/?x=SECRET%31%32%33",
                ["SECRET123", "SECRET%31%32%33"],
                ["https://a.com/?x=****"],
            ),
            (
                "https://a.com/?x=SECRET%2531%2532%2533",
                ["SECRET123", "SECRET%31%32%33", "SECRET%2531%2532%2533"],
                ["https://a.com/?x=****"],
            ),
            (
                "https://a.com/?x=SECRET%252531%252532%252533",
                ["SECRET123", "SECRET%252531%252532%252533"],
                ["https://a.com/?x=****"],
            ),
            (
                "https://a.com/?x=SECRET%31%32%33_and_SECRET%2531%2532%2533",
                ["SECRET123", "SECRET%31%32%33", "SECRET%2531%2532%2533"],
                ["https://a.com/?x=****_and_****"],
            ),
            (
                "https://a.com/?%70%61%73%73%77%6f%72%64=raw_pass_1&%2570%2561%2573%2573%2577%256f%2572%2564=raw_pass_2&normal=hello%20world",
                ["raw_pass_1", "raw_pass_2"],
                ["normal=hello%20world"],
            ),
            (
                "https://[::1/path#access_token=unreg_frag_secret&id=SECRET%31%32%33&state=ok",
                ["unreg_frag_secret", "SECRET%31%32%33", "SECRET123"],
                ["access_token=***REDACTED***", "state=ok"],
            ),
            (
                "https://a.com/search?redirect=https%3A%2F%2Fother.example%2Fcb%3Fx%3D1&normal=hello%20world",
                [],
                ["redirect=https%3A%2F%2Fother.example%2Fcb%3Fx%3D1", "normal=hello%20world"],
            ),
        ],
    )
    def test_url_encoding_depths_mixed_keys_and_malformed(self, flow_control, url, forbidden, preserved):
        """URL masking handles single/double/triple/mixed encodings, encoded keys, malformed URLs, and normal encodings."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, "api_token", "SECRET123")

        masked = flow_control._mask_url(url)
        for bad in forbidden:
            assert bad not in masked
        for good in preserved:
            assert good in masked

    def test_url_bearing_headers_mask_encoded_secrets(self, flow_control):
        """Percent-encoded secrets are masked in Referer, Link, Origin, X-Original-URL, and Location headers."""
        from optics_framework.common.logging_config import register_secret

        secrets = set()
        register_secret(secrets, "api_token", "SECRET123")

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            req_headers = {
                "Referer": "https://app.example.com/auth?u=SECRET%31%32%33&q=hello%20world",
                "Link": '<https://api.example.com/items?cursor=SECRET%2531%2532%2533&page=2>; rel="next"',
                "Origin": "https://SECRET%31%32%33.example.com",
                "X-Original-URL": "/admin?token=unreg_tok&user=SECRET%31%32%33",
                "Location": "https://redirect.example.com/start?token=SECRET%31%32%33&state=ok",
                "X-Normal": "plain-header-value",
            }
            req_snapshot = dict(req_headers)

            resp = Mock()
            resp.status_code = 200
            resp.reason = "OK"
            resp.headers = {
                "Content-Type": "application/json",
                "Link": '<https://api.example.com/next?c=SECRET%31%32%33&p=3>; rel="next"',
                "Referer": "https://app.example.com/safe?q=hello%20world",
                "X-Original-URL": "/cb?id=SECRET%31%32%33",
                "Location": "https://redirect.example.com/done?code=SECRET%2531%2532%2533&state=ok",
            }
            resp_snapshot = dict(resp.headers)
            resp.content = b'{"ok": true}'
            resp.text = '{"ok": true}'
            resp.elapsed = Mock()
            resp.elapsed.total_seconds.return_value = 0.05
            resp.json = Mock(return_value={"ok": True})

            flow_control._write_api_log(
                log_file, "GET", "https://api.example.com/items", req_headers, None, resp
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 50.0, "GET",
                "https://api.example.com/items", req_headers, None, resp
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            for content in (log_content, har_content):
                assert "SECRET123" not in content
                assert "SECRET%31%32%33" not in content
                assert "SECRET%2531%2532%2533" not in content
                assert "unreg_tok" not in content
                assert "plain-header-value" in content
                assert "hello%20world" in content

            log_record = json.loads(log_content.strip())
            assert log_record["headers"]["Referer"] == "https://app.example.com/auth?u=****&q=hello%20world"
            assert log_record["headers"]["Location"] == "https://redirect.example.com/start?token=****&state=ok"
            assert log_record["headers"]["X-Original-URL"] == "/admin?token=****&user=****"

            har_entry = json.loads(har_content.split("\n")[1].rstrip(","))
            har_req_headers = {h["name"]: h["value"] for h in har_entry["request"]["headers"]}
            har_resp_headers = {h["name"]: h["value"] for h in har_entry["response"]["headers"]}
            assert har_req_headers["Link"] == '<https://api.example.com/items?cursor=****&page=2>; rel="next"'
            assert har_req_headers["Origin"] == "https://****.example.com"
            assert har_req_headers["Location"] == "https://redirect.example.com/start?token=****&state=ok"
            assert har_resp_headers["Referer"] == "https://app.example.com/safe?q=hello%20world"
            assert har_resp_headers["Location"] == "https://redirect.example.com/done?code=****&state=ok"
            assert har_entry["response"]["redirectURL"] == "https://redirect.example.com/done?code=****&state=ok"
            assert req_headers == req_snapshot
            assert resp.headers == resp_snapshot

    def test_numeric_and_nested_json_secrets_masked_without_mutation(self, flow_control):
        """Numeric (int, float) and string secrets under sensitive keys are redacted in request and response bodies."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "api_details.log")
            har_file = os.path.join(tmpdir, "api_details.har")

            from optics_framework.api.flow_control import HAR_HEADER
            with open(har_file, "wb") as f:
                f.write(HAR_HEADER)

            req_body = {
                "pin": 123456,
                "otp": 9876.54,
                "password": "str_password_1",
                "nested": {"auth": {"pin": 4321, "otp": 55.5}},
                "items": [{"pin": 1111}, {"otp": 2222}, {"pin": [3333, 4444]}],
                "count": 42,
                "has_password": True,
            }
            req_snapshot = json.loads(json.dumps(req_body))

            resp_data = {
                "pin": 654321,
                "otp": 12.34,
                "api_key": "resp_key_999",
                "nested": {"token": "nested_tok", "otp": 7777},
                "list": [{"pin": 8888}],
                "status_flag": True,
                "total": 99,
            }
            resp = Mock()
            resp.status_code = 200
            resp.reason = "OK"
            resp.headers = {"Content-Type": "application/json"}
            resp.content = json.dumps(resp_data).encode("utf-8")
            resp.text = json.dumps(resp_data)
            resp.elapsed = Mock()
            resp.elapsed.total_seconds.return_value = 0.05
            resp.json = Mock(return_value=resp_data)
            resp_snapshot = json.loads(json.dumps(resp_data))

            flow_control._write_api_log(
                log_file, "POST", "https://api.example.com/verify",
                {"Content-Type": "application/json"}, req_body, resp
            )
            flow_control._write_api_har(
                har_file, datetime.now(), 50.0, "POST",
                "https://api.example.com/verify",
                {"Content-Type": "application/json"}, req_body, resp
            )

            with open(log_file, "r", encoding="utf-8") as f:
                log_content = f.read()
            with open(har_file, "r", encoding="utf-8") as f:
                har_content = f.read()

            for forbidden in ("123456", "9876.54", "str_password_1", "4321", "55.5", "1111", "2222", "3333", "4444",
                              "654321", "12.34", "resp_key_999", "nested_tok", "7777", "8888"):
                assert forbidden not in log_content
                assert forbidden not in har_content

            log_record = json.loads(log_content.strip())
            assert log_record["body"]["pin"] == "****"
            assert log_record["body"]["otp"] == "****"
            assert log_record["body"]["password"] == "****"
            assert log_record["body"]["nested"]["auth"] == {"pin": "****", "otp": "****"}
            assert log_record["body"]["items"] == [{"pin": "****"}, {"otp": "****"}, {"pin": ["****", "****"]}]
            assert log_record["body"]["count"] == 42
            assert log_record["body"]["has_password"] is True
            assert log_record["response_body"]["pin"] == "****"
            assert log_record["response_body"]["otp"] == "****"
            assert log_record["response_body"]["api_key"] == "****"
            assert log_record["response_body"]["total"] == 99
            assert log_record["response_body"]["status_flag"] is True

            har_entry = json.loads(har_content.split("\n")[1].rstrip(","))
            har_post = json.loads(har_entry["request"]["postData"]["text"])
            har_resp = json.loads(har_entry["response"]["content"]["text"])
            assert har_post["pin"] == "****"
            assert har_post["otp"] == "****"
            assert har_post["items"][2]["pin"] == ["****", "****"]
            assert har_resp["pin"] == "****"
            assert har_resp["nested"] == {"token": "****", "otp": "****"}
            assert req_body == req_snapshot
            assert resp_data == resp_snapshot

    def test_is_condition_true_does_not_log_variable_values(self):
        """_is_condition_true() logs only variable metadata, never unregistered values, while evaluating accurately."""
        from types import SimpleNamespace
        from optics_framework.common.models import ElementData

        elements = ElementData()
        elements.add_element("ordinary_var", "COND_UNREG_SECRET_99")
        session = SimpleNamespace(
            elements=elements,
            modules=None,
            config_handler=SimpleNamespace(config=SimpleNamespace(execution_output_path=None, project_path=None)),
        )
        fc = FlowControl(session=session, keyword_map={})

        with _ListLogHandler() as logs:
            assert fc._is_condition_true('${ordinary_var} != "other"') is True
            assert fc._is_condition_true('${ordinary_var} == "other"') is False

        all_logs = "\n".join(logs)
        assert "[_is_condition_true] Evaluating" in all_logs
        assert "1 variable(s)" in all_logs
        assert "COND_UNREG_SECRET_99" not in all_logs

    @pytest.mark.parametrize(
        "path, condition, payload, forbidden",
        [
            (
                "$.password",
                '$ == "EXPECTED_PASS_999"',
                {"password": "ACTUAL_UNREG_PASSWORD_123"},
                ("ACTUAL_UNREG_PASSWORD_123", "EXPECTED_PASS_999"),
            ),
            (
                "$.pin",
                "$ == 99",
                {"pin": 42},
                ("42", "99"),
            ),
        ],
    )
    def test_jsonpath_assertion_failure_does_not_expose_secret_values(self, flow_control, path, condition, payload, forbidden):
        """Failed JSONPath assertions retain the path diagnostic without exposing matched values or expected conditions."""
        with _ListLogHandler() as logs:
            with pytest.raises(AssertionError) as exc_info:
                flow_control._evaluate_jsonpath_assertions(payload, [{"path": path, "condition": condition}])

        err_msg = str(exc_info.value)
        warn_logs = "\n".join(logs)
        assert path in err_msg
        assert f"[JSONPATH] JSONPath assertion failed for path '{path}'." in warn_logs
        for secret_text in forbidden:
            assert secret_text not in err_msg
            assert secret_text not in warn_logs

    def test_jsonpath_assertion_passes_on_unmodified_numeric_value(self, flow_control):
        """JSONPath assertion evaluation still receives the original unmodified numeric value."""
        with _ListLogHandler() as logs:
            flow_control._evaluate_jsonpath_assertions({"pin": 42}, [{"path": "$.pin", "condition": "$ == 42"}])

        all_logs = "\n".join(logs)
        assert "JSONPath assertion passed for path '$.pin'." in all_logs
        assert "42" not in all_logs
