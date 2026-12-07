// Copyright 2026 Andre Cipriani Bandarra
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::sync::Arc;

use crate::model::{Media, Message, MessageList, ToolResultContent};
use ollama_rs::types::chat::{Message as OllamaMessage, Role as OllamaRole};
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type TestResult<T = ()> = core::result::Result<T, Box<dyn std::error::Error>>;

fn chat_response(prompt: Option<u64>, eval: Option<u64>) -> ChatResponse {
    ChatResponse {
        model: "test-model".to_string(),
        created_at: "2026-06-02T00:00:00Z".to_string(),
        message: OllamaMessage {
            content: String::new(),
            role: OllamaRole::Assistant,
            thinking: None,
            tool_calls: vec![],
            images: vec![],
        },
        done: true,
        done_reason: None,
        total_duration: None,
        load_duration: None,
        prompt_eval_count: prompt,
        prompt_eval_duration: None,
        eval_count: eval,
        eval_duration: None,
    }
}

#[test]
fn to_token_usage_maps_prompt_and_eval_counts() {
    let response = chat_response(Some(123), Some(45));
    let usage = to_token_usage(&response).expect("usage present");
    assert_eq!(usage.input_tokens, Some(123));
    assert_eq!(usage.output_tokens, Some(45));
    assert_eq!(usage.cached_input_tokens, None);
    assert_eq!(usage.thinking_tokens, None);
    assert_eq!(usage.tool_use_prompt_tokens, None);
}

#[test]
fn to_token_usage_returns_none_when_both_counts_absent() {
    let response = chat_response(None, None);
    assert!(to_token_usage(&response).is_none());
}

#[test]
fn to_token_usage_returns_some_when_only_one_count_present() {
    let response = chat_response(Some(10), None);
    let usage = to_token_usage(&response).expect("usage present");
    assert_eq!(usage.input_tokens, Some(10));
    assert_eq!(usage.output_tokens, None);
}

#[test]
fn saturating_u64_to_u32_caps_at_max() {
    assert_eq!(saturating_u64_to_u32(0), 0);
    assert_eq!(saturating_u64_to_u32(42), 42);
    assert_eq!(saturating_u64_to_u32(u32::MAX as u64), u32::MAX);
    assert_eq!(saturating_u64_to_u32(u32::MAX as u64 + 1), u32::MAX);
    assert_eq!(saturating_u64_to_u32(u64::MAX), u32::MAX);
}

fn empty_request() -> ModelRequest {
    ModelRequest {
        messages: Default::default(),
        system: None,
        output_schema: None,
        tools: vec![],
    }
}

#[test]
fn build_chat_request_propagates_think_config() {
    let req = build_chat_request(
        "test-model",
        None,
        Some(Think::Level(ThinkLevel::High)),
        empty_request(),
    )
    .unwrap();
    assert!(matches!(req.think, Some(Think::Level(ThinkLevel::High))));
}

#[test]
fn build_chat_request_leaves_think_none_when_unset() {
    let req = build_chat_request("test-model", None, None, empty_request()).unwrap();
    assert!(req.think.is_none());
}

#[test]
fn test_ollama_model_accessors_and_reexport() {
    let model = OllamaModel::new("http://localhost:11434", "llama3.2");
    assert_eq!(model.model(), "llama3.2");
    let _client: &ollama_rs::OllamaClient = model.client();

    // Verify the re-exported ollama_rs crate is directly usable
    let _options = ollama_rs::types::common::Options::builder()
        .temperature(0.7)
        .build();
}

/// A request whose only message is a tool result carrying one image.
fn request_with_tool_result_media() -> ModelRequest {
    let call = Arc::new(ToolCall::new(
        "call-1".into(),
        "take_screenshot".into(),
        serde_json::json!({}),
    ));
    let image = Media::inline("image/png", "aGVsbG8=");
    ModelRequest {
        messages: MessageList::from(vec![Message::tool_result(call, image)]),
        system: None,
        output_schema: None,
        tools: vec![],
    }
}

fn request_with_tool_result_contents(contents: Vec<ToolResultContent>) -> ModelRequest {
    let call = Arc::new(ToolCall::new(
        "call-1".into(),
        "inspect".into(),
        serde_json::json!({}),
    ));
    ModelRequest {
        messages: MessageList::from(vec![Message::tool_result(call, contents)]),
        system: None,
        output_schema: None,
        tools: vec![],
    }
}

fn ndjson_chat_done_response(model: &str, content: &str) -> String {
    let payload = serde_json::json!({
        "model": model,
        "created_at": "2026-06-02T00:00:00Z",
        "message": {
            "role": "assistant",
            "content": content
        },
        "done": true
    });
    format!("{payload}\n")
}

#[test]
fn build_chat_request_maps_media_only_tool_result() -> TestResult {
    let chat_req = build_chat_request("gemma4:e2b", None, None, request_with_tool_result_media())?;

    let serialized = serde_json::to_value(&chat_req)?;
    assert_eq!(
        serialized["messages"],
        serde_json::json!([
            {
                "role": "tool",
                "content": "{}",
                "images": ["aGVsbG8="]
            }
        ])
    );
    Ok(())
}

#[test]
fn build_chat_request_maps_mixed_json_and_media_for_supported_mimes() -> TestResult {
    let request = request_with_tool_result_contents(vec![
        ToolResultContent::Json(serde_json::json!({"status": "ok"})),
        ToolResultContent::Media(Media::inline("image/jpeg", "jpeg_b64")),
        ToolResultContent::Media(Media::inline("image/png", "png_b64")),
        ToolResultContent::Media(Media::inline("image/gif", "gif_b64")),
        ToolResultContent::Media(Media::inline("image/webp", "webp_b64")),
    ]);

    let chat_req = build_chat_request("gemma4:e2b", None, None, request)?;

    let serialized = serde_json::to_value(&chat_req)?;
    let tool_msg = &serialized["messages"][0];
    assert_eq!(tool_msg["role"], "tool");
    let content_str = tool_msg["content"]
        .as_str()
        .ok_or("expected string content")?;
    let content_json: serde_json::Value = serde_json::from_str(content_str)?;
    assert_eq!(content_json, serde_json::json!({"status": "ok"}));
    assert_eq!(
        tool_msg["images"],
        serde_json::json!(["jpeg_b64", "png_b64", "gif_b64", "webp_b64"])
    );
    Ok(())
}

#[test]
fn build_chat_request_omits_images_key_for_json_only_tool_result() -> TestResult {
    let request = request_with_tool_result_contents(vec![ToolResultContent::Json(
        serde_json::json!({"temperature": 22}),
    )]);

    let chat_req = build_chat_request("llama3.2", None, None, request)?;

    let serialized = serde_json::to_value(&chat_req)?;
    let tool_msg = serialized["messages"][0]
        .as_object()
        .ok_or("expected JSON object for tool message")?;
    assert_eq!(tool_msg.get("role"), Some(&serde_json::json!("tool")));
    assert!(!tool_msg.contains_key("images"));
    Ok(())
}

#[test]
fn build_chat_request_rejects_unsupported_tool_result_mime_types() {
    for mime in ["application/pdf", "image/bmp"] {
        let request = request_with_tool_result_contents(vec![ToolResultContent::Media(
            Media::inline(mime, "ZGF0YQ=="),
        )]);
        let err = build_chat_request("gemma4:e2b", None, None, request).unwrap_err();
        assert!(
            matches!(&err, Error::Provider(msg) if msg.contains(mime)),
            "expected Error::Provider naming {mime}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn vision_model_sends_tool_result_images_and_caches_show_check() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .and(body_partial_json(
            serde_json::json!({ "name": "gemma4:e2b" }),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "capabilities": ["completion", "tools", "vision"]
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .and(body_partial_json(serde_json::json!({
            "messages": [{
                "role": "tool",
                "content": "{}",
                "images": ["aGVsbG8="]
            }]
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(ndjson_chat_done_response("gemma4:e2b", "blue")),
        )
        .expect(2)
        .mount(&server)
        .await;

    let model = OllamaModel::new(server.uri(), "gemma4:e2b");

    let generated = model.generate(request_with_tool_result_media()).await?;
    assert_eq!(generated.text.as_deref(), Some("blue"));

    let mut streamed_text = String::new();
    let mut stream = model.generate_stream(request_with_tool_result_media());
    while let Some(chunk) = stream.next().await {
        if let ModelStreamChunk::TextDelta(delta) = chunk? {
            streamed_text.push_str(&delta);
        }
    }
    assert_eq!(streamed_text, "blue");

    Ok(())
}

#[tokio::test]
async fn non_vision_model_fails_fast_and_caches_false() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "capabilities": ["completion", "tools"]
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;

    let model = OllamaModel::new(server.uri(), "qwen3:8b");

    let gen_err = model
        .generate(request_with_tool_result_media())
        .await
        .unwrap_err();
    assert!(
        matches!(&gen_err, Error::Provider(msg) if msg.contains("qwen3:8b")),
        "expected Error::Provider naming model, got {gen_err:?}"
    );

    let stream_first = model
        .generate_stream(request_with_tool_result_media())
        .next()
        .await
        .ok_or("expected stream error item")?;
    let stream_err = stream_first.unwrap_err();
    assert!(
        matches!(&stream_err, Error::Provider(msg) if msg.contains("qwen3:8b")),
        "expected Error::Provider naming model, got {stream_err:?}"
    );

    Ok(())
}

#[tokio::test]
async fn missing_capabilities_field_fails_fast_without_calling_chat() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;

    let model = OllamaModel::new(server.uri(), "legacy-model");

    let err = model
        .generate(request_with_tool_result_media())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, Error::Provider(msg) if msg.contains("legacy-model")),
        "expected Error::Provider naming model, got {err:?}"
    );

    Ok(())
}

#[tokio::test]
async fn show_transient_and_client_errors_are_not_cached() -> TestResult {
    // 503 transient failure is not cached and recovers on retry.
    let recovery_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&recovery_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "capabilities": ["completion", "tools", "vision"]
        })))
        .expect(1)
        .mount(&recovery_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(ndjson_chat_done_response("gemma4:e2b", "recovered")),
        )
        .expect(1)
        .mount(&recovery_server)
        .await;

    let recovering_model = OllamaModel::new(recovery_server.uri(), "gemma4:e2b");
    let first_err = recovering_model
        .generate(request_with_tool_result_media())
        .await
        .unwrap_err();
    assert!(
        matches!(
            &first_err,
            Error::ProviderTransient {
                retry_after: None,
                ..
            }
        ),
        "expected ProviderTransient on 503, got {first_err:?}"
    );
    let recovered = recovering_model
        .generate(request_with_tool_result_media())
        .await?;
    assert_eq!(recovered.text.as_deref(), Some("recovered"));

    // 404 client error is also not cached and re-queries /api/show.
    let not_found_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(404).set_body_string("model not found"))
        .expect(2)
        .mount(&not_found_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&not_found_server)
        .await;

    let missing_model = OllamaModel::new(not_found_server.uri(), "missing-model");
    for attempt in 0..2 {
        let err = missing_model
            .generate(request_with_tool_result_media())
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Provider(_)),
            "attempt {attempt}: expected Error::Provider on 404, got {err:?}"
        );
    }

    Ok(())
}

#[tokio::test]
async fn non_media_request_skips_show_endpoint() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(200).set_body_string(ndjson_chat_done_response("llama3.2", "ok")),
        )
        .expect(2)
        .mount(&server)
        .await;

    let model = OllamaModel::new(server.uri(), "llama3.2");
    let json_only_request = || {
        request_with_tool_result_contents(vec![ToolResultContent::Json(serde_json::json!({
            "temperature": 22
        }))])
    };

    let generated = model.generate(json_only_request()).await?;
    assert_eq!(generated.text.as_deref(), Some("ok"));

    let mut streamed_text = String::new();
    let mut stream = model.generate_stream(json_only_request());
    while let Some(chunk) = stream.next().await {
        if let ModelStreamChunk::TextDelta(delta) = chunk? {
            streamed_text.push_str(&delta);
        }
    }
    assert_eq!(streamed_text, "ok");

    Ok(())
}

#[tokio::test]
async fn invalid_mime_type_fails_before_show_endpoint() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/show"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;

    let model = OllamaModel::new(server.uri(), "gemma4:e2b");
    let request = request_with_tool_result_contents(vec![ToolResultContent::Media(Media::inline(
        "application/pdf",
        "JVBERi0=",
    ))]);

    let err = model.generate(request).await.unwrap_err();
    assert!(
        matches!(&err, Error::Provider(msg) if msg.contains("application/pdf")),
        "expected Error::Provider naming MIME type, got {err:?}"
    );

    Ok(())
}

fn ollama_tool_call(name: &str, index: usize) -> OllamaToolCall {
    OllamaToolCall {
        function: ToolCallFunction {
            name: name.to_string(),
            arguments: serde_json::json!({}),
            index,
        },
    }
}

#[test]
fn tool_call_ids_are_unique_for_repeated_tool() {
    let first = ToolCall::from(&ollama_tool_call("lookup", 0));
    let second = ToolCall::from(&ollama_tool_call("lookup", 1));

    assert!(first.id.starts_with("call_"), "unexpected id {}", first.id);
    assert!(
        second.id.starts_with("call_"),
        "unexpected id {}",
        second.id
    );
    assert_ne!(first.id, second.id);
    assert_eq!(first.name, "lookup");
}

/// A model whose server is a mock answering every chat request with `status`.
async fn model_answering_with(status: u16) -> (wiremock::MockServer, OllamaModel) {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(status).set_body_string("error"))
        .mount(&server)
        .await;
    let model = OllamaModel::new(server.uri(), "llama3");
    (server, model)
}

#[tokio::test]
async fn rate_limits_and_server_errors_are_transient() {
    for status in [429, 500, 503] {
        let (_server, model) = model_answering_with(status).await;

        let generated = model.generate(empty_request()).await.unwrap_err();
        let streamed = model
            .generate_stream(empty_request())
            .next()
            .await
            .unwrap()
            .unwrap_err();

        assert!(
            matches!(
                &generated,
                Error::ProviderTransient {
                    retry_after: None,
                    ..
                }
            ),
            "{status}: {generated:?}"
        );
        assert_eq!(generated.retry_after(), None);
        assert!(
            matches!(
                &streamed,
                Error::ProviderTransient {
                    retry_after: None,
                    ..
                }
            ),
            "{status}: {streamed:?}"
        );
        assert_eq!(streamed.retry_after(), None);
    }
}

#[tokio::test]
async fn client_errors_are_not_transient() {
    for status in [400, 404] {
        let (_server, model) = model_answering_with(status).await;

        let generated = model.generate(empty_request()).await.unwrap_err();
        let streamed = model
            .generate_stream(empty_request())
            .next()
            .await
            .unwrap()
            .unwrap_err();

        assert!(
            matches!(&generated, Error::Provider(_)),
            "{status}: {generated:?}"
        );
        assert_eq!(generated.retry_after(), None);
        assert!(
            matches!(&streamed, Error::Provider(_)),
            "{status}: {streamed:?}"
        );
        assert_eq!(streamed.retry_after(), None);
    }
}

#[tokio::test]
async fn connection_failures_are_transient() {
    // Bind and drop a listener so nothing is listening on the port.
    let address = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let model = OllamaModel::new(format!("http://{address}"), "llama3");

    let generated = model.generate(empty_request()).await.unwrap_err();
    let streamed = model
        .generate_stream(empty_request())
        .next()
        .await
        .unwrap()
        .unwrap_err();

    assert!(
        matches!(
            &generated,
            Error::ProviderTransient {
                retry_after: None,
                ..
            }
        ),
        "{generated:?}"
    );
    assert_eq!(generated.retry_after(), None);
    assert!(
        matches!(
            &streamed,
            Error::ProviderTransient {
                retry_after: None,
                ..
            }
        ),
        "{streamed:?}"
    );
    assert_eq!(streamed.retry_after(), None);
}
