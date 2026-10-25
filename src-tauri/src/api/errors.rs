//! OpenAI-compatible error response types.
//!
//! Spec: https://platform.openai.com/docs/guides/error-codes
//!
//! All API endpoints should return errors in this format so that standard
//! OpenAI client libraries can parse them correctly.

use axum::{
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Json, Response},
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ApiError {
    pub error: ApiErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ApiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
    pub param: Option<String>,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Self>) {
        Self::new_with_code(status, message, None)
    }

    pub fn new_with_code(
        status: StatusCode,
        message: impl Into<String>,
        code: Option<&str>,
    ) -> (StatusCode, Json<Self>) {
        let error_type = match status {
            StatusCode::BAD_REQUEST
            | StatusCode::UNPROCESSABLE_ENTITY
            | StatusCode::NOT_IMPLEMENTED => "invalid_request_error",
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::NOT_FOUND => "invalid_request_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::SERVICE_UNAVAILABLE => "server_error",
            _ => "api_error",
        };

        (
            status,
            Json(Self {
                error: ApiErrorBody {
                    message: message.into(),
                    error_type: error_type.to_string(),
                    code: code.map(str::to_string),
                    param: None,
                },
            }),
        )
    }

    pub fn no_model() -> (StatusCode, Json<Self>) {
        Self::new_with_code(
            StatusCode::SERVICE_UNAVAILABLE,
            "No model is currently loaded. Load a model via POST /v1/models/load or by specifying the `model` field in your request.",
            Some("model_not_loaded"),
        )
    }

    pub fn model_not_found(name: &str) -> (StatusCode, Json<Self>) {
        Self::new_with_code(
            StatusCode::NOT_FOUND,
            format!("Model '{name}' not found. Use GET /v1/models to see available models."),
            Some("missing_model"),
        )
    }

    pub fn inference_failed(detail: &str) -> (StatusCode, Json<Self>) {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Inference failed: {detail}"),
        )
    }

    pub fn bad_request(detail: impl Into<String>) -> (StatusCode, Json<Self>) {
        Self::new(StatusCode::BAD_REQUEST, detail)
    }
}

/// A type alias for returning OpenAI-format errors from Axum handlers.
pub type ApiResult<T> = Result<T, ApiErrorResponse>;

/// Newtype wrapping the OpenAI-compatible error payload and response headers.
///
/// The header map is boxed so `Result<T, ApiErrorResponse>` stays small on the
/// success path. API handlers return this type pervasively, so keeping the
/// error variant pointer-sized avoids inflating every handler future.
#[derive(Debug)]
pub struct ApiErrorResponse(pub StatusCode, pub Json<ApiError>, pub Box<HeaderMap>);

impl IntoResponse for ApiErrorResponse {
    fn into_response(self) -> Response {
        (self.0, *self.2, self.1).into_response()
    }
}

impl ApiErrorResponse {
    fn from_parts(parts: (StatusCode, Json<ApiError>)) -> Self {
        Self(parts.0, parts.1, Box::new(HeaderMap::new()))
    }

    pub fn no_model() -> Self {
        Self::from_parts(ApiError::no_model())
    }

    pub fn model_not_found(name: &str) -> Self {
        Self::from_parts(ApiError::model_not_found(name))
    }

    pub fn inference_failed(detail: &str) -> Self {
        Self::from_parts(ApiError::inference_failed(detail))
    }

    pub fn bad_request(detail: impl Into<String>) -> Self {
        Self::from_parts(ApiError::bad_request(detail))
    }

    pub fn not_supported(detail: impl Into<String>) -> Self {
        Self::from_parts(ApiError::new(StatusCode::NOT_IMPLEMENTED, detail))
    }

    pub fn service_unavailable(detail: impl Into<String>) -> Self {
        Self::from_parts(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, detail))
    }

    pub fn not_found(detail: impl Into<String>) -> Self {
        Self::from_parts(ApiError::new(StatusCode::NOT_FOUND, detail))
    }

    pub fn coded(status: StatusCode, detail: impl Into<String>, code: &'static str) -> Self {
        Self::from_parts(ApiError::new_with_code(status, detail, Some(code)))
    }

    pub fn too_many_requests(detail: impl Into<String>) -> Self {
        let mut response = Self::from_parts(ApiError::new(StatusCode::TOO_MANY_REQUESTS, detail));
        response.2.insert(
            axum::http::header::RETRY_AFTER,
            HeaderValue::from_static("5"),
        );
        response
    }
}
