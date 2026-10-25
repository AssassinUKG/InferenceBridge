use std::sync::OnceLock;
use std::time::Duration;

use tauri::async_runtime::JoinHandle;
use tokio::sync::{oneshot, Mutex};

use crate::state::{ApiServerState, SharedState};

struct ManagedApiServer {
    host: String,
    port: u16,
    stop_tx: Option<oneshot::Sender<()>>,
    handle: JoinHandle<()>,
}

static MANAGED_API_SERVER: OnceLock<Mutex<Option<ManagedApiServer>>> = OnceLock::new();

fn registry() -> &'static Mutex<Option<ManagedApiServer>> {
    MANAGED_API_SERVER.get_or_init(|| Mutex::new(None))
}

pub async fn start_managed(
    state: SharedState,
    host: String,
    port: u16,
    source: &'static str,
) -> bool {
    // A stop must own this lock until its old listener has actually released
    // the port. Replacing a still-running task based on a transient status
    // value loses the only shutdown handle for that listener.
    let mut guard = registry().lock().await;
    if let Some(existing) = guard.as_ref() {
        if !existing.handle.inner().is_finished() {
            tracing::info!(host = %host, port, source, "Managed API server already running");
            return false;
        }
    }
    if let Some(finished) = guard.take() {
        let _ = finished.handle.await;
    }

    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let task_host = host.clone();
    let handle = tauri::async_runtime::spawn(async move {
        if source == "gui" {
            // Brief pause only if the port is still held from a previous instance.
            // Skip entirely when the port is already free (the common case).
            let addr = crate::api::server::socket_bind_address(&task_host, port);
            if tokio::net::TcpListener::bind(&addr).await.is_err() {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        }
        if let Err(error) = crate::api::server::start_api_server_with_shutdown(
            state, &task_host, port, source, stop_rx,
        )
        .await
        {
            tracing::error!(error = %error, source, "Managed API server task exited with error");
        }
    });

    *guard = Some(ManagedApiServer {
        host,
        port,
        stop_tx: Some(stop_tx),
        handle,
    });
    true
}

pub async fn stop_managed(state: SharedState) -> bool {
    let mut guard = registry().lock().await;
    let managed = guard.take();

    let Some(mut managed) = managed else {
        let mut app_state = state.write().await;
        app_state.api_server_state = ApiServerState::Idle;
        app_state.api_server_error = None;
        return false;
    };
    let endpoint = (managed.host.clone(), managed.port);
    let listener_was_bound = {
        let app_state = state.read().await;
        app_state.api_server_host.as_deref() == Some(endpoint.0.as_str())
            && app_state.api_server_port == Some(endpoint.1)
    };

    if let Some(stop_tx) = managed.stop_tx.take() {
        let _ = stop_tx.send(());
    }

    match tokio::time::timeout(Duration::from_secs(5), &mut managed.handle).await {
        Ok(join_result) => {
            if let Err(error) = join_result {
                tracing::warn!(error = %error, "Managed API server task ended with join error");
            }
        }
        Err(_) => {
            tracing::warn!("Managed API server did not stop after shutdown signal; aborting task");
            managed.handle.abort();
            let _ = managed.handle.await;
        }
    }

    if listener_was_bound {
        let released =
            wait_for_api_port_release(&endpoint.0, endpoint.1, Duration::from_secs(5)).await;
        if !released {
            tracing::warn!(host = %endpoint.0, port = endpoint.1, "Managed API port is still occupied after stop");
        }
    }

    let mut app_state = state.write().await;
    app_state.api_server_state = ApiServerState::Idle;
    app_state.api_server_error = None;
    true
}

async fn wait_for_api_port_release(host: &str, port: u16, timeout: Duration) -> bool {
    let addr = crate::api::server::socket_bind_address(host, port);
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if std::net::TcpListener::bind(&addr).is_ok() {
            tracing::debug!(%addr, "Managed API port released after stop");
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    tracing::warn!(
        %addr,
        "Managed API port was still busy after waiting for shutdown; restart may need bind retry"
    );
    false
}

#[cfg(test)]
mod tests {
    use super::{start_managed, stop_managed, wait_for_api_port_release};
    use crate::config::AppConfig;
    use crate::state::AppState;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::RwLock;

    #[tokio::test]
    async fn api_port_release_wait_distinguishes_busy_and_released() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind API test port");
        let port = listener.local_addr().expect("local addr").port();
        assert!(!wait_for_api_port_release("127.0.0.1", port, Duration::from_millis(160)).await);
        drop(listener);
        assert!(wait_for_api_port_release("127.0.0.1", port, Duration::from_secs(1)).await);
    }

    #[tokio::test]
    async fn rapid_managed_restart_keeps_one_listener_and_releases_old_port() {
        let first = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("reserve first port");
        let second = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("reserve second port");
        let first_port = first.local_addr().expect("first address").port();
        let second_port = second.local_addr().expect("second address").port();
        drop((first, second));

        let state = Arc::new(RwLock::new(
            AppState::new(AppConfig::default()).expect("test state"),
        ));
        let host = "127.0.0.1".to_string();
        let started = start_managed(state.clone(), host.clone(), first_port, "test").await;
        // A second start while the first may still be Starting must not abort
        // and replace its shutdown handle.
        let duplicate = start_managed(state.clone(), host.clone(), first_port, "test").await;
        let idle_connection = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(stream) = tokio::net::TcpStream::connect(("127.0.0.1", first_port)).await
                {
                    break stream;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .ok();
        let first_bound = idle_connection.is_some();

        let stopped = stop_managed(state.clone()).await;
        let first_released = std::net::TcpListener::bind(("127.0.0.1", first_port)).is_ok();
        drop(idle_connection);
        let restarted = start_managed(state.clone(), host, second_port, "test").await;
        let second_bound = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if tokio::net::TcpStream::connect(("127.0.0.1", second_port))
                    .await
                    .is_ok()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .is_ok();
        let second_stopped = stop_managed(state.clone()).await;
        let second_released = std::net::TcpListener::bind(("127.0.0.1", second_port)).is_ok();

        let blocker = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("reserve test port");
        let blocked_port = blocker.local_addr().expect("blocked address").port();
        let blocked_started =
            start_managed(state.clone(), "127.0.0.1".into(), blocked_port, "test").await;
        let blocked_stopped = tokio::time::timeout(Duration::from_secs(3), stop_managed(state))
            .await
            .expect("stop should cancel port acquisition promptly");
        drop(blocker);

        assert!(started);
        assert!(!duplicate);
        assert!(first_bound);
        assert!(stopped);
        assert!(first_released);
        assert!(restarted);
        assert!(second_bound);
        assert!(second_stopped);
        assert!(second_released);
        assert!(blocked_started);
        assert!(blocked_stopped);
    }
}
